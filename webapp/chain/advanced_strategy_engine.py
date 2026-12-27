"""Read-only Advanced Option Strategy & Options Analytics Engine.

Strictly read-only against `options` (`isoquant_options`) and `prediction`
(`isoquant_prediction`) PostgreSQL databases. Zero schema changes and zero
broker order placement — manual paper trading & simulation only.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import date, datetime, timedelta
import io
import math
import threading
import time
from zoneinfo import ZoneInfo

from django.db.models import Max
from django.utils import timezone
import numpy as np
import requests

from options_store.models import OptionChainAggregateSnapshot, OptionChainSnapshot
from prediction_store.models import (
    PredictionAggregateCandle,
    PredictionFutureCandle1m,
    PredictionFutureContract,
)
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS

IST = ZoneInfo("Asia/Kolkata")
RISK_FREE_RATE = 0.065  # ~6.5% India 91-day T-bill proxy

FALLBACK_LOT_SIZES = {
    "BANKNIFTY": 30,
    "AXISBANK": 625,
    "BANKBARODA": 2925,
    "CANBK": 6750,
    "FEDERALBNK": 2500,
    "HDFCBANK": 650,
    "ICICIBANK": 700,
    "IDFCFIRSTB": 9275,
    "INDUSINDBK": 700,
    "KOTAKBANK": 2000,
    "PNB": 8000,
    "SBIN": 750,
}


# ---------------------------------------------------------------------------
# Pure Math: Black-Scholes, Greeks, POP, Payoff Simulator
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str,
    r: float = RISK_FREE_RATE,
) -> dict:
    """Black-Scholes price & Greeks (theta per calendar day, vega per 1% IV)."""
    opt = str(option_type).upper().strip()
    s = max(1e-6, float(spot))
    k = max(1e-6, float(strike))
    t = max(0.0, float(t_years))
    sigma = max(1e-4, float(iv))
    if sigma > 3.0:  # caller passed percentage e.g. 18.5 instead of 0.185
        sigma = sigma / 100.0

    if opt == "FUT":
        return {
            "price": s,
            "delta": 1.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
        }

    if t <= 1e-6:
        intrinsic = max(0.0, s - k) if opt == "CE" else max(0.0, k - s)
        delta = (1.0 if s > k else 0.0) if opt == "CE" else (-1.0 if s < k else 0.0)
        return {
            "price": intrinsic,
            "delta": delta,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
        }

    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = _norm_pdf(d1)
    disc = math.exp(-r * t)

    if opt == "CE":
        price = s * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_annual = (
            -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * k * disc * _norm_cdf(d2)
        )
    else:
        price = k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_annual = (
            -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * k * disc * _norm_cdf(-d2)
        )

    gamma = pdf_d1 / (s * sigma * sqrt_t)
    vega_1pct = (s * pdf_d1 * sqrt_t) / 100.0
    return {
        "price": max(0.0, price),
        "delta": delta,
        "gamma": gamma,
        "theta": theta_annual / 365.0,
        "vega": vega_1pct,
    }


def _leg_expiry_value(leg: dict, spot_at_exp: float) -> float:
    opt = str(leg["option_type"]).upper()
    k = float(leg["strike"])
    if opt == "FUT":
        return float(spot_at_exp)
    if opt == "CE":
        return max(0.0, float(spot_at_exp) - k)
    return max(0.0, k - float(spot_at_exp))


def evaluate_strategy_payoff(
    legs: list[dict],
    *,
    spot: float,
    lot_size: int,
    dte_days: float,
    atm_iv: float = 0.16,
    spot_shift_pct: float = 0.0,
    dte_override: float | None = None,
    iv_shift_pct: float = 0.0,
    target_price: float | None = None,
    grid_points: int = 81,
) -> dict:
    """Evaluate multi-leg option/futures strategy payoff, Greeks, breakevens, POP, and margin."""
    if not legs or spot <= 0:
        return {
            "empty": True,
            "legs": [],
            "grid": [],
            "metrics": {},
        }

    lot = max(1, int(lot_size))
    base_spot = float(spot)
    sim_spot = base_spot * (1.0 + float(spot_shift_pct) / 100.0)
    eff_dte = max(0.0, float(dte_days if dte_override is None else dte_override))
    t_now = max(0.0, eff_dte / 365.0)
    base_iv = float(atm_iv) if atm_iv and atm_iv > 0 else 0.16
    if base_iv > 3.0:
        base_iv /= 100.0

    norm_legs = []
    strikes = [base_spot]
    net_premium = 0.0  # positive = net credit received, negative = net debit paid
    net_delta = 0.0
    net_gamma = 0.0
    net_theta = 0.0
    net_vega = 0.0
    short_call_qty = 0
    short_put_qty = 0
    long_call_qty = 0
    long_put_qty = 0
    fut_net_qty = 0

    for raw in legs:
        side = str(raw.get("side", "BUY")).upper().strip()
        sign = 1.0 if side == "BUY" else -1.0
        opt = str(raw.get("option_type", "CE")).upper().strip()
        if opt not in ("CE", "PE", "FUT"):
            continue
        strike = float(raw.get("strike", base_spot))
        lots = max(1, int(raw.get("lots", 1)))
        qty = lots * lot
        entry_px = float(raw.get("price", 0.0))
        leg_iv_raw = raw.get("iv")
        leg_iv = float(leg_iv_raw) if leg_iv_raw and float(leg_iv_raw) > 0 else base_iv
        if leg_iv > 3.0:
            leg_iv /= 100.0
        sim_iv = max(0.02, leg_iv + float(iv_shift_pct) / 100.0)

        strikes.append(strike)
        if opt != "FUT":
            net_premium += (-sign) * entry_px * qty

        if opt == "CE":
            if sign > 0:
                long_call_qty += qty
            else:
                short_call_qty += qty
        elif opt == "PE":
            if sign > 0:
                long_put_qty += qty
            else:
                short_put_qty += qty
        else:
            fut_net_qty += int(sign * qty)

        g = bs_price_and_greeks(sim_spot, strike, t_now, sim_iv, opt)
        leg_sim_pnl = sign * (g["price"] - entry_px) * qty

        net_delta += sign * g["delta"] * qty
        net_gamma += sign * g["gamma"] * qty
        net_theta += sign * g["theta"] * qty
        net_vega += sign * g["vega"] * qty

        norm_legs.append(
            {
                "side": side,
                "sign": sign,
                "option_type": opt,
                "strike": strike,
                "lots": lots,
                "qty": qty,
                "price": round(entry_px, 2),
                "iv_pct": round(leg_iv * 100.0, 2),
                "sim_iv": sim_iv,
                "sim_price": round(g["price"], 2),
                "sim_pnl": round(leg_sim_pnl, 2),
                "delta": round(sign * g["delta"] * qty, 2),
                "gamma": round(sign * g["gamma"] * qty, 5),
                "theta": round(sign * g["theta"] * qty, 2),
                "vega": round(sign * g["vega"] * qty, 2),
                "expiry": raw.get("expiry", ""),
                "option_symbol": raw.get("option_symbol", ""),
            }
        )

    if not norm_legs:
        return {"empty": True, "legs": [], "grid": [], "metrics": {}}

    min_k = min(strikes)
    max_k = max(strikes)
    lo = max(1.0, min(base_spot * 0.88, min_k * 0.94))
    hi = max(base_spot * 1.12, max_k * 1.06)
    xs = np.linspace(lo, hi, grid_points)

    expiry_pnls = []
    t0_pnls = []
    for s_val in xs:
        exp_p = 0.0
        t0_p = 0.0
        for lg in norm_legs:
            ev = _leg_expiry_value(lg, float(s_val))
            exp_p += lg["sign"] * (ev - lg["price"]) * lg["qty"]
            tv = bs_price_and_greeks(float(s_val), lg["strike"], t_now, lg["sim_iv"], lg["option_type"])["price"]
            t0_p += lg["sign"] * (tv - lg["price"]) * lg["qty"]
        expiry_pnls.append(round(exp_p, 2))
        t0_pnls.append(round(t0_p, 2))

    # Exact breakevens via sign crossings on expiry payoff
    breakevens = []
    for i in range(len(xs) - 1):
        y1, y2 = expiry_pnls[i], expiry_pnls[i + 1]
        if y1 == 0.0:
            breakevens.append(round(float(xs[i]), 2))
        elif (y1 < 0 and y2 > 0) or (y1 > 0 and y2 < 0):
            frac = abs(y1) / (abs(y1) + abs(y2))
            be = float(xs[i]) + frac * float(xs[i + 1] - xs[i])
            breakevens.append(round(be, 2))

    # Unlimited risk/reward checks (tail slope)
    right_slope = (long_call_qty - short_call_qty) + fut_net_qty
    left_slope = (long_put_qty - short_put_qty) - fut_net_qty
    unlimited_loss = right_slope < 0 or left_slope < 0
    unlimited_profit = right_slope > 0 or left_slope > 0

    max_profit_num = max(expiry_pnls)
    max_loss_num = min(expiry_pnls)

    # Probability of Profit (POP %) using log-normal expiry distribution
    t_pop = max(1.0 / 365.0, float(dte_days) / 365.0)
    sigma_pop = max(0.05, base_iv)
    # Integrate probability density over grid intervals where expiry payoff > 0
    mu = math.log(base_spot) + (RISK_FREE_RATE - 0.5 * sigma_pop * sigma_pop) * t_pop
    sd = sigma_pop * math.sqrt(t_pop)

    def _lognorm_cdf(val: float) -> float:
        if val <= 0:
            return 0.0
        return _norm_cdf((math.log(val) - mu) / sd)

    pop_prob = 0.0
    for i in range(len(xs) - 1):
        p_mid = 0.5 * (expiry_pnls[i] + expiry_pnls[i + 1])
        if p_mid > 0:
            pop_prob += max(0.0, _lognorm_cdf(float(xs[i + 1])) - _lognorm_cdf(float(xs[i])))
    if expiry_pnls[0] > 0:
        pop_prob += _lognorm_cdf(float(xs[0]))
    if expiry_pnls[-1] > 0:
        pop_prob += max(0.0, 1.0 - _lognorm_cdf(float(xs[-1])))
    pop_pct = round(max(0.0, min(100.0, pop_prob * 100.0)), 1)

    # Estimated NSE Margin (paper simulation estimate)
    short_opt_qty = short_call_qty + short_put_qty
    if short_opt_qty == 0 and fut_net_qty == 0:
        est_margin = max(0.0, -net_premium)  # pure option buyer pays debit only
    else:
        naked_notional = (
            max(0, short_call_qty - long_call_qty)
            + max(0, short_put_qty - long_put_qty)
            + abs(fut_net_qty)
        ) * base_spot
        hedged_loss = abs(max_loss_num) if not unlimited_loss else 0.0
        est_margin = max(
            hedged_loss * 1.15 + max(0.0, -net_premium),
            naked_notional * 0.16 + hedged_loss,
            max(1.0, abs(net_premium)),
        )

    sim_total_pnl = sum(lg["sim_pnl"] for lg in norm_legs)
    target_pnl = None
    if target_price is not None and float(target_price) > 0:
        tp = float(target_price)
        target_pnl = round(
            sum(lg["sign"] * (_leg_expiry_value(lg, tp) - lg["price"]) * lg["qty"] for lg in norm_legs),
            2,
        )

    risk_reward = None
    if not unlimited_loss and not unlimited_profit and max_loss_num < -1e-6 and max_profit_num > 0:
        risk_reward = round(max_profit_num / abs(max_loss_num), 2)

    roi_pct = (
        round(max_profit_num / est_margin * 100.0, 2)
        if (not unlimited_profit and est_margin > 0)
        else None
    )

    return {
        "empty": False,
        "spot": round(base_spot, 2),
        "sim_spot": round(sim_spot, 2),
        "lot_size": lot,
        "dte_days": round(eff_dte, 2),
        "legs": norm_legs,
        "grid": [
            {
                "spot": round(float(xs[i]), 2),
                "expiry_pnl": expiry_pnls[i],
                "t0_pnl": t0_pnls[i],
            }
            for i in range(len(xs))
        ],
        "metrics": {
            "net_premium": round(net_premium, 2),
            "net_flow_label": "Net Credit" if net_premium >= 0 else "Net Debit",
            "max_profit": "Unlimited" if unlimited_profit else round(max_profit_num, 2),
            "max_profit_num": round(max_profit_num, 2),
            "max_loss": "Unlimited" if unlimited_loss else round(max_loss_num, 2),
            "max_loss_num": round(max_loss_num, 2),
            "unlimited_loss": unlimited_loss,
            "unlimited_profit": unlimited_profit,
            "breakevens": breakevens,
            "pop_pct": pop_pct,
            "risk_reward": risk_reward,
            "estimated_margin": round(est_margin, 2),
            "max_roi_pct": roi_pct,
            "sim_pnl": round(sim_total_pnl, 2),
            "target_pnl": target_pnl,
            "net_delta": round(net_delta, 2),
            "net_gamma": round(net_gamma, 5),
            "net_theta": round(net_theta, 2),
            "net_vega": round(net_vega, 2),
        },
    }


# ---------------------------------------------------------------------------
# DB Read Helpers (Strictly Read-Only)
# ---------------------------------------------------------------------------


def get_lot_sizes() -> dict[str, int]:
    lots = dict(FALLBACK_LOT_SIZES)
    for row in (
        PredictionFutureContract.objects.using("prediction")
        .filter(is_current=True)
        .select_related("underlying")
    ):
        if row.lot_size and row.lot_size > 0:
            lots[row.underlying.symbol] = int(row.lot_size)
    return lots


def get_available_expiries(symbol: str) -> list[str]:
    today = timezone.localdate()
    qs = (
        OptionChainSnapshot.objects.using("options")
        .filter(underlying_symbol=symbol, expiry_date__gte=today)
        .values_list("expiry_date", flat=True)
        .distinct()
        .order_by("expiry_date")
    )
    exps = [d.isoformat() for d in qs]
    if not exps:
        qs_all = (
            OptionChainSnapshot.objects.using("options")
            .filter(underlying_symbol=symbol)
            .values_list("expiry_date", flat=True)
            .distinct()
            .order_by("-expiry_date")[:4]
        )
        exps = [d.isoformat() for d in qs_all]
    return exps


def _classify_option_buildup(price_chg: float, oi_chg: float) -> str:
    if oi_chg > 0 and price_chg > 0:
        return "Long Buildup"
    if oi_chg > 0 and price_chg < 0:
        return "Short Buildup"
    if oi_chg < 0 and price_chg > 0:
        return "Short Covering"
    if oi_chg < 0 and price_chg < 0:
        return "Long Unwinding"
    return "Neutral"


def _compute_max_pain(rows_by_strike: dict[float, dict]) -> float | None:
    strikes = sorted(rows_by_strike.keys())
    if not strikes:
        return None
    best_strike = strikes[0]
    best_pain = float("inf")
    for test_k in strikes:
        pain = 0.0
        for k, pair in rows_by_strike.items():
            ce_oi = float((pair.get("CE") or {}).get("oi") or 0)
            pe_oi = float((pair.get("PE") or {}).get("oi") or 0)
            if test_k > k:
                pain += (test_k - k) * ce_oi
            elif test_k < k:
                pain += (k - test_k) * pe_oi
        if pain < best_pain:
            best_pain = pain
            best_strike = test_k
    return best_strike


def get_option_chain_payload(symbol: str, expiry_str: str | None = None) -> dict:
    """Load latest saved option chain snapshot with full Greeks, Buildup, Max Pain, PCR & 1-SD move."""
    sym = str(symbol).upper().strip()
    if sym not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym}")

    expiries = get_available_expiries(sym)
    if not expiries:
        return {"status": "unavailable", "symbol": sym, "message": f"No saved option chain for {sym}."}

    selected_exp = expiry_str if (expiry_str in expiries) else expiries[0]
    exp_date = date.fromisoformat(selected_exp)

    base = OptionChainSnapshot.objects.using("options").filter(
        underlying_symbol=sym,
        expiry_date=exp_date,
    )
    latest_ts = base.aggregate(Max("observed_at"))["observed_at__max"]
    if latest_ts is None:
        return {"status": "unavailable", "symbol": sym, "message": "No snapshots for selected expiry."}

    prev_ts = base.filter(observed_at__lt=latest_ts).aggregate(Max("observed_at"))["observed_at__max"]
    prev_px_map = {}
    if prev_ts is not None:
        for r in base.filter(observed_at=prev_ts).values("strike_price", "option_type", "last_price"):
            prev_px_map[(float(r["strike_price"]), r["option_type"])] = float(r["last_price"] or 0.0)

    records = list(base.filter(observed_at=latest_ts).order_by("strike_price", "option_type"))
    spot = next((float(r.underlying_price) for r in records if r.underlying_price), None)
    if spot is None:
        fut = (
            PredictionFutureCandle1m.objects.using("prediction")
            .filter(contract__underlying__symbol=sym, contract__is_current=True)
            .order_by("-timestamp")
            .values_list("close", flat=True)
            .first()
        )
        spot = float(fut) if fut else 0.0

    by_strike: dict[float, dict] = {}
    total_ce_oi = 0
    total_pe_oi = 0
    total_ce_vol = 0
    total_pe_vol = 0
    total_ce_oichg = 0
    total_pe_oichg = 0
    ce_wall = (None, -1)
    pe_wall = (None, -1)

    for r in records:
        k = float(r.strike_price)
        ltp = float(r.last_price or 0.0)
        oi = int(r.open_interest or 0)
        oi_chg = int(r.oi_change or 0)
        prev_oi_raw = int(r.previous_open_interest or 0)
        prev_oi = prev_oi_raw if prev_oi_raw > 0 else max(0, oi - oi_chg)
        oi_chg_pct = round((oi_chg / prev_oi) * 100.0, 2) if prev_oi > 0 else 0.0
        vol = int(r.volume or 0)
        iv = float(r.implied_volatility or 0.0)
        iv_pct = round(iv * 100.0, 2) if 0 < iv <= 3.0 else round(iv, 2)
        prev_ltp = prev_px_map.get((k, r.option_type))
        px_chg = round(ltp - prev_ltp, 2) if prev_ltp is not None else 0.0
        buildup = _classify_option_buildup(px_chg, oi_chg)

        cell = {
            "option_symbol": r.option_symbol,
            "strike": k,
            "option_type": r.option_type,
            "ltp": round(ltp, 2),
            "price_chg": px_chg,
            "bid": round(float(r.bid_price), 2) if r.bid_price is not None else None,
            "ask": round(float(r.ask_price), 2) if r.ask_price is not None else None,
            "oi": oi,
            "prev_oi": prev_oi,
            "oi_change": oi_chg,
            "oi_change_pct": oi_chg_pct,
            "volume": vol,
            "iv_pct": iv_pct,
            "delta": round(float(r.delta), 4) if r.delta is not None else None,
            "gamma": round(float(r.gamma), 6) if r.gamma is not None else None,
            "theta": round(float(r.theta), 2) if r.theta is not None else None,
            "vega": round(float(r.vega), 2) if r.vega is not None else None,
            "buildup": buildup,
        }
        slot = by_strike.setdefault(k, {"strike": k, "CE": None, "PE": None})
        slot[r.option_type] = cell

        if r.option_type == "CE":
            total_ce_oi += oi
            total_ce_vol += vol
            total_ce_oichg += oi_chg
            if oi > ce_wall[1]:
                ce_wall = (k, oi)
        else:
            total_pe_oi += oi
            total_pe_vol += vol
            total_pe_oichg += oi_chg
            if oi > pe_wall[1]:
                pe_wall = (k, oi)

    strikes_sorted = sorted(by_strike.keys())
    atm_strike = min(strikes_sorted, key=lambda x: abs(x - spot)) if strikes_sorted and spot > 0 else (strikes_sorted[0] if strikes_sorted else 0.0)
    step = (
        min(round(strikes_sorted[i + 1] - strikes_sorted[i], 4) for i in range(len(strikes_sorted) - 1) if strikes_sorted[i + 1] > strikes_sorted[i])
        if len(strikes_sorted) > 1
        else 100.0
    )

    atm_pair = by_strike.get(atm_strike, {})
    atm_ce_iv = float((atm_pair.get("CE") or {}).get("iv_pct") or 0.0)
    atm_pe_iv = float((atm_pair.get("PE") or {}).get("iv_pct") or 0.0)
    iv_vals = [v for v in (atm_ce_iv, atm_pe_iv) if v > 0]
    atm_iv_pct = round(sum(iv_vals) / len(iv_vals), 2) if iv_vals else 16.0
    atm_straddle = round(
        float((atm_pair.get("CE") or {}).get("ltp") or 0.0) + float((atm_pair.get("PE") or {}).get("ltp") or 0.0),
        2,
    )

    now_ist = timezone.now().astimezone(IST)
    exp_close = datetime(exp_date.year, exp_date.month, exp_date.day, 15, 30, tzinfo=IST)
    dte_days = max(0.05, (exp_close - now_ist).total_seconds() / 86400.0)
    expected_move = round(spot * (atm_iv_pct / 100.0) * math.sqrt(dte_days / 365.0), 2) if spot > 0 else 0.0

    max_pain = _compute_max_pain(by_strike)
    pcr_oi = round(total_pe_oi / total_ce_oi, 3) if total_ce_oi > 0 else None
    pcr_vol = round(total_pe_vol / total_ce_vol, 3) if total_ce_vol > 0 else None

    rows = []
    for k in strikes_sorted:
        pair = by_strike[k]
        ce = pair.get("CE")
        pe = pair.get("PE")
        rows.append(
            {
                "strike": k,
                "is_atm": abs(k - atm_strike) < 1e-6,
                "combined_premium": round(float((ce or {}).get("ltp") or 0.0) + float((pe or {}).get("ltp") or 0.0), 2),
                "CE": ce,
                "PE": pe,
            }
        )

    lot_sizes = get_lot_sizes()
    return {
        "status": "ok",
        "symbol": sym,
        "lot_size": lot_sizes.get(sym, 1),
        "expiry": selected_exp,
        "expiries": expiries,
        "observed_at": latest_ts.isoformat(),
        "observed_at_ist": latest_ts.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
        "spot": round(spot, 2),
        "atm_strike": atm_strike,
        "strike_step": step,
        "dte_days": round(dte_days, 2),
        "atm_iv_pct": atm_iv_pct,
        "atm_straddle": atm_straddle,
        "expected_move_1sd": expected_move,
        "range_1sd": [round(spot - expected_move, 2), round(spot + expected_move, 2)],
        "max_pain": max_pain,
        "pcr_oi": pcr_oi,
        "pcr_volume": pcr_vol,
        "total_ce_oi": total_ce_oi,
        "total_pe_oi": total_pe_oi,
        "total_ce_oi_change": total_ce_oichg,
        "total_pe_oi_change": total_pe_oichg,
        "ce_wall": {"strike": ce_wall[0], "oi": ce_wall[1]} if ce_wall[0] is not None else None,
        "pe_wall": {"strike": pe_wall[0], "oi": pe_wall[1]} if pe_wall[0] is not None else None,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Strategy Wizard, Expiry Trades & Easy Options
# ---------------------------------------------------------------------------


def _pick_strike_by_offset(strikes: list[float], atm: float, offset_steps: int) -> float | None:
    if not strikes:
        return None
    idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - atm))
    target_idx = max(0, min(len(strikes) - 1, idx + offset_steps))
    return strikes[target_idx]


def _make_leg(by_strike: dict[float, dict], strike: float | None, opt_type: str, side: str, lots: int = 1, expiry: str = "") -> dict | None:
    if strike is None or strike not in by_strike:
        return None
    cell = by_strike[strike].get(opt_type)
    if not cell or float(cell.get("ltp") or 0.0) <= 0:
        return None
    return {
        "side": side,
        "option_type": opt_type,
        "strike": strike,
        "lots": lots,
        "price": float(cell["ltp"]),
        "iv": float(cell.get("iv_pct") or 16.0),
        "expiry": expiry,
        "option_symbol": cell.get("option_symbol", ""),
    }


def _build_named_candidates(chain: dict, view: str) -> list[dict]:
    rows = chain["rows"]
    by_strike = {r["strike"]: r for r in rows}
    strikes = [r["strike"] for r in rows]
    atm = chain["atm_strike"]
    exp = chain["expiry"]

    def leg(offset: int, opt: str, side: str, lots: int = 1):
        return _make_leg(by_strike, _pick_strike_by_offset(strikes, atm, offset), opt, side, lots, exp)

    # Distance to ~1-SD in strike steps
    step = max(1e-6, float(chain["strike_step"]))
    sd_steps = max(2, min(6, int(round(chain["expected_move_1sd"] / step))))
    wing_steps = sd_steps + 2

    templates = []
    v = str(view).lower().strip()
    if v in ("bullish", "up"):
        templates = [
            ("Bull Call Spread (ATM/+2)", "Defined-risk bullish debit spread", "Balanced", [leg(0, "CE", "BUY"), leg(2, "CE", "SELL")]),
            ("Bull Put Credit Spread (-1/-3)", "High-POP bullish theta spread", "Conservative", [leg(-1, "PE", "SELL"), leg(-3, "PE", "BUY")]),
            ("Jade Lizard (Zero Upside Risk)", "Short OTM PE + Bear Call Spread — collects high credit with zero upside risk", "Balanced", [leg(-2, "PE", "SELL"), leg(2, "CE", "SELL"), leg(4, "CE", "BUY")]),
            ("Call Ratio Spread (1×2)", "Buy ATM CE + Sell 2× OTM CE for controlled bullish drift", "Balanced", [leg(0, "CE", "BUY", 1), leg(2, "CE", "SELL", 2)]),
            ("Call Ratio Backspread (-1/+2)", "Strong upside breakout with capped downside", "Aggressive", [leg(0, "CE", "SELL", 1), leg(2, "CE", "BUY", 2)]),
            ("Long ATM Call", "Uncapped upside directional call", "Aggressive", [leg(0, "CE", "BUY")]),
        ]
    elif v in ("bearish", "down"):
        templates = [
            ("Bear Put Spread (ATM/-2)", "Defined-risk bearish debit spread", "Balanced", [leg(0, "PE", "BUY"), leg(-2, "PE", "SELL")]),
            ("Bear Call Credit Spread (+1/+3)", "High-POP bearish theta spread", "Conservative", [leg(1, "CE", "SELL"), leg(3, "CE", "BUY")]),
            ("Reverse Jade Lizard (Zero Downside Risk)", "Short OTM CE + Bull Put Spread — zero downside crash risk", "Balanced", [leg(2, "CE", "SELL"), leg(-2, "PE", "SELL"), leg(-4, "PE", "BUY")]),
            ("Put Ratio Spread (1×2)", "Buy ATM PE + Sell 2× OTM PE for gradual decline", "Balanced", [leg(0, "PE", "BUY", 1), leg(-2, "PE", "SELL", 2)]),
            ("Put Ratio Backspread (-1/+2)", "Strong breakdown with capped upside", "Aggressive", [leg(0, "PE", "SELL", 1), leg(-2, "PE", "BUY", 2)]),
            ("Long ATM Put", "Uncapped downside directional put", "Aggressive", [leg(0, "PE", "BUY")]),
        ]
    elif v in ("volatile", "big_move"):
        templates = [
            ("Long ATM Straddle", "Profits from sharp move in either direction", "Aggressive", [leg(0, "CE", "BUY"), leg(0, "PE", "BUY")]),
            ("Long OTM Strangle (±2)", "Lower-debit volatility breakout play", "Balanced", [leg(2, "CE", "BUY"), leg(-2, "PE", "BUY")]),
            ("Reverse Iron Fly", "Defined-risk volatility expansion play", "Conservative", [leg(0, "CE", "BUY"), leg(0, "PE", "BUY"), leg(3, "CE", "SELL"), leg(-3, "PE", "SELL")]),
            ("Reverse Iron Condor", "Defined-risk breakout beyond ±1SD range", "Conservative", [leg(1, "CE", "BUY"), leg(3, "CE", "SELL"), leg(-1, "PE", "BUY"), leg(-3, "PE", "SELL")]),
        ]
    else:  # neutral / flat / choppy
        templates = [
            ("Iron Condor (±1SD Wings)", "Defined-risk range-bound theta income", "Conservative", [leg(sd_steps, "CE", "SELL"), leg(wing_steps, "CE", "BUY"), leg(-sd_steps, "PE", "SELL"), leg(-wing_steps, "PE", "BUY")]),
            ("Iron Butterfly (ATM + ±1SD Wings)", "Maximum ATM credit with defined wing protection", "Balanced", [leg(0, "CE", "SELL"), leg(0, "PE", "SELL"), leg(sd_steps, "CE", "BUY"), leg(-sd_steps, "PE", "BUY")]),
            ("Broken-Wing Iron Butterfly", "Asymmetric wing hedge tilted slightly bullish", "Balanced", [leg(0, "CE", "SELL"), leg(0, "PE", "SELL"), leg(sd_steps + 1, "CE", "BUY"), leg(-sd_steps, "PE", "BUY")]),
            ("Long Call Butterfly (1-2-1)", "Ultra-low debit pin play around ATM", "Conservative", [leg(-2, "CE", "BUY", 1), leg(0, "CE", "SELL", 2), leg(2, "CE", "BUY", 1)]),
            ("Short OTM Strangle (±1SD)", "Wide breakeven theta seller (naked wings)", "Aggressive", [leg(sd_steps, "CE", "SELL"), leg(-sd_steps, "PE", "SELL")]),
            ("Short ATM Straddle", "Maximum ATM theta decay (naked risk)", "Aggressive", [leg(0, "CE", "SELL"), leg(0, "PE", "SELL")]),
        ]

    out = []
    for name, desc, risk_tier, raw_legs in templates:
        valid_legs = [lg for lg in raw_legs if lg is not None]
        if len(valid_legs) != len(raw_legs):
            continue
        out.append({"name": name, "description": desc, "risk_tier": risk_tier, "legs": valid_legs})
    return out


def run_strategy_wizard(
    symbol: str,
    *,
    expiry: str | None = None,
    view: str = "neutral",
    target_price: float | None = None,
) -> dict:
    """Rank live risk-defined & directional strategies for the selected view and target."""
    chain = get_option_chain_payload(symbol, expiry_str=expiry)
    if chain.get("status") != "ok":
        return chain

    tp = float(target_price) if target_price else None
    candidates = _build_named_candidates(chain, view)
    ranked = []
    for c in candidates:
        ev = evaluate_strategy_payoff(
            c["legs"],
            spot=chain["spot"],
            lot_size=chain["lot_size"],
            dte_days=chain["dte_days"],
            atm_iv=chain["atm_iv_pct"] / 100.0,
            target_price=tp,
            grid_points=61,
        )
        m = ev["metrics"]
        ranked.append(
            {
                "name": c["name"],
                "description": c["description"],
                "risk_tier": c["risk_tier"],
                "legs": c["legs"],
                "metrics": m,
            }
        )

    ranked.sort(
        key=lambda item: (
            1 if item["metrics"].get("unlimited_loss") else 0,
            -(item["metrics"].get("target_pnl") if tp is not None and item["metrics"].get("target_pnl") is not None else item["metrics"].get("pop_pct", 0.0)),
        )
    )
    return {
        "status": "ok",
        "symbol": chain["symbol"],
        "expiry": chain["expiry"],
        "spot": chain["spot"],
        "atm_strike": chain["atm_strike"],
        "dte_days": chain["dte_days"],
        "atm_iv_pct": chain["atm_iv_pct"],
        "expected_move_1sd": chain["expected_move_1sd"],
        "max_pain": chain["max_pain"],
        "view": view,
        "target_price": tp,
        "strategies": ranked,
    }


def get_expiry_trades_payload(symbol: str, expiry: str | None = None) -> dict:
    """Generate near-expiry high-theta & OI-wall anchored strategy candidates."""
    chain = get_option_chain_payload(symbol, expiry_str=expiry)
    if chain.get("status") != "ok":
        return chain

    by_strike = {r["strike"]: r for r in chain["rows"]}
    strikes = [r["strike"] for r in chain["rows"]]
    exp = chain["expiry"]
    atm = chain["atm_strike"]
    mp = chain["max_pain"] or atm
    ce_wall_k = (chain.get("ce_wall") or {}).get("strike")
    pe_wall_k = (chain.get("pe_wall") or {}).get("strike")

    def leg_at(k, opt, side):
        return _make_leg(by_strike, k, opt, side, 1, exp)

    def leg_off(base_k, off, opt, side):
        return _make_leg(by_strike, _pick_strike_by_offset(strikes, base_k, off), opt, side, 1, exp)

    ideas = [
        (
            f"Max-Pain Iron Fly ({int(mp)})",
            "Pinned at Option Chain Max Pain with ±3-step protective wings.",
            [leg_at(mp, "CE", "SELL"), leg_at(mp, "PE", "SELL"), leg_off(mp, 3, "CE", "BUY"), leg_off(mp, -3, "PE", "BUY")],
        ),
        (
            "OI-Wall Iron Condor",
            f"Sells highest Call OI wall ({ce_wall_k}) & Put OI wall ({pe_wall_k}) with 2-step wings.",
            [
                leg_at(ce_wall_k, "CE", "SELL"),
                leg_off(ce_wall_k, 2, "CE", "BUY") if ce_wall_k else None,
                leg_at(pe_wall_k, "PE", "SELL"),
                leg_off(pe_wall_k, -2, "PE", "BUY") if pe_wall_k else None,
            ],
        ),
        (
            f"Put-Wall Credit Spread ({pe_wall_k})",
            "Collects theta below strongest Put OI support wall.",
            [leg_at(pe_wall_k, "PE", "SELL"), leg_off(pe_wall_k, -2, "PE", "BUY") if pe_wall_k else None],
        ),
        (
            f"Call-Wall Credit Spread ({ce_wall_k})",
            "Collects theta above strongest Call OI resistance wall.",
            [leg_at(ce_wall_k, "CE", "SELL"), leg_off(ce_wall_k, 2, "CE", "BUY") if ce_wall_k else None],
        ),
        (
            f"ATM Expiry Straddle Decay ({int(atm)})",
            "Pure expiry ATM theta harvest (monitor 1-SD breakeven closely).",
            [leg_at(atm, "CE", "SELL"), leg_at(atm, "PE", "SELL")],
        ),
    ]

    trades = []
    for name, thesis, raw_legs in ideas:
        valid = [lg for lg in raw_legs if lg is not None]
        if len(valid) != len(raw_legs):
            continue
        ev = evaluate_strategy_payoff(
            valid,
            spot=chain["spot"],
            lot_size=chain["lot_size"],
            dte_days=chain["dte_days"],
            atm_iv=chain["atm_iv_pct"] / 100.0,
            grid_points=61,
        )
        trades.append({"name": name, "thesis": thesis, "legs": valid, "metrics": ev["metrics"]})

    return {
        "status": "ok",
        "symbol": chain["symbol"],
        "expiry": chain["expiry"],
        "dte_days": chain["dte_days"],
        "spot": chain["spot"],
        "max_pain": chain["max_pain"],
        "ce_wall": chain["ce_wall"],
        "pe_wall": chain["pe_wall"],
        "atm_straddle": chain["atm_straddle"],
        "expected_move_1sd": chain["expected_move_1sd"],
        "range_1sd": chain["range_1sd"],
        "trades": trades,
    }


# ---------------------------------------------------------------------------
# OI Charts, Multistrike OI, Live Options Charts, Multi Straddle-Strangle
# ---------------------------------------------------------------------------


def get_oi_charts_payload(symbol: str, expiry: str | None = None, days: int = 3) -> dict:
    """Strike-wise OI & OI Change plus intraday/multi-day aggregate OI & PCR series."""
    chain = get_option_chain_payload(symbol, expiry_str=expiry)
    if chain.get("status") != "ok":
        return chain

    # Keep focused window around ATM (25 strikes centered on ATM)
    rows = chain["rows"]
    atm_idx = next((i for i, r in enumerate(rows) if r["is_atm"]), len(rows) // 2)
    start = max(0, atm_idx - 12)
    end = min(len(rows), atm_idx + 13)
    strike_bars = []
    for r in rows[start:end]:
        ce = r.get("CE") or {}
        pe = r.get("PE") or {}
        strike_bars.append(
            {
                "strike": r["strike"],
                "is_atm": r["is_atm"],
                "ce_oi": int(ce.get("oi") or 0),
                "pe_oi": int(pe.get("oi") or 0),
                "ce_oi_change": int(ce.get("oi_change") or 0),
                "pe_oi_change": int(pe.get("oi_change") or 0),
                "ce_oi_change_pct": float(ce.get("oi_change_pct") or 0.0),
                "pe_oi_change_pct": float(pe.get("oi_change_pct") or 0.0),
            }
        )

    exp_date = date.fromisoformat(chain["expiry"])
    cutoff = timezone.now() - timedelta(days=max(1, min(15, int(days))))
    agg_qs = (
        OptionChainAggregateSnapshot.objects.using("options")
        .filter(underlying_symbol=chain["symbol"], expiry_date=exp_date, observed_at__gte=cutoff)
        .order_by("observed_at")
    )
    agg_series = []
    for a in agg_qs:
        call_oi = int(a.call_oi or 0)
        put_oi = int(a.put_oi or 0)
        agg_series.append(
            {
                "time_ist": a.observed_at.astimezone(IST).strftime("%m-%d %H:%M"),
                "spot": round(float(a.underlying_price), 2) if a.underlying_price else None,
                "call_oi": call_oi,
                "put_oi": put_oi,
                "pcr": round(put_oi / call_oi, 3) if call_oi > 0 else None,
            }
        )

    return {
        "status": "ok",
        "symbol": chain["symbol"],
        "expiry": chain["expiry"],
        "spot": chain["spot"],
        "atm_strike": chain["atm_strike"],
        "max_pain": chain["max_pain"],
        "pcr_oi": chain["pcr_oi"],
        "ce_wall": chain["ce_wall"],
        "pe_wall": chain["pe_wall"],
        "strike_bars": strike_bars,
        "aggregate_series": agg_series,
    }


def get_multistrike_oi_payload(
    symbol: str,
    *,
    expiry: str | None = None,
    legs_spec: list[tuple[float, str]] | None = None,
    days: int = 3,
) -> dict:
    """Return OI, OI-Change, LTP, and IV time-series for up to 6 selected (strike, CE/PE) contracts."""
    chain = get_option_chain_payload(symbol, expiry_str=expiry)
    if chain.get("status") != "ok":
        return chain

    exp_date = date.fromisoformat(chain["expiry"])
    strikes = [r["strike"] for r in chain["rows"]]
    atm = chain["atm_strike"]

    if not legs_spec:
        # Default: ATM CE, ATM PE, +1 CE, -1 PE
        up1 = _pick_strike_by_offset(strikes, atm, 1)
        dn1 = _pick_strike_by_offset(strikes, atm, -1)
        legs_spec = [(atm, "CE"), (atm, "PE")]
        if up1 is not None and up1 != atm:
            legs_spec.append((up1, "CE"))
        if dn1 is not None and dn1 != atm:
            legs_spec.append((dn1, "PE"))
    legs_spec = legs_spec[:6]

    cutoff = timezone.now() - timedelta(days=max(1, min(15, int(days))))
    target_strikes = sorted({float(k) for k, _ in legs_spec})
    qs = (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=chain["symbol"],
            expiry_date=exp_date,
            strike_price__in=target_strikes,
            observed_at__gte=cutoff,
        )
        .order_by("observed_at")
        .values("observed_at", "strike_price", "option_type", "open_interest", "oi_change", "last_price", "implied_volatility", "underlying_price")
    )

    series_map = {f"{int(k) if float(k).is_integer() else k} {t}": [] for k, t in legs_spec}
    wanted = {(float(k), str(t).upper()) for k, t in legs_spec}

    for row in qs:
        key_pair = (float(row["strike_price"]), row["option_type"])
        if key_pair not in wanted:
            continue
        k = key_pair[0]
        label = f"{int(k) if k.is_integer() else k} {key_pair[1]}"
        iv_raw = float(row["implied_volatility"] or 0.0)
        iv_pct = round(iv_raw * 100.0, 2) if 0 < iv_raw <= 3.0 else round(iv_raw, 2)
        series_map[label].append(
            {
                "time_ist": row["observed_at"].astimezone(IST).strftime("%m-%d %H:%M"),
                "oi": int(row["open_interest"] or 0),
                "oi_change": int(row["oi_change"] or 0),
                "ltp": round(float(row["last_price"] or 0.0), 2),
                "iv_pct": iv_pct,
                "spot": round(float(row["underlying_price"]), 2) if row["underlying_price"] else None,
            }
        )

    return {
        "status": "ok",
        "symbol": chain["symbol"],
        "expiry": chain["expiry"],
        "spot": chain["spot"],
        "atm_strike": atm,
        "available_strikes": strikes,
        "series": series_map,
    }


def get_straddle_strangle_payload(
    symbol: str,
    *,
    expiry: str | None = None,
    days: int = 3,
    pairs: list[tuple[float, float, str]] | None = None,
) -> dict:
    """Compare combined CE+PE premium decay curves of multiple Straddles & Strangles over time."""
    chain = get_option_chain_payload(symbol, expiry_str=expiry)
    if chain.get("status") != "ok":
        return chain

    exp_date = date.fromisoformat(chain["expiry"])
    strikes = [r["strike"] for r in chain["rows"]]
    atm = chain["atm_strike"]
    if not pairs:
        u1 = _pick_strike_by_offset(strikes, atm, 1) or atm
        d1 = _pick_strike_by_offset(strikes, atm, -1) or atm
        u2 = _pick_strike_by_offset(strikes, atm, 2) or atm
        d2 = _pick_strike_by_offset(strikes, atm, -2) or atm
        pairs = [
            (atm, atm, f"ATM Straddle ({int(atm)})"),
            (u1, d1, f"Strangle ±1 ({int(u1)}CE / {int(d1)}PE)"),
            (u2, d2, f"Strangle ±2 ({int(u2)}CE / {int(d2)}PE)"),
        ]

    needed_strikes = sorted({k for ce_k, pe_k, _ in pairs for k in (ce_k, pe_k)})
    cutoff = timezone.now() - timedelta(days=max(1, min(15, int(days))))
    qs = (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=chain["symbol"],
            expiry_date=exp_date,
            strike_price__in=needed_strikes,
            observed_at__gte=cutoff,
        )
        .order_by("observed_at")
        .values("observed_at", "strike_price", "option_type", "last_price", "underlying_price")
    )

    by_ts: dict[datetime, dict] = defaultdict(dict)
    spot_by_ts: dict[datetime, float] = {}
    for row in qs:
        ts = row["observed_at"]
        by_ts[ts][(float(row["strike_price"]), row["option_type"])] = float(row["last_price"] or 0.0)
        if row["underlying_price"]:
            spot_by_ts[ts] = float(row["underlying_price"])

    curves = {}
    for ce_k, pe_k, label in pairs:
        pts = []
        first_val = None
        for ts in sorted(by_ts.keys()):
            slot = by_ts[ts]
            ce_px = slot.get((ce_k, "CE"))
            pe_px = slot.get((pe_k, "PE"))
            if ce_px is None or pe_px is None:
                continue
            comb = round(ce_px + pe_px, 2)
            if first_val is None and comb > 0:
                first_val = comb
            decay_pct = round((comb - first_val) / first_val * 100.0, 2) if first_val else 0.0
            pts.append(
                {
                    "time_ist": ts.astimezone(IST).strftime("%m-%d %H:%M"),
                    "combined_premium": comb,
                    "ce_ltp": round(ce_px, 2),
                    "pe_ltp": round(pe_px, 2),
                    "decay_pct": decay_pct,
                    "spot": round(spot_by_ts.get(ts, 0.0), 2) if ts in spot_by_ts else None,
                }
            )
        curves[label] = pts

    return {
        "status": "ok",
        "symbol": chain["symbol"],
        "expiry": chain["expiry"],
        "spot": chain["spot"],
        "atm_strike": atm,
        "available_strikes": strikes,
        "curves": curves,
    }


def get_intraday_iv_charts_payload(
    symbol: str,
    *,
    expiry: str | None = None,
    days: int = 3,
    custom_strike: float | None = None,
    min_iv_rise: float = 0.40,
    max_iv_cap: float = 24.0,
    delta_min: float = 0.60,
    delta_max: float = 0.70,
) -> dict:
    """Build Intraday IV Charts (ATM IV + 0.60-0.70Δ ITM CE/PE IV + Custom Strike IV + Smile/Skew) & Rising-IV Buyer Alert."""
    chain = get_option_chain_payload(symbol, expiry_str=expiry)
    if chain.get("status") != "ok":
        return chain

    exp_date = date.fromisoformat(chain["expiry"])
    spot = float(chain.get("spot") or 0.0)
    atm = float(chain.get("atm_strike") or 0.0)
    dte_days = max(1, int(chain.get("dte_days") or 7))
    t_yrs = max(1 / 365.0, dte_days / 365.0)
    base_iv = max(0.08, float(chain.get("atm_iv_pct") or 16.0) / 100.0)
    rows = chain.get("rows") or []
    strikes = [float(r["strike"]) for r in rows]

    def _row_greeks(row_obj: dict, opt_type: str) -> dict:
        side = row_obj.get(opt_type) or {}
        k = float(row_obj["strike"])
        iv_pct = float(side.get("iv_pct") or 0.0)
        iv_dec = (iv_pct / 100.0) if iv_pct > 0.5 else base_iv
        g = bs_price_and_greeks(spot, k, t_yrs, iv_dec, opt_type) if spot > 0 else {"delta": 0.5, "theta": 0.0, "vega": 0.0, "price": 0.0}
        raw_d = side.get("delta")
        delta_v = float(raw_d) if (raw_d is not None and abs(float(raw_d)) > 1e-4) else float(g["delta"])
        return {
            "strike": k,
            "option_type": opt_type,
            "ltp": round(float(side.get("ltp") or g["price"]), 2),
            "iv_pct": round(iv_pct if iv_pct > 0 else iv_dec * 100.0, 2),
            "delta": round(delta_v, 3),
            "theta": round(float(g["theta"]), 2),
            "vega": round(float(g["vega"]), 2),
            "oi": int(side.get("oi") or 0),
        }

    # Auto-pick 0.60–0.70 Delta ITM Call & Put strikes (closest to midpoint 0.65!)
    mid_delta = (float(delta_min) + float(delta_max)) / 2.0
    ce_cands = [_row_greeks(r, "CE") for r in rows if r.get("CE")]
    pe_cands = [_row_greeks(r, "PE") for r in rows if r.get("PE")]

    def _pick_delta_leg(cands: list[dict]) -> dict | None:
        if not cands:
            return None
        in_band = [c for c in cands if float(delta_min) <= abs(c["delta"]) <= float(delta_max)]
        pool = in_band or cands
        return min(pool, key=lambda c: abs(abs(c["delta"]) - mid_delta))

    target_ce = _pick_delta_leg(ce_cands)
    target_pe = _pick_delta_leg(pe_cands)

    needed_strikes = {atm}
    if target_ce:
        needed_strikes.add(target_ce["strike"])
    if target_pe:
        needed_strikes.add(target_pe["strike"])
    cust_k = float(custom_strike) if (custom_strike is not None and float(custom_strike) > 0) else None
    if cust_k is not None:
        needed_strikes.add(cust_k)

    cutoff = timezone.now() - timedelta(days=max(1, min(15, int(days))))
    qs = (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=chain["symbol"],
            expiry_date=exp_date,
            strike_price__in=sorted(needed_strikes),
            observed_at__gte=cutoff,
        )
        .order_by("observed_at")
        .values("observed_at", "strike_price", "option_type", "implied_volatility", "last_price", "underlying_price")
    )

    by_ts: dict[datetime, dict] = defaultdict(dict)
    spot_by_ts: dict[datetime, float] = {}
    for rec in qs:
        ts = rec["observed_at"]
        iv_raw = float(rec["implied_volatility"] or 0.0)
        iv_pct = round(iv_raw * 100.0, 2) if 0 < iv_raw <= 3.0 else round(iv_raw, 2)
        if iv_pct <= 0.1:
            continue
        by_ts[ts][(float(rec["strike_price"]), rec["option_type"])] = {
            "iv_pct": iv_pct,
            "ltp": round(float(rec["last_price"] or 0.0), 2),
        }
        if rec["underlying_price"]:
            spot_by_ts[ts] = float(rec["underlying_price"])

    curves: dict[str, list[dict]] = defaultdict(list)
    atm_avg_series: list[dict] = []
    ts_sorted = sorted(by_ts.keys())
    ce_lbl = f"0.65Δ Call ({int(target_ce['strike'])} CE)" if target_ce else None
    pe_lbl = f"0.65Δ Put ({int(target_pe['strike'])} PE)" if target_pe else None

    for ts in ts_sorted:
        t_lbl = ts.astimezone(IST).strftime("%m-%d %H:%M")
        slot = by_ts[ts]
        sp_v = round(spot_by_ts.get(ts, spot), 2)
        c_atm = slot.get((atm, "CE"))
        p_atm = slot.get((atm, "PE"))
        if c_atm:
            curves[f"ATM Call IV ({int(atm)} CE)"].append({"time_ist": t_lbl, "iv_pct": c_atm["iv_pct"], "ltp": c_atm["ltp"], "spot": sp_v})
        if p_atm:
            curves[f"ATM Put IV ({int(atm)} PE)"].append({"time_ist": t_lbl, "iv_pct": p_atm["iv_pct"], "ltp": p_atm["ltp"], "spot": sp_v})
        atm_vals = [x["iv_pct"] for x in (c_atm, p_atm) if x]
        if atm_vals:
            avg_iv = round(sum(atm_vals) / len(atm_vals), 2)
            pt = {"time_ist": t_lbl, "iv_pct": avg_iv, "spot": sp_v, "day": ts.astimezone(IST).date().isoformat()}
            curves[f"ATM Avg IV ({int(atm)})"].append(pt)
            atm_avg_series.append(pt)
        if target_ce and ce_lbl:
            tc = slot.get((target_ce["strike"], "CE"))
            if tc:
                curves[ce_lbl].append({"time_ist": t_lbl, "iv_pct": tc["iv_pct"], "ltp": tc["ltp"], "spot": sp_v})
        if target_pe and pe_lbl:
            tp = slot.get((target_pe["strike"], "PE"))
            if tp:
                curves[pe_lbl].append({"time_ist": t_lbl, "iv_pct": tp["iv_pct"], "ltp": tp["ltp"], "spot": sp_v})
        if cust_k is not None:
            cc = slot.get((cust_k, "CE"))
            cp = slot.get((cust_k, "PE"))
            if cc:
                curves[f"Custom {int(cust_k)} CE IV"].append({"time_ist": t_lbl, "iv_pct": cc["iv_pct"], "ltp": cc["ltp"], "spot": sp_v})
            if cp:
                curves[f"Custom {int(cust_k)} PE IV"].append({"time_ist": t_lbl, "iv_pct": cp["iv_pct"], "ltp": cp["ltp"], "spot": sp_v})

    # IV Smile / Skew across ATM ± 8 strikes
    atm_idx = min(range(len(rows)), key=lambda i: abs(float(rows[i]["strike"]) - atm)) if rows else 0
    lo_i = max(0, atm_idx - 8)
    hi_i = min(len(rows), atm_idx + 9)
    smile = []
    for r in rows[lo_i:hi_i]:
        cg = _row_greeks(r, "CE") if r.get("CE") else None
        pg = _row_greeks(r, "PE") if r.get("PE") else None
        smile.append({
            "strike": float(r["strike"]),
            "is_atm": abs(float(r["strike"]) - atm) < 1e-6,
            "ce_iv": cg["iv_pct"] if cg else None,
            "pe_iv": pg["iv_pct"] if pg else None,
            "ce_delta": cg["delta"] if cg else None,
            "pe_delta": pg["delta"] if pg else None,
            "ce_ltp": cg["ltp"] if cg else None,
            "pe_ltp": pg["ltp"] if pg else None,
        })

    # Determine Live Direction using recent 15m/5m futures Supertrend + close slope
    direction = "NEUTRAL"
    dir_reason = "Waiting for clear trend"
    try:
        from chain.backtesting_engine import _calc_supertrend, _load_raw_bars_with_warmup
        import numpy as _np
        b15, _ = _load_raw_bars_with_warmup(chain["symbol"], "15m", "1w")
        if len(b15) >= 20:
            hi_a = _np.array([b["high"] for b in b15], dtype=_np.float64)
            lo_a = _np.array([b["low"] for b in b15], dtype=_np.float64)
            cl_a = _np.array([b["close"] for b in b15], dtype=_np.float64)
            st_dir, _ = _calc_supertrend(hi_a, lo_a, cl_a, 10, 3.0)
            st_last = int(st_dir[-1])
            ema_fast = float(_np.mean(cl_a[-5:]))
            ema_slow = float(_np.mean(cl_a[-15:]))
            if st_last == 1:
                direction = "BULLISH"
                dir_reason = f"15m Supertrend UP (Spot ₹{cl_a[-1]:.0f}, 5-bar avg ₹{ema_fast:.0f})"
            elif st_last == -1:
                direction = "BEARISH"
                dir_reason = f"15m Supertrend DOWN (Spot ₹{cl_a[-1]:.0f}, 5-bar avg ₹{ema_fast:.0f})"
            elif ema_fast > ema_slow:
                direction = "BULLISH"
                dir_reason = "Short-term momentum UP"
            elif ema_fast < ema_slow:
                direction = "BEARISH"
                dir_reason = "Short-term momentum DOWN"
    except Exception:
        pass

    # Evaluate Live Rising-IV Expansion State (Podcast Option Buyer Rule!)
    latest_iv = atm_avg_series[-1]["iv_pct"] if atm_avg_series else round(base_iv * 100.0, 2)
    latest_time = atm_avg_series[-1]["time_ist"] if atm_avg_series else chain.get("observed_at_ist", "")
    latest_day = atm_avg_series[-1]["day"] if atm_avg_series else ""
    today_pts = [p["iv_pct"] for p in atm_avg_series if p["day"] == latest_day] or [latest_iv]
    today_iv_low = min(today_pts)
    today_iv_high = max(today_pts)
    lookback_iv = atm_avg_series[max(0, len(atm_avg_series) - 4)]["iv_pct"] if len(atm_avg_series) >= 2 else latest_iv
    prev_iv = atm_avg_series[-2]["iv_pct"] if len(atm_avg_series) >= 2 else latest_iv
    iv_chg_recent = round(latest_iv - lookback_iv, 2)
    iv_chg_step = round(latest_iv - prev_iv, 2)
    iv_chg_from_low = round(latest_iv - today_iv_low, 2)

    min_rise = max(0.05, float(min_iv_rise))
    max_cap = max(10.0, float(max_iv_cap))
    if (iv_chg_recent >= min_rise and iv_chg_step >= -0.05) or (iv_chg_from_low >= min_rise * 1.6 and iv_chg_step > 0):
        iv_state, iv_tone = "RISING (VEGA TAILWIND)", "bull"
    elif iv_chg_recent <= -min_rise:
        iv_state, iv_tone = "FALLING (IV CRUSH — AVOID BUY)", "bear"
    else:
        iv_state, iv_tone = "FLAT / STABLE", "neutral"

    rec_leg = target_ce if direction == "BULLISH" else (target_pe if direction == "BEARISH" else target_ce)
    iv_below_cap = latest_iv <= max_cap
    trigger_active = (iv_state.startswith("RISING")) and iv_below_cap and (direction in ("BULLISH", "BEARISH")) and (rec_leg is not None)
    alert_signal = {
        "trigger_active": trigger_active,
        "signal_key": f"{chain['symbol']}:{chain['expiry']}:{int(rec_leg['strike']) if rec_leg else 0}{rec_leg['option_type'] if rec_leg else ''}:{latest_time}",
        "iv_state": iv_state,
        "iv_tone": iv_tone,
        "latest_atm_iv": latest_iv,
        "latest_time_ist": latest_time,
        "today_iv_low": today_iv_low,
        "today_iv_high": today_iv_high,
        "iv_chg_recent": iv_chg_recent,
        "iv_chg_step": iv_chg_step,
        "iv_chg_from_low": iv_chg_from_low,
        "iv_below_cap": iv_below_cap,
        "min_iv_rise": min_rise,
        "max_iv_cap": max_cap,
        "direction": direction,
        "direction_reason": dir_reason,
        "recommended_leg": rec_leg,
        "suggested_sl_ltp": round(rec_leg["ltp"] * 0.70, 1) if rec_leg else None,
        "suggested_target_ltp": round(rec_leg["ltp"] * 1.60, 1) if rec_leg else None,
        "action_title": (
            f"BUY {chain['symbol']} {int(rec_leg['strike'])} {rec_leg['option_type']} (Δ {rec_leg['delta']:+.2f})"
            if rec_leg
            else "NO STRIKE"
        ),
        "reason": (
            f"ATM IV rising ({iv_chg_recent:+.2f}% recent / {iv_chg_from_low:+.2f}% off day low, IV {latest_iv:.2f}% ≤ cap {max_cap:.0f}%) + {dir_reason}"
            if trigger_active
            else (
                f"ATM IV {latest_iv:.2f}% exceeds Max IV Cap {max_cap:.0f}% (options pricey — wait for pullback)"
                if (iv_state.startswith("RISING") and not iv_below_cap)
                else f"Waiting for Rising IV (≥ +{min_rise:.2f}%) + clear trend — currently {iv_state} ({iv_chg_recent:+.2f}%) & {direction}."
            )
        ),
    }

    return {
        "status": "ok",
        "symbol": chain["symbol"],
        "expiry": chain["expiry"],
        "spot": spot,
        "atm_strike": atm,
        "dte_days": dte_days,
        "available_strikes": strikes,
        "target_ce": target_ce,
        "target_pe": target_pe,
        "curves": dict(curves),
        "smile": smile,
        "alert_signal": alert_signal,
    }


# ---------------------------------------------------------------------------
# Cross-Market: Stocks Data, Heat Map, Options Screener, Technical Signals
# ---------------------------------------------------------------------------


def get_stocks_overview_payload() -> dict:
    """Build Stocks Data & Heat Map table across all 12 banking instruments (with NSE Delivery %)."""
    lot_sizes = get_lot_sizes()
    delivery_data = get_nse_delivery_map()
    deliv_by_sym = delivery_data.get("by_symbol") or {}
    rows = []
    for sym in SUPPORTED_SYMBOLS:
        # Latest 2 daily or 1m futures bars for day change & buildup
        c1m_latest = (
            PredictionFutureCandle1m.objects.using("prediction")
            .filter(contract__underlying__symbol=sym, contract__is_current=True)
            .order_by("-timestamp")
            .values("close", "open_interest", "volume", "timestamp")
            .first()
        )
        daily_bars = list(
            PredictionAggregateCandle.objects.using("prediction")
            .filter(future_contract__underlying__symbol=sym, future_contract__is_current=True, timeframe="1d")
            .order_by("-timestamp")[:2]
            .values("close", "open_interest", "timestamp", "is_complete")
        )

        ltp = float(c1m_latest["close"]) if c1m_latest else (float(daily_bars[0]["close"]) if daily_bars else 0.0)
        cur_oi = int(c1m_latest["open_interest"] or 0) if c1m_latest else 0
        prev_close = None
        prev_oi = None
        if len(daily_bars) >= 2:
            prev_close = float(daily_bars[1]["close"])
            prev_oi = int(daily_bars[1]["open_interest"] or 0)
        elif len(daily_bars) == 1:
            prev_close = float(daily_bars[0]["close"])
            prev_oi = int(daily_bars[0]["open_interest"] or 0)

        px_chg_pct = round((ltp - prev_close) / prev_close * 100.0, 2) if prev_close and prev_close > 0 else 0.0
        oi_chg_pct = round((cur_oi - prev_oi) / prev_oi * 100.0, 2) if prev_oi and prev_oi > 0 else 0.0
        fut_buildup = _classify_option_buildup(px_chg_pct, oi_chg_pct)

        chain = get_option_chain_payload(sym)
        if chain.get("status") == "ok":
            atm_iv = chain["atm_iv_pct"]
            pcr = chain["pcr_oi"]
            mp = chain["max_pain"]
            ce_wall = (chain.get("ce_wall") or {}).get("strike")
            pe_wall = (chain.get("pe_wall") or {}).get("strike")
            exp = chain["expiry"]
            atm_straddle = chain["atm_straddle"]
        else:
            atm_iv = pcr = mp = ce_wall = pe_wall = exp = atm_straddle = None

        d_info = deliv_by_sym.get(sym) or {}
        rows.append(
            {
                "symbol": sym,
                "lot_size": lot_sizes.get(sym, 1),
                "ltp": round(ltp, 2),
                "price_chg_pct": px_chg_pct,
                "fut_oi": cur_oi,
                "fut_oi_chg_pct": oi_chg_pct,
                "fut_buildup": fut_buildup,
                "delivery_pct": d_info.get("delivery_pct"),
                "delivery_qty": d_info.get("delivery_qty"),
                "delivery_date": delivery_data.get("trade_date"),
                "expiry": exp,
                "atm_iv_pct": atm_iv,
                "atm_straddle": atm_straddle,
                "pcr_oi": pcr,
                "max_pain": mp,
                "ce_wall": ce_wall,
                "pe_wall": pe_wall,
            }
        )

    rows.sort(key=lambda r: (0 if r["symbol"] == "BANKNIFTY" else 1, -abs(r["price_chg_pct"])))
    return {
        "status": "ok",
        "delivery_date": delivery_data.get("trade_date"),
        "generated_at_ist": timezone.now().astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "rows": rows,
    }


def run_options_screener(
    *,
    symbol: str = "ALL",
    option_type: str = "ALL",
    moneyness: str = "ALL",
    min_iv: float | None = None,
    max_iv: float | None = None,
    min_abs_delta: float | None = None,
    max_abs_delta: float | None = None,
    min_oi: int = 0,
    min_volume: int = 0,
    buildup: str = "ALL",
    sort_by: str = "oi",
    limit: int = 80,
) -> dict:
    """Screen latest option chain contracts across all 12 banking symbols."""
    sym_arg = str(symbol).upper().strip()
    target_syms = list(SUPPORTED_SYMBOLS) if sym_arg == "ALL" else ([sym_arg] if sym_arg in SUPPORTED_SYMBOLS else [])
    if not target_syms:
        raise ValueError(f"Unsupported symbol filter: {symbol}")

    opt_filter = str(option_type).upper().strip()
    mon_filter = str(moneyness).upper().strip()
    b_filter = str(buildup).strip()
    results = []

    for sym in target_syms:
        chain = get_option_chain_payload(sym)
        if chain.get("status") != "ok":
            continue
        spot = chain["spot"]
        atm = chain["atm_strike"]
        for row in chain["rows"]:
            k = row["strike"]
            for side_key in ("CE", "PE"):
                if opt_filter in ("CE", "PE") and side_key != opt_filter:
                    continue
                cell = row.get(side_key)
                if not cell or float(cell.get("ltp") or 0.0) <= 0:
                    continue
                if abs(k - atm) < 1e-6:
                    mon = "ATM"
                elif (side_key == "CE" and k < spot) or (side_key == "PE" and k > spot):
                    mon = "ITM"
                else:
                    mon = "OTM"
                if mon_filter in ("ITM", "ATM", "OTM") and mon != mon_filter:
                    continue

                iv = float(cell.get("iv_pct") or 0.0)
                if min_iv is not None and iv < min_iv:
                    continue
                if max_iv is not None and iv > max_iv:
                    continue

                abs_d = abs(float(cell["delta"])) if cell.get("delta") is not None else None
                if min_abs_delta is not None and (abs_d is None or abs_d < min_abs_delta):
                    continue
                if max_abs_delta is not None and (abs_d is None or abs_d > max_abs_delta):
                    continue

                oi = int(cell.get("oi") or 0)
                vol = int(cell.get("volume") or 0)
                if oi < int(min_oi or 0):
                    continue
                if vol < int(min_volume or 0):
                    continue
                if b_filter != "ALL" and cell.get("buildup") != b_filter:
                    continue

                otm_pct = round((k - spot) / spot * 100.0, 2) if spot > 0 else 0.0
                results.append(
                    {
                        "symbol": sym,
                        "expiry": chain["expiry"],
                        "lot_size": chain["lot_size"],
                        "spot": spot,
                        "strike": k,
                        "option_type": side_key,
                        "moneyness": mon,
                        "otm_pct": otm_pct,
                        "ltp": cell["ltp"],
                        "price_chg": cell["price_chg"],
                        "iv_pct": iv,
                        "oi": oi,
                        "prev_oi": cell.get("prev_oi", 0),
                        "oi_change": cell["oi_change"],
                        "oi_change_pct": cell.get("oi_change_pct", 0.0),
                        "volume": vol,
                        "delta": cell["delta"],
                        "theta": cell["theta"],
                        "vega": cell["vega"],
                        "buildup": cell["buildup"],
                        "option_symbol": cell["option_symbol"],
                    }
                )

    sort_key_map = {
        "oi": lambda r: r["oi"],
        "oi_change": lambda r: abs(r["oi_change"]),
        "volume": lambda r: r["volume"],
        "iv": lambda r: r["iv_pct"],
        "theta": lambda r: abs(float(r["theta"] or 0.0)),
        "ltp": lambda r: r["ltp"],
    }
    results.sort(key=sort_key_map.get(sort_by, sort_key_map["oi"]), reverse=True)
    return {
        "status": "ok",
        "count": len(results),
        "rows": results[: max(1, min(200, int(limit)))],
    }


def get_technical_signals_payload(timeframe: str = "1h") -> dict:
    """Compute live v2 technical signals (EMA 9/21/50, RSI14, Supertrend, Candles, Regime) for all 12 symbols."""
    from rl_prediction.options_aware.v2_paper_trader import (
        _extract_symbol_series_context,
        _slice_context_at_index,
    )

    tf = timeframe if timeframe in ("15m", "1h", "1d") else "1h"
    rows = []
    for sym in SUPPORTED_SYMBOLS:
        s_ctx = _extract_symbol_series_context(sym, timeframe=tf)
        if s_ctx is None:
            continue
        bar = _slice_context_at_index(s_ctx, len(s_ctx["timestamps"]) - 1)
        ind = bar["indicators"]
        score = 0
        score += 2 if ind["supertrend_dir"] > 0 else -2
        score += 1 if ind["ema9_dist_pct"] > 0 else -1
        score += 1 if ind["ema_trend_dist_pct"] > 0 else -1
        score += 1 if ind["ema_50_dist_pct"] > 0 else -1
        if ind["rsi_14"] >= 60:
            score += 1
        elif ind["rsi_14"] <= 40:
            score -= 1
        if ind["fut_buildup"] in ("Long Buildup", "Short Covering"):
            score += 1
        elif ind["fut_buildup"] in ("Short Buildup", "Long Unwinding"):
            score -= 1

        if score >= 4:
            summary = "Strong Bullish"
        elif score >= 2:
            summary = "Bullish"
        elif score <= -4:
            summary = "Strong Bearish"
        elif score <= -2:
            summary = "Bearish"
        else:
            summary = "Neutral / Choppy"

        rows.append(
            {
                "symbol": sym,
                "contract_symbol": bar["contract_symbol"],
                "candle_time_ist": bar["candle_time"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                "close": round(bar["reference_price"], 2),
                "live_price": round(bar["live_price"], 2),
                "regime": bar["detected_regime"],
                "signal_summary": summary,
                "score": score,
                "rsi_14": ind["rsi_14"],
                "supertrend": ind["supertrend"],
                "ema9_dist_pct": ind["ema9_dist_pct"],
                "ema_trend_dist_pct": ind["ema_trend_dist_pct"],
                "ema_50_dist_pct": ind["ema_50_dist_pct"],
                "atr_pct": ind["atr_pct"],
                "candle_pattern": ind["candle_pattern"],
                "fut_buildup": ind["fut_buildup"],
                "pcr_oi_percentile": ind["pcr_oi_percentile"],
            }
        )

    rows.sort(key=lambda r: (0 if r["symbol"] == "BANKNIFTY" else 1, -abs(r["score"])))
    return {
        "status": "ok",
        "timeframe": tf,
        "generated_at_ist": timezone.now().astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Official NSE Public Data: FII/DII Cash, Participant F&O OI & Stock Delivery %
# ---------------------------------------------------------------------------

_NSE_CACHE_LOCK = threading.Lock()
_NSE_CACHE: dict[str, tuple[float, dict]] = {}
_NSE_CACHE_TTL_SEC = 900.0  # 15 minutes
_NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _safe_float(val, default=0.0):
    try:
        s = str(val or "").replace(",", "").strip()
        if not s or s == "-":
            return default
        return float(s)
    except (TypeError, ValueError):
        return default


def _safe_int(val, default=0):
    return int(round(_safe_float(val, float(default))))


def get_nse_delivery_map(force_refresh: bool = False) -> dict:
    """Fetch official NSE full Bhavcopy Delivery % (DELIV_QTY, DELIV_PER) for our 11 banking stocks."""
    now_t = time.time()
    with _NSE_CACHE_LOCK:
        cached = _NSE_CACHE.get("delivery")
        if not force_refresh and cached and (now_t - cached[0]) <= _NSE_CACHE_TTL_SEC:
            return cached[1]

    today_ist = datetime.now(IST).date()
    target_syms = {s for s in SUPPORTED_SYMBOLS if s != "BANKNIFTY"}
    result = {"status": "unavailable", "trade_date": None, "by_symbol": {}}

    for back in range(0, 8):
        d = today_ist - timedelta(days=back)
        if d.weekday() >= 5:
            continue
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d.strftime('%d%m%Y')}.csv"
        try:
            resp = requests.get(url, headers=_NSE_HEADERS, timeout=8)
            if resp.status_code != 200 or "DELIV_PER" not in resp.text[:300]:
                continue
            reader = csv.DictReader(io.StringIO(resp.text))
            by_sym = {}
            for row in reader:
                clean = {str(k).strip(): str(v).strip() for k, v in row.items() if k is not None}
                sym = clean.get("SYMBOL", "").upper()
                series = clean.get("SERIES", "").upper()
                if sym in target_syms and series == "EQ":
                    by_sym[sym] = {
                        "symbol": sym,
                        "trade_date": clean.get("DATE1") or d.isoformat(),
                        "close": _safe_float(clean.get("CLOSE_PRICE")),
                        "traded_qty": _safe_int(clean.get("TTL_TRD_QNTY")),
                        "delivery_qty": _safe_int(clean.get("DELIV_QTY")),
                        "delivery_pct": round(_safe_float(clean.get("DELIV_PER")), 2),
                    }
            if by_sym:
                result = {
                    "status": "ok",
                    "trade_date": d.isoformat(),
                    "source": "NSE_BHAVDATA_FULL",
                    "by_symbol": by_sym,
                }
                break
        except Exception:
            continue

    with _NSE_CACHE_LOCK:
        _NSE_CACHE["delivery"] = (time.time(), result)
    return result


def get_nse_fii_dii_payload(force_refresh: bool = False) -> dict:
    """Fetch official NSE FII/DII Cash net activity + Participant-wise F&O Open Interest."""
    now_t = time.time()
    with _NSE_CACHE_LOCK:
        cached = _NSE_CACHE.get("fiidii")
        if not force_refresh and cached and (now_t - cached[0]) <= _NSE_CACHE_TTL_SEC:
            return cached[1]

    cash_rows = []
    cash_status = "unavailable"
    try:
        r = requests.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=_NSE_HEADERS, timeout=8)
        if r.status_code == 200:
            raw = r.json()
            if isinstance(raw, list):
                for item in raw:
                    cash_rows.append(
                        {
                            "category": str(item.get("category") or "").strip(),
                            "date": str(item.get("date") or "").strip(),
                            "buy_value": round(_safe_float(item.get("buyValue")), 2),
                            "sell_value": round(_safe_float(item.get("sellValue")), 2),
                            "net_value": round(_safe_float(item.get("netValue")), 2),
                        }
                    )
                if cash_rows:
                    cash_status = "ok"
    except Exception:
        pass

    participant_rows = []
    participant_date = None
    participant_status = "unavailable"
    today_ist = datetime.now(IST).date()
    for back in range(0, 8):
        d = today_ist - timedelta(days=back)
        if d.weekday() >= 5:
            continue
        url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d.strftime('%d%m%Y')}.csv"
        try:
            r2 = requests.get(url, headers=_NSE_HEADERS, timeout=8)
            if r2.status_code != 200 or "Client Type" not in r2.text[:400]:
                continue
            lines = [ln for ln in r2.text.splitlines() if ln.strip()]
            # First line is title banner; second line is CSV header
            hdr_idx = next((i for i, ln in enumerate(lines) if "Client Type" in ln), None)
            if hdr_idx is None:
                continue
            reader = csv.DictReader(io.StringIO("\n".join(lines[hdr_idx:])))
            for row in reader:
                clean = {str(k).strip(): str(v).strip() for k, v in row.items() if k is not None}
                ctype = clean.get("Client Type", "")
                if not ctype or ctype.upper() == "TOTAL":
                    continue
                fut_idx_l = _safe_int(clean.get("Future Index Long"))
                fut_idx_s = _safe_int(clean.get("Future Index Short"))
                fut_stk_l = _safe_int(clean.get("Future Stock Long"))
                fut_stk_s = _safe_int(clean.get("Future Stock Short"))
                opt_idx_ce_l = _safe_int(clean.get("Option Index Call Long"))
                opt_idx_ce_s = _safe_int(clean.get("Option Index Call Short"))
                opt_idx_pe_l = _safe_int(clean.get("Option Index Put Long"))
                opt_idx_pe_s = _safe_int(clean.get("Option Index Put Short"))
                participant_rows.append(
                    {
                        "client_type": ctype,
                        "fut_index_long": fut_idx_l,
                        "fut_index_short": fut_idx_s,
                        "fut_index_net": fut_idx_l - fut_idx_s,
                        "fut_stock_long": fut_stk_l,
                        "fut_stock_short": fut_stk_s,
                        "fut_stock_net": fut_stk_l - fut_stk_s,
                        "opt_index_call_net": opt_idx_ce_l - opt_idx_ce_s,
                        "opt_index_put_net": opt_idx_pe_l - opt_idx_pe_s,
                        "total_long": _safe_int(clean.get("Total Long Contracts")),
                        "total_short": _safe_int(clean.get("Total Short Contracts")),
                    }
                )
            if participant_rows:
                participant_date = d.isoformat()
                participant_status = "ok"
                break
        except Exception:
            continue

    delivery_data = get_nse_delivery_map(force_refresh=force_refresh)
    payload = {
        "status": "ok" if (cash_status == "ok" or participant_status == "ok") else "unavailable",
        "fetched_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "cash_status": cash_status,
        "cash": cash_rows,
        "participant_status": participant_status,
        "participant_date": participant_date,
        "participants": participant_rows,
        "delivery_date": delivery_data.get("trade_date"),
        "delivery": sorted((delivery_data.get("by_symbol") or {}).values(), key=lambda x: -x["delivery_pct"]),
    }
    with _NSE_CACHE_LOCK:
        _NSE_CACHE["fiidii"] = (time.time(), payload)
    return payload
