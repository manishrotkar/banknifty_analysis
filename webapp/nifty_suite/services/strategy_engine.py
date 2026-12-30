"""NIFTY 50 Phase 2 Strategy Builder, Payoff, OI/IV Analytics & Paper Portfolio Engine.

100% isolated inside `DATABASES['nifty']`.
STRICTLY PAPER TRADING & ANALYSIS ONLY — ZERO LIVE BROKER ORDERS!
"""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from django.db.models import Max
from zoneinfo import ZoneInfo

from nifty_suite.models import (
    NiftyCandle1m,
    NiftyInstrument,
    NiftyOptionChainSummary,
    NiftyOptionSnapshot,
    NiftyPaperPosition,
)
from nifty_suite.services.collector import RISK_FREE_RATE, _bs_price, solve_iv_and_greeks
from nifty_suite.services.indicators import classify_vix_regime

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_NIFTY_LOT_SIZE = 65


def _get_lot_size() -> int:
    fut = (
        NiftyInstrument.objects.using("nifty")
        .filter(role=NiftyInstrument.ROLE_FUT_CURRENT, is_active=True)
        .first()
    )
    return int(fut.lot_size) if (fut and fut.lot_size) else DEFAULT_NIFTY_LOT_SIZE


def get_strategy_analytics(req_expiry: str = "") -> dict[str, Any]:
    """Return live NIFTY chain, OI walls, IV skew, straddle/strangle & wizard presets."""
    latest_cap = (
        NiftyOptionChainSummary.objects.using("nifty")
        .aggregate(mx=Max("captured_at"))
        .get("mx")
    )
    if not latest_cap:
        return {"status": "ok", "available": False, "expiries": []}

    summaries = list(
        NiftyOptionChainSummary.objects.using("nifty")
        .filter(captured_at=latest_cap)
        .order_by("expiry_date")
    )
    selected = summaries[0]
    if req_expiry:
        for s in summaries:
            if str(s.expiry_date) == req_expiry:
                selected = s
                break

    snaps = list(
        NiftyOptionSnapshot.objects.using("nifty")
        .filter(captured_at=latest_cap, expiry_date=selected.expiry_date)
        .order_by("strike_price", "option_type")
    )

    spot = float(selected.spot_price)
    vix = float(selected.india_vix) if selected.india_vix is not None else None
    atm = float(selected.atm_strike) if selected.atm_strike is not None else round(spot / 50.0) * 50.0
    lot_size = _get_lot_size()

    by_strike: dict[float, dict[str, Any]] = {}
    for sn in snaps:
        k = float(sn.strike_price)
        row = by_strike.setdefault(k, {"strike": k, "ce": None, "pe": None})
        row[sn.option_type.lower()] = {
            "symbol": sn.fyers_symbol,
            "ltp": float(sn.ltp),
            "oi": sn.oi,
            "oi_change": sn.oi_change,
            "volume": sn.volume,
            "iv": float(sn.iv) if sn.iv is not None else None,
            "delta": float(sn.delta) if sn.delta is not None else None,
            "gamma": float(sn.gamma) if sn.gamma is not None else None,
            "theta": float(sn.theta) if sn.theta is not None else None,
            "vega": float(sn.vega) if sn.vega is not None else None,
        }

    strikes_sorted = sorted(by_strike.keys())
    # Focus charts on +-12 strikes around ATM
    atm_idx = min(range(len(strikes_sorted)), key=lambda i: abs(strikes_sorted[i] - atm)) if strikes_sorted else 0
    lo_i = max(0, atm_idx - 10)
    hi_i = min(len(strikes_sorted), atm_idx + 11)
    window_strikes = strikes_sorted[lo_i:hi_i]

    oi_chart = []
    iv_skew = []
    for k in window_strikes:
        ce = by_strike[k]["ce"] or {}
        pe = by_strike[k]["pe"] or {}
        oi_chart.append(
            {
                "strike": k,
                "ce_oi": ce.get("oi", 0),
                "pe_oi": pe.get("oi", 0),
                "ce_oich": ce.get("oi_change", 0),
                "pe_oich": pe.get("oi_change", 0),
            }
        )
        iv_skew.append(
            {
                "strike": k,
                "ce_iv": ce.get("iv"),
                "pe_iv": pe.get("iv"),
            }
        )

    # Historical straddle / PCR evolution for this expiry across captures
    hist_sums = list(
        NiftyOptionChainSummary.objects.using("nifty")
        .filter(expiry_date=selected.expiry_date)
        .order_by("-captured_at")[:60]
    )
    hist_sums.reverse()
    straddle_history = [
        {
            "time_ist": h.captured_at.astimezone(IST).strftime("%m-%d %H:%M"),
            "straddle": float(h.atm_straddle_price or 0),
            "pcr_oi": float(h.pcr_oi or 0),
            "atm_iv": float(h.avg_atm_iv or 0),
            "vix": float(h.india_vix or 0),
            "spot": float(h.spot_price),
        }
        for h in hist_sums
    ]

    # Build Strategy Wizard presets directly from LIVE strikes
    def _leg(strike: float, opt_type: str, side: str, lots: int = 1) -> dict[str, Any] | None:
        nearest = min(strikes_sorted, key=lambda x: abs(x - strike)) if strikes_sorted else strike
        data = by_strike.get(nearest, {}).get(opt_type.lower())
        if not data:
            return None
        return {
            "strike": nearest,
            "option_type": opt_type,
            "side": side,
            "lots": lots,
            "premium": data["ltp"],
            "iv": data["iv"] or (vix or 13.5),
            "symbol": data["symbol"],
            "expiry_date": str(selected.expiry_date),
        }

    presets = []
    preset_specs = [
        ("Long ATM Call (Bullish)", "Directional", [_leg(atm, "CE", "BUY")]),
        ("Long ATM Put (Bearish)", "Directional", [_leg(atm, "PE", "BUY")]),
        ("Bull Call Spread (+100)", "Defined Risk", [_leg(atm, "CE", "BUY"), _leg(atm + 100, "CE", "SELL")]),
        ("Bear Put Spread (-100)", "Defined Risk", [_leg(atm, "PE", "BUY"), _leg(atm - 100, "PE", "SELL")]),
        ("Short ATM Straddle", "Neutral / Decay", [_leg(atm, "CE", "SELL"), _leg(atm, "PE", "SELL")]),
        ("Short Strangle (±200)", "Neutral / Decay", [_leg(atm + 200, "CE", "SELL"), _leg(atm - 200, "PE", "SELL")]),
        (
            "Iron Condor (±150 / ±300)",
            "Hedged Income",
            [
                _leg(atm + 150, "CE", "SELL"),
                _leg(atm + 300, "CE", "BUY"),
                _leg(atm - 150, "PE", "SELL"),
                _leg(atm - 300, "PE", "BUY"),
            ],
        ),
        (
            "Iron Fly (ATM / ±200)",
            "Hedged Income",
            [
                _leg(atm, "CE", "SELL"),
                _leg(atm, "PE", "SELL"),
                _leg(atm + 200, "CE", "BUY"),
                _leg(atm - 200, "PE", "BUY"),
            ],
        ),
    ]
    for name, tag, legs in preset_specs:
        clean_legs = [lg for lg in legs if lg is not None]
        if clean_legs:
            presets.append({"name": name, "tag": tag, "legs": clean_legs})

    # Chain rows for builder dropdowns
    chain_rows = [by_strike[k] for k in window_strikes]

    return {
        "status": "ok",
        "available": True,
        "lot_size": lot_size,
        "captured_at_ist": selected.captured_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
        "selected_expiry": str(selected.expiry_date),
        "expiry_type": selected.expiry_type,
        "expiries": [
            {"expiry_date": str(s.expiry_date), "expiry_type": s.expiry_type}
            for s in summaries
        ],
        "summary": {
            "spot": spot,
            "futures": float(selected.futures_price) if selected.futures_price else None,
            "india_vix": vix,
            "vix_regime": classify_vix_regime(vix),
            "atm_strike": atm,
            "atm_straddle": float(selected.atm_straddle_price or 0),
            "pcr_oi": float(selected.pcr_oi) if selected.pcr_oi else None,
            "max_pain": float(selected.max_pain_strike) if selected.max_pain_strike else None,
            "ce_wall": float(selected.ce_max_oi_strike) if selected.ce_max_oi_strike else None,
            "pe_wall": float(selected.pe_max_oi_strike) if selected.pe_max_oi_strike else None,
            "avg_atm_iv": float(selected.avg_atm_iv) if selected.avg_atm_iv else None,
        },
        "oi_chart": oi_chart,
        "iv_skew": iv_skew,
        "straddle_history": straddle_history,
        "presets": presets,
        "chain_rows": chain_rows,
    }


def compute_payoff_analysis(
    legs: list[dict[str, Any]],
    spot: float,
    expiry_date_str: str,
    lot_size: int = DEFAULT_NIFTY_LOT_SIZE,
    iv_shift_pct: float = 0.0,
) -> dict[str, Any]:
    """Compute exact Expiry & T+0 Black-Scholes Payoff curves, Breakevens, Max P/L & Net Greeks."""
    if not legs or spot <= 0:
        return {"status": "error", "message": "Add at least one option leg."}

    now_ist = datetime.now(IST)
    try:
        exp_date = datetime.strptime(expiry_date_str, "%Y-%m-%d").date()
    except Exception:
        exp_date = now_ist.date()

    exp_dt = datetime(exp_date.year, exp_date.month, exp_date.day, 15, 30, tzinfo=IST)
    T_now = max(600.0, (exp_dt - now_ist).total_seconds()) / (365.0 * 86400.0)

    lo = max(1000.0, round((spot * 0.93) / 50.0) * 50.0)
    hi = round((spot * 1.07) / 50.0) * 50.0
    steps = 81
    step_sz = (hi - lo) / (steps - 1)
    prices = [round(lo + i * step_sz, 1) for i in range(steps)]

    expiry_pnls: list[float] = []
    t0_pnls: list[float] = []

    net_premium = 0.0
    net_delta = net_gamma = net_theta = net_vega = 0.0

    for lg in legs:
        side_mult = 1.0 if str(lg.get("side", "BUY")).upper() == "BUY" else -1.0
        qty = max(1, int(lg.get("lots", 1))) * int(lot_size)
        prem = float(lg.get("premium", 0))
        strike = float(lg.get("strike", spot))
        otype = str(lg.get("option_type", "CE")).upper()
        # Cash flow: BUY is debit (-), SELL is credit (+)
        net_premium += (-side_mult) * prem * qty

        g = solve_iv_and_greeks(spot, strike, exp_date, max(0.05, prem), otype, now_ist)
        net_delta += side_mult * (g["delta"] or 0.0) * qty
        net_gamma += side_mult * (g["gamma"] or 0.0) * qty
        net_theta += side_mult * (g["theta"] or 0.0) * qty
        net_vega += side_mult * (g["vega"] or 0.0) * qty

    for s_px in prices:
        exp_pnl = 0.0
        t0_pnl = 0.0
        for lg in legs:
            side_mult = 1.0 if str(lg.get("side", "BUY")).upper() == "BUY" else -1.0
            qty = max(1, int(lg.get("lots", 1))) * int(lot_size)
            prem = float(lg.get("premium", 0))
            strike = float(lg.get("strike", spot))
            otype = str(lg.get("option_type", "CE")).upper()
            iv_pct = max(2.0, float(lg.get("iv") or 13.5) + float(iv_shift_pct))

            intrinsic = max(0.0, s_px - strike) if otype == "CE" else max(0.0, strike - s_px)
            exp_pnl += side_mult * (intrinsic - prem) * qty

            theo = _bs_price(s_px, strike, T_now, RISK_FREE_RATE, iv_pct / 100.0, otype)
            t0_pnl += side_mult * (theo - prem) * qty

        expiry_pnls.append(round(exp_pnl, 2))
        t0_pnls.append(round(t0_pnl, 2))

    # Breakevens (linear interpolation where expiry payoff crosses zero)
    breakevens: list[float] = []
    for i in range(1, len(prices)):
        y0, y1 = expiry_pnls[i - 1], expiry_pnls[i]
        if (y0 <= 0 < y1) or (y0 >= 0 > y1):
            frac = abs(y0) / max(1e-9, abs(y1 - y0))
            breakevens.append(round(prices[i - 1] + frac * (prices[i] - prices[i - 1]), 1))

    # Check unlimited profit / loss at tails
    max_profit = max(expiry_pnls)
    max_loss = min(expiry_pnls)
    slope_right = expiry_pnls[-1] - expiry_pnls[-2]
    slope_left = expiry_pnls[0] - expiry_pnls[1]
    unlimited_profit = slope_right > 1.0 or slope_left > 1.0
    unlimited_loss = slope_right < -1.0 or slope_left < -1.0

    # Approximate Probability of Profit (log-normal distribution using average IV)
    avg_iv = sum(float(lg.get("iv") or 13.5) for lg in legs) / len(legs)
    sigma_t = max(0.005, (avg_iv / 100.0) * math.sqrt(T_now))
    profitable_weight = 0.0
    total_weight = 0.0
    for s_px, pnl in zip(prices, expiry_pnls):
        z = (math.log(s_px / spot)) / sigma_t
        w = math.exp(-0.5 * z * z)
        total_weight += w
        if pnl > 0:
            profitable_weight += w
    pop_pct = round(100.0 * profitable_weight / max(1e-9, total_weight), 1)

    return {
        "status": "ok",
        "spot": round(spot, 2),
        "lot_size": lot_size,
        "net_premium": round(net_premium, 2),
        "max_profit": "Unlimited" if unlimited_profit else round(max_profit, 2),
        "max_loss": "Unlimited" if unlimited_loss else round(max_loss, 2),
        "breakevens": breakevens,
        "pop_pct": pop_pct,
        "greeks": {
            "delta": round(net_delta, 2),
            "gamma": round(net_gamma, 4),
            "theta": round(net_theta, 2),
            "vega": round(net_vega, 2),
        },
        "curve": [
            {"price": p, "expiry_pnl": ep, "t0_pnl": tp}
            for p, ep, tp in zip(prices, expiry_pnls, t0_pnls)
        ],
    }


# ---------------------------------------------------------------------------
# Isolated NIFTY Paper Portfolio (Stored Strictly in `nifty_paper_position`)
# ---------------------------------------------------------------------------
def _live_ltp_lookup() -> dict[str, float]:
    """Build symbol -> latest LTP map from `nifty` DB (options + futures + spot)."""
    ltp_map: dict[str, float] = {}
    for inst in NiftyInstrument.objects.using("nifty").filter(is_active=True):
        last_c = (
            NiftyCandle1m.objects.using("nifty")
            .filter(instrument=inst)
            .order_by("-timestamp")
            .values_list("close", flat=True)
            .first()
        )
        if last_c is not None:
            ltp_map[inst.fyers_symbol] = float(last_c)

    latest_cap = (
        NiftyOptionChainSummary.objects.using("nifty")
        .aggregate(mx=Max("captured_at"))
        .get("mx")
    )
    if latest_cap:
        for sn in (
            NiftyOptionSnapshot.objects.using("nifty")
            .filter(captured_at=latest_cap)
            .values("fyers_symbol", "ltp")
        ):
            ltp_map[sn["fyers_symbol"]] = float(sn["ltp"])
    return ltp_map


def get_nifty_paper_portfolio() -> dict[str, Any]:
    ltp_map = _live_ltp_lookup()
    positions = list(NiftyPaperPosition.objects.using("nifty").all()[:200])

    open_rows = []
    closed_rows = []
    total_unrealized = 0.0
    total_realized = 0.0
    wins = 0
    closed_cnt = 0

    for p in positions:
        qty = p.lots * p.lot_size
        entry = float(p.entry_price)
        side_mult = 1.0 if p.side.upper() == "BUY" else -1.0
        cur_ltp = ltp_map.get(p.instrument_symbol, float(p.exit_price) if p.exit_price else entry)

        if p.status == "OPEN":
            mtm = round(side_mult * (cur_ltp - entry) * qty, 2)
            total_unrealized += mtm
            open_rows.append(
                {
                    "id": p.id,
                    "created_at_ist": p.created_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                    "strategy_name": p.strategy_name,
                    "symbol": p.instrument_symbol,
                    "side": p.side,
                    "lots": p.lots,
                    "lot_size": p.lot_size,
                    "qty": qty,
                    "entry_price": round(entry, 2),
                    "ltp": round(cur_ltp, 2),
                    "stop_loss": float(p.stop_loss) if p.stop_loss is not None else None,
                    "target_price": float(p.target_price) if p.target_price is not None else None,
                    "mtm_pnl": mtm,
                    "notes": p.notes,
                }
            )
        else:
            rpnl = float(p.realized_pnl)
            total_realized += rpnl
            closed_cnt += 1
            if rpnl > 0:
                wins += 1
            closed_rows.append(
                {
                    "id": p.id,
                    "created_at_ist": p.created_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                    "updated_at_ist": p.updated_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                    "strategy_name": p.strategy_name,
                    "symbol": p.instrument_symbol,
                    "side": p.side,
                    "lots": p.lots,
                    "lot_size": p.lot_size,
                    "qty": qty,
                    "entry_price": round(entry, 2),
                    "exit_price": round(float(p.exit_price or entry), 2),
                    "realized_pnl": round(rpnl, 2),
                    "notes": p.notes,
                }
            )

    return {
        "status": "ok",
        "paper_only": True,
        "lot_size": _get_lot_size(),
        "summary": {
            "open_count": len(open_rows),
            "closed_count": closed_cnt,
            "unrealized_pnl": round(total_unrealized, 2),
            "realized_pnl": round(total_realized, 2),
            "total_pnl": round(total_unrealized + total_realized, 2),
            "win_rate_pct": round(100.0 * wins / closed_cnt, 1) if closed_cnt else 0.0,
        },
        "open_positions": open_rows,
        "closed_positions": closed_rows,
    }


def open_nifty_paper_positions(payload: dict[str, Any]) -> dict[str, Any]:
    """Open 1 or more paper legs strictly in `nifty_paper_position` (NO live broker calls!)."""
    legs = payload.get("legs")
    strategy_name = str(payload.get("strategy_name") or "NIFTY Paper Strategy").strip()[:120]
    default_lot = _get_lot_size()

    if not legs:
        # Single-position payload
        legs = [payload]

    ltp_map = _live_ltp_lookup()
    created_ids = []
    for lg in legs:
        sym = str(lg.get("symbol") or lg.get("instrument_symbol") or "").strip()
        if not sym:
            continue
        side = str(lg.get("side") or "BUY").upper()
        if side not in ("BUY", "SELL"):
            side = "BUY"
        lots = max(1, int(lg.get("lots") or 1))
        lot_size = max(1, int(lg.get("lot_size") or default_lot))
        entry_px = lg.get("entry_price") or lg.get("premium") or ltp_map.get(sym)
        if entry_px is None or float(entry_px) <= 0:
            continue
        sl = lg.get("stop_loss")
        tgt = lg.get("target_price")
        pos = NiftyPaperPosition.objects.using("nifty").create(
            source="STRATEGY",
            strategy_name=strategy_name,
            instrument_symbol=sym,
            side=side,
            lots=lots,
            lot_size=lot_size,
            entry_price=Decimal(str(round(float(entry_px), 4))),
            stop_loss=Decimal(str(round(float(sl), 4))) if sl not in (None, "") else None,
            target_price=Decimal(str(round(float(tgt), 4))) if tgt not in (None, "") else None,
            status="OPEN",
            notes=str(lg.get("notes") or "")[:300],
        )
        created_ids.append(pos.id)

    if not created_ids:
        return {"status": "error", "message": "No valid paper legs provided."}
    return {"status": "ok", "created_ids": created_ids, "count": len(created_ids)}


def close_nifty_paper_position(position_id: int, exit_price: float | None = None) -> dict[str, Any]:
    pos = NiftyPaperPosition.objects.using("nifty").filter(id=position_id).first()
    if not pos:
        return {"status": "error", "message": f"Paper position #{position_id} not found."}
    if pos.status == "CLOSED":
        return {"status": "ok", "message": "Already closed."}

    ltp_map = _live_ltp_lookup()
    px = float(exit_price) if (exit_price is not None and float(exit_price) > 0) else ltp_map.get(pos.instrument_symbol, float(pos.entry_price))
    side_mult = 1.0 if pos.side.upper() == "BUY" else -1.0
    qty = pos.lots * pos.lot_size
    rpnl = round(side_mult * (px - float(pos.entry_price)) * qty, 2)

    pos.exit_price = Decimal(str(round(px, 4)))
    pos.realized_pnl = Decimal(str(rpnl))
    pos.status = "CLOSED"
    pos.save(using="nifty")
    return {"status": "ok", "id": pos.id, "exit_price": round(px, 2), "realized_pnl": rpnl}
