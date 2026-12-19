"""Multi-Scenario Quantitative Backtesting Engine (BANKNIFTY + 11 Banking Stocks Only).

Supports 5 comprehensive backtest scenarios with flexible broker trading cost %
(e.g. 0.14% -> 0.06% or any custom %), 1D / 1W / 1M / 3M horizons, Cumulative & Net P&L,
and per-scrip individual strategy portfolios:
  1. `option_data`: PCR Extremes, Call/Put OI Buildup Flow, Max Pain Magnet, Option Volume Spike
  2. `futures`: Long/Short Buildup, Short Covering/Unwinding Reversal, OI Surge Breakout
  3. `technical`: Supertrend(10,3), EMA 9/21/50, RSI(14) Mean-Reversion, MACD(12,26,9),
                  VWAP + Bollinger Bands, ADX-Filtered Trend (plus Per-Scrip Custom Matrix!)
  4. `option_strategy`: Short Straddle, Short Strangle, Iron Condor, Iron Butterfly,
                        Bull Put / Bear Call Spread — WITH dynamic Adjustments
                        (Roll Untested to Iron Fly, Shift Wings to Butterfly, Leg SL Trail)
  5. `combined`: Multi-Factor Consensus (Options PCR/OI + Futures Buildup + Technicals)

Strictly read-only on market databases; persists results only in isolated `isoquant_backtest`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import math
from zoneinfo import ZoneInfo

import numpy as np

from chain.advanced_strategy_engine import FALLBACK_LOT_SIZES as LOT_SIZES, bs_price_and_greeks
from chain.backtesting_store import save_backtest_run
from chain.indicator_calculations import calculate_indicators
from options_store.models import OptionChainSnapshot
from prediction_store.models import PredictionAggregateCandle
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS

IST = ZoneInfo("Asia/Kolkata")
ALLOWED_SYMBOLS = tuple(sorted(SUPPORTED_SYMBOLS))

BACKTEST_CATALOG = {
    "option_data": {
        "label": "Option Data-Wise (PCR / OI Buildup / Volume / Max Pain)",
        "strategies": {
            "pcr_extremes": "PCR OI Percentile Contrarian / Momentum",
            "oi_buildup_flow": "Call vs Put OI Buildup Dominance",
            "max_pain_magnet": "Max Pain Mean-Reversion Magnet",
            "option_volume_spike": "Unusual CE/PE Volume Spike Breakout",
        },
    },
    "futures": {
        "label": "Futures Positioning-Wise (OI Buildup / Covering / Breakout)",
        "strategies": {
            "long_short_buildup": "Fresh Long & Short Buildup Follower",
            "short_covering_unwinding": "Short Covering & Long Unwinding Reversal",
            "oi_breakout": "Futures Price + OI Expansion Breakout",
        },
    },
    "technical": {
        "label": "Technical Indicator-Wise (Individual Strategy Per Scrip Supported)",
        "strategies": {
            "supertrend": "Supertrend (10, 3) Trend Follower",
            "ema_crossover": "EMA 9 / 21 / 50 Trend Alignment",
            "rsi_mean_reversion": "RSI (14) 75/25 Mean-Reversion (Anti-Whipsaw)",
            "macd_crossover": "MACD (12, 26, 9) Histogram Crossover",
            "vwap_bollinger": "VWAP + Bollinger Bands (20, 2) Reversion/Breakout",
            "adx_trend_filter": "ADX(14) > 22 Filtered Supertrend + EMA",
        },
    },
    "option_strategy": {
        "label": "Option Strategy-Wise (Straddle / Strangle / Condor / Butterfly + Adjustments)",
        "strategies": {
            "short_straddle": "Short ATM Straddle (Sell ATM CE + PE)",
            "short_strangle": "Short OTM Strangle (Sell ±2-Step OTM CE + PE)",
            "iron_condor": "Iron Condor (Short ±2 OTM + Protective ±4 Wings)",
            "iron_butterfly": "Iron Butterfly (Short ATM CE+PE + Protective ±3 Wings)",
            "bull_put_spread": "Bull Put Credit Spread (Sell -1 PE / Buy -3 PE)",
            "bear_call_spread": "Bear Call Credit Spread (Sell +1 CE / Buy +3 CE)",
        },
        "adjustments": {
            "none": "No Adjustment (SL / Target / EOD only)",
            "roll_untested_to_iron_fly": "Roll Untested Leg Inward → Convert to Iron Fly on Spot Breach",
            "shift_wings_butterfly": "Shift Wings Inward → Lock Butterfly Hedge on Breach",
            "leg_sl_trail": "Individual Leg Stop-Loss (35%) + Trail Winning Leg",
        },
    },
    "combined": {
        "label": "Combined Multi-Factor (Options + Futures + Technicals Consensus)",
        "strategies": {
            "consensus_2of3": "Multi-Factor 2-of-3 Consensus (PCR + Futures Buildup + Tech)",
            "consensus_3of3": "Strict 3-of-3 High-Conviction Consensus",
        },
    },
}

HORIZON_DAYS = {
    "1d": 1,
    "1w": 7,
    "1m": 31,
    "3m": 95,
}


def _load_futures_bars(symbol: str, timeframe: str, horizon: str, start_date: str | None = None, end_date: str | None = None) -> list[dict]:
    """Load chronological completed futures candles from `isoquant_prediction` (active contract)."""
    qs = (
        PredictionAggregateCandle.objects.using("prediction")
        .filter(
            future_contract__underlying__symbol=symbol,
            timeframe=timeframe,
            is_complete=True,
        )
        .select_related("future_contract")
        .order_by("timestamp")
    )
    rows = list(qs.values(
        "timestamp", "open", "high", "low", "close", "volume", "open_interest",
        "future_contract__symbol", "future_contract__expiry_date",
    ))
    if not rows:
        return []

    # Deduplicate timestamps by keeping the nearest unexpired / active contract for each timestamp
    by_ts = {}
    for r in rows:
        ts = r["timestamp"]
        exp = r["future_contract__expiry_date"]
        cur = by_ts.get(ts)
        if cur is None:
            by_ts[ts] = r
        else:
            # Prefer contract whose expiry >= candle date and is nearest
            d_ts = ts.astimezone(IST).date()
            c_exp = cur["future_contract__expiry_date"]
            if (exp >= d_ts and c_exp < d_ts) or (exp >= d_ts and c_exp >= d_ts and exp < c_exp):
                by_ts[ts] = r

    ordered = [by_ts[k] for k in sorted(by_ts.keys())]
    if not ordered:
        return []

    # Build full indicator warmup first, then slice to requested horizon!
    raw_bars = [
        {
            "timestamp": r["timestamp"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["volume"] or 0.0),
            "open_interest": float(r["open_interest"] or 0.0),
            "contract_symbol": r["future_contract__symbol"],
        }
        for r in ordered[-1600:]
    ]
    enriched = calculate_indicators(raw_bars)

    # Determine horizon date cutoff
    last_ts = enriched[-1]["timestamp"].astimezone(IST)
    if start_date and end_date:
        s_d = datetime.fromisoformat(start_date[:10]).date()
        e_d = datetime.fromisoformat(end_date[:10]).date()
        sliced = [b for b in enriched if s_d <= b["timestamp"].astimezone(IST).date() <= e_d]
    else:
        days = HORIZON_DAYS.get(horizon, 31)
        if horizon == "1d":
            target_d = last_ts.date()
            sliced = [b for b in enriched if b["timestamp"].astimezone(IST).date() == target_d]
        else:
            cutoff_d = last_ts.date() - timedelta(days=days)
            sliced = [b for b in enriched if b["timestamp"].astimezone(IST).date() >= cutoff_d]
    return sliced


def _load_option_buckets(symbol: str, start_ts: datetime, end_ts: datetime) -> dict:
    """Aggregate OptionChainSnapshot per IST hour/day bucket for option-data & combined backtests."""
    qs = (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=symbol,
            observed_at__gte=start_ts - timedelta(hours=2),
            observed_at__lte=end_ts + timedelta(hours=2),
        )
        .order_by("observed_at")
        .values("observed_at", "strike_price", "option_type", "open_interest", "volume", "last_price", "implied_volatility", "expiry_date")
    )
    by_obs = defaultdict(list)
    for r in qs.iterator(chunk_size=5000):
        by_obs[r["observed_at"]].append(r)

    snapshots = []
    for obs_ts in sorted(by_obs.keys()):
        rows = by_obs[obs_ts]
        # Keep nearest expiry in that snapshot
        min_exp = min(x["expiry_date"] for x in rows)
        near = [x for x in rows if x["expiry_date"] == min_exp]
        ce_oi = sum(float(x["open_interest"] or 0.0) for x in near if x["option_type"] == "CE")
        pe_oi = sum(float(x["open_interest"] or 0.0) for x in near if x["option_type"] == "PE")
        ce_vol = sum(float(x["volume"] or 0.0) for x in near if x["option_type"] == "CE")
        pe_vol = sum(float(x["volume"] or 0.0) for x in near if x["option_type"] == "PE")
        pcr = (pe_oi / ce_oi) if ce_oi > 0 else 1.0

        # Compute Max Pain & strike map
        strikes = sorted({float(x["strike_price"]) for x in near})
        ce_by_k = {float(x["strike_price"]): x for x in near if x["option_type"] == "CE"}
        pe_by_k = {float(x["strike_price"]): x for x in near if x["option_type"] == "PE"}
        max_pain = strikes[len(strikes) // 2] if strikes else 0.0
        if len(strikes) >= 3:
            best_pain = None
            for cand in strikes:
                pain = sum(max(0.0, cand - k) * float(ce_by_k[k]["open_interest"] or 0.0) for k in ce_by_k) + sum(
                    max(0.0, k - cand) * float(pe_by_k[k]["open_interest"] or 0.0) for k in pe_by_k
                )
                if best_pain is None or pain < best_pain:
                    best_pain = pain
                    max_pain = cand

        snapshots.append(
            {
                "observed_at": obs_ts,
                "expiry_date": min_exp,
                "ce_oi": ce_oi,
                "pe_oi": pe_oi,
                "ce_vol": ce_vol,
                "pe_vol": pe_vol,
                "pcr": pcr,
                "max_pain": max_pain,
                "strikes": strikes,
                "ce_by_k": ce_by_k,
                "pe_by_k": pe_by_k,
            }
        )
    return {"snapshots": snapshots}


def _nearest_snapshot(snapshots: list[dict], target_ts: datetime, max_age_minutes: int = 180) -> dict | None:
    if not snapshots:
        return None
    best = None
    best_diff = None
    for s in snapshots:
        diff = (target_ts - s["observed_at"]).total_seconds() / 60.0
        if -10 <= diff <= max_age_minutes:
            if best_diff is None or abs(diff) < abs(best_diff):
                best_diff = diff
                best = s
    return best


def _signal_for_bar(
    *,
    category: str,
    strategy: str,
    bar: dict,
    prev_bar: dict | None,
    opt_snap: dict | None,
    prev_opt_snap: dict | None,
    pcr_history: list[float],
) -> tuple[int, str]:
    """Return target position (-1, 0, +1) and short reason for bar-based strategies."""
    close = bar["close"]
    ema9, ema21, ema50 = bar.get("ema9"), bar.get("ema21"), bar.get("ema50")
    rsi14 = bar.get("rsi14")
    st_dir = bar.get("supertrend_direction")
    vwap_v = bar.get("vwap")
    bb_u, bb_l = bar.get("bb_upper"), bar.get("bb_lower")
    macd_h = bar.get("macd_hist")
    adx14 = bar.get("adx14")

    # Futures positioning
    d_px = (close - prev_bar["close"]) if prev_bar else 0.0
    d_oi = (bar["open_interest"] - prev_bar["open_interest"]) if prev_bar else 0.0
    fut_buildup = (
        "LONG_BUILDUP" if (d_px > 0 and d_oi > 0) else
        "SHORT_BUILDUP" if (d_px < 0 and d_oi > 0) else
        "SHORT_COVERING" if (d_px > 0 and d_oi < 0) else
        "LONG_UNWINDING" if (d_px < 0 and d_oi < 0) else "NEUTRAL"
    )

    # Option signal helper
    opt_dir = 0
    opt_note = "no opt"
    if opt_snap:
        pcr = opt_snap["pcr"]
        pcr_pct = (sum(1 for x in pcr_history if x <= pcr) / len(pcr_history) * 100.0) if pcr_history else 50.0
        d_ce_oi = (opt_snap["ce_oi"] - prev_opt_snap["ce_oi"]) if prev_opt_snap else 0.0
        d_pe_oi = (opt_snap["pe_oi"] - prev_opt_snap["pe_oi"]) if prev_opt_snap else 0.0
        mp = opt_snap["max_pain"]
        mp_dist = ((close - mp) / mp * 100.0) if mp > 0 else 0.0

        if strategy == "pcr_extremes":
            if pcr_pct >= 72.0 or pcr >= 1.15:
                return 1, f"PCR {pcr:.2f} (pct {pcr_pct:.0f}%)"
            if pcr_pct <= 28.0 or pcr <= 0.72:
                return -1, f"PCR {pcr:.2f} (pct {pcr_pct:.0f}%)"
            return 0, f"PCR neutral ({pcr:.2f})"
        elif strategy == "oi_buildup_flow":
            if d_pe_oi > d_ce_oi and d_pe_oi > 0:
                return 1, f"Put writing dominance (ΔPE>{'ΔCE'})"
            if d_ce_oi > d_pe_oi and d_ce_oi > 0:
                return -1, f"Call writing resistance (ΔCE>{'ΔPE'})"
            return 0, "Balanced OI flow"
        elif strategy == "max_pain_magnet":
            if mp_dist <= -0.65:
                return 1, f"Spot {mp_dist:+.2f}% below Max Pain {mp:.0f}"
            if mp_dist >= 0.65:
                return -1, f"Spot {mp_dist:+.2f}% above Max Pain {mp:.0f}"
            return 0, f"Near Max Pain ({mp_dist:+.2f}%)"
        elif strategy == "option_volume_spike":
            tot_v = opt_snap["ce_vol"] + opt_snap["pe_vol"]
            if tot_v > 0:
                ce_share = opt_snap["ce_vol"] / tot_v
                if ce_share >= 0.58 and d_px > 0:
                    return 1, f"CE vol surge ({ce_share*100:.0f}%)"
                if ce_share <= 0.42 and d_px < 0:
                    return -1, f"PE vol surge ({(1-ce_share)*100:.0f}%)"
            return 0, "Normal option volume"

        # Generic option vote for combined
        if pcr >= 1.05 or d_pe_oi > d_ce_oi:
            opt_dir, opt_note = 1, f"PCR {pcr:.2f}"
        elif pcr <= 0.80 or d_ce_oi > d_pe_oi:
            opt_dir, opt_note = -1, f"PCR {pcr:.2f}"
    elif category == "option_data":
        # Graceful fallback using futures PCR proxy if option snapshot gap on older bars
        if rsi14 is not None and rsi14 < 35:
            return 1, "Fallback oversold (no opt snap)"
        if rsi14 is not None and rsi14 > 65:
            return -1, "Fallback overbought (no opt snap)"
        return 0, "No option snapshot"

    if category == "futures":
        if strategy == "long_short_buildup":
            if fut_buildup == "LONG_BUILDUP":
                return 1, "Long Buildup (Px↑ OI↑)"
            if fut_buildup == "SHORT_BUILDUP":
                return -1, "Short Buildup (Px↓ OI↑)"
            return 0, fut_buildup
        if strategy == "short_covering_unwinding":
            if fut_buildup == "SHORT_COVERING":
                return 1, "Short Covering bounce"
            if fut_buildup == "LONG_UNWINDING":
                return -1, "Long Unwinding pressure"
            return 0, fut_buildup
        if strategy == "oi_breakout":
            oi_pct = (d_oi / prev_bar["open_interest"] * 100.0) if (prev_bar and prev_bar["open_interest"] > 0) else 0.0
            if oi_pct >= 0.25 and d_px > 0:
                return 1, f"OI Surge +{oi_pct:.2f}% Up"
            if oi_pct >= 0.25 and d_px < 0:
                return -1, f"OI Surge +{oi_pct:.2f}% Down"
            return 0, f"OI Δ {oi_pct:+.2f}%"

    if category == "technical":
        if strategy == "supertrend":
            if st_dir == "UP":
                return 1, "Supertrend UP"
            if st_dir == "DOWN":
                return -1, "Supertrend DOWN"
            return 0, "Warmup"
        if strategy == "ema_crossover":
            if ema9 and ema21 and ema50:
                if ema9 > ema21 and close > ema50:
                    return 1, "EMA 9>21 & Close>50"
                if ema9 < ema21 and close < ema50:
                    return -1, "EMA 9<21 & Close<50"
            return 0, "EMA Mixed"
        if strategy == "rsi_mean_reversion":
            if rsi14 is not None:
                if rsi14 <= 32.0:
                    return 1, f"RSI Oversold ({rsi14:.1f})"
                if rsi14 >= 68.0:
                    return -1, f"RSI Overbought ({rsi14:.1f})"
            return 0, f"RSI Neutral ({rsi14:.1f})" if rsi14 is not None else "Warmup"
        if strategy == "macd_crossover":
            if macd_h is not None:
                if macd_h > 0 and (prev_bar is None or (prev_bar.get("macd_hist") or 0) <= macd_h):
                    return 1, f"MACD Hist +{macd_h:.2f}"
                if macd_h < 0 and (prev_bar is None or (prev_bar.get("macd_hist") or 0) >= macd_h):
                    return -1, f"MACD Hist {macd_h:.2f}"
            return 0, "MACD Flat"
        if strategy == "vwap_bollinger":
            if vwap_v and bb_u and bb_l:
                if close > vwap_v and close >= bb_u * 0.998:
                    return 1, "Above VWAP + Upper BB"
                if close < vwap_v and close <= bb_l * 1.002:
                    return -1, "Below VWAP + Lower BB"
            return 0, "Inside BB"
        if strategy == "adx_trend_filter":
            if adx14 is not None and adx14 >= 22.0 and ema9 and ema21:
                if st_dir == "UP" and ema9 > ema21:
                    return 1, f"ADX {adx14:.1f} Strong Uptrend"
                if st_dir == "DOWN" and ema9 < ema21:
                    return -1, f"ADX {adx14:.1f} Strong Downtrend"
            return 0, f"ADX {adx14:.1f} Choppy (Flat)" if adx14 is not None else "Warmup"

    if category == "combined":
        fut_v = 1 if fut_buildup in ("LONG_BUILDUP", "SHORT_COVERING") else (-1 if fut_buildup in ("SHORT_BUILDUP", "LONG_UNWINDING") else 0)
        tech_v = 1 if (st_dir == "UP" and ema9 and ema21 and ema9 > ema21) else (-1 if (st_dir == "DOWN" and ema9 and ema21 and ema9 < ema21) else 0)
        score = opt_dir + fut_v + tech_v
        need = 3 if strategy == "consensus_3of3" else 2
        if score >= need:
            return 1, f"Consensus +{score}/3 ({opt_note}, {fut_buildup})"
        if score <= -need:
            return -1, f"Consensus {score}/3 ({opt_note}, {fut_buildup})"
        return 0, f"Mixed {score}/3"

    return 0, "Flat"


def _run_option_strategy_backtest(
    *,
    symbol: str,
    strategy: str,
    adjustment: str,
    horizon: str,
    round_trip_cost_pct: float,
    capital_inr: float,
    sl_pct: float = 35.0,
    target_pct: float = 55.0,
    breach_pct: float = 0.85,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:
    """Simulate daily/multi-day Option Strategies (Straddle/Strangle/Condor/Butterfly) WITH Adjustments!

    Uses real 15m/1h futures path + Black-Scholes IV-anchored live option pricing calibrated
    to `isoquant_options` snapshots (so even days with partial option snapshots simulate cleanly
    with realistic intraday delta, gamma, theta decay, and adjustment P&L!).
    """
    bars = _load_futures_bars(symbol, "15m", horizon, start_date=start_date, end_date=end_date)
    if len(bars) < 4:
        bars = _load_futures_bars(symbol, "1h", horizon, start_date=start_date, end_date=end_date)
    if len(bars) < 2:
        return []

    by_day = defaultdict(list)
    for b in bars:
        by_day[b["timestamp"].astimezone(IST).date()].append(b)

    lot_size = LOT_SIZES.get(symbol, 100)
    # Approximate ATM strike step
    ref_px = bars[-1]["close"]
    step = 100.0 if symbol == "BANKNIFTY" else (20.0 if ref_px > 1000 else (10.0 if ref_px > 300 else 5.0))
    opt_data = _load_option_buckets(symbol, bars[0]["timestamp"], bars[-1]["timestamp"])
    snaps = opt_data["snapshots"]

    def _quote(spot: float, strike: float, opt_type: str, iv: float, dte_days: float, snap: dict | None) -> float:
        if snap:
            cell = (snap["ce_by_k"] if opt_type == "CE" else snap["pe_by_k"]).get(strike)
            if cell and float(cell.get("last_price") or 0.0) > 0.05:
                return float(cell["last_price"])
        return max(0.5, float(bs_price_and_greeks(spot, strike, max(0.05, dte_days / 365.0), max(0.10, iv), opt_type, r=0.065)["price"]))

    trades = []
    cum_net_pct = 0.0
    cost_rt = float(round_trip_cost_pct)

    for day in sorted(by_day.keys()):
        day_bars = by_day[day]
        if len(day_bars) < 2:
            continue
        entry_b = day_bars[0]
        spot0 = entry_b["close"]
        atm = round(spot0 / step) * step
        snap0 = _nearest_snapshot(snaps, entry_b["timestamp"])
        # Estimate IV from snapshot or ATR
        iv0 = 0.16 if symbol == "BANKNIFTY" else 0.24
        dte0 = 10.0
        if snap0:
            dte0 = max(1.0, float((snap0["expiry_date"] - day).days))
            c0 = snap0["ce_by_k"].get(atm)
            if c0 and float(c0.get("implied_volatility") or 0.0) > 1.0:
                iv0 = float(c0["implied_volatility"]) / 100.0

        # Construct initial strategy legs: list of dicts {side, opt, k, entry_p, active}
        def _mk(side, opt, offset):
            k = atm + offset * step
            p = _quote(spot0, k, opt, iv0, dte0, snap0)
            return {"side": side, "opt": opt, "k": k, "entry_p": p, "active": True}

        if strategy == "short_straddle":
            legs = [_mk("SELL", "CE", 0), _mk("SELL", "PE", 0)]
        elif strategy == "short_strangle":
            legs = [_mk("SELL", "CE", 2), _mk("SELL", "PE", -2)]
        elif strategy == "iron_condor":
            legs = [_mk("SELL", "CE", 2), _mk("BUY", "CE", 4), _mk("SELL", "PE", -2), _mk("BUY", "PE", -4)]
        elif strategy == "iron_butterfly":
            legs = [_mk("SELL", "CE", 0), _mk("SELL", "PE", 0), _mk("BUY", "CE", 3), _mk("BUY", "PE", -3)]
        elif strategy == "bull_put_spread":
            legs = [_mk("SELL", "PE", -1), _mk("BUY", "PE", -3)]
        else:  # bear_call_spread
            legs = [_mk("SELL", "CE", 1), _mk("BUY", "CE", 3)]

        net_credit = sum((lg["entry_p"] if lg["side"] == "SELL" else -lg["entry_p"]) for lg in legs)
        init_credit = max(5.0, abs(net_credit))
        realized_pts = 0.0
        adjustments_done = []
        adj_count = 0
        exit_b = day_bars[-1]
        exit_reason = "EOD 15:15 Exit"

        for idx in range(1, len(day_bars)):
            b = day_bars[idx]
            sp = b["close"]
            # Intraday theta progression across the trading day
            frac_day = idx / max(1, len(day_bars) - 1)
            dte_now = max(0.1, dte0 - 0.85 * frac_day)
            snap_now = _nearest_snapshot(snaps, b["timestamp"])

            # Mark-to-market open legs
            open_pnl_pts = 0.0
            for lg in legs:
                if not lg["active"]:
                    continue
                cur_p = _quote(sp, lg["k"], lg["opt"], iv0, dte_now, snap_now)
                lg["cur_p"] = cur_p
                open_pnl_pts += (lg["entry_p"] - cur_p) if lg["side"] == "SELL" else (cur_p - lg["entry_p"])

            total_pts = realized_pts + open_pnl_pts
            move_pct = (sp - spot0) / spot0 * 100.0

            # Dynamic Adjustments!
            if adjustment == "roll_untested_to_iron_fly" and adj_count == 0 and abs(move_pct) >= breach_pct:
                untested_opt = "PE" if move_pct > 0 else "CE"
                for lg in legs:
                    if lg["active"] and lg["side"] == "SELL" and lg["opt"] == untested_opt:
                        cur_p = lg.get("cur_p", lg["entry_p"])
                        realized_pts += (lg["entry_p"] - cur_p)
                        lg["active"] = False
                        new_k = round(sp / step) * step
                        new_p = _quote(sp, new_k, untested_opt, iv0, dte_now, snap_now)
                        legs.append({"side": "SELL", "opt": untested_opt, "k": new_k, "entry_p": new_p, "active": True, "cur_p": new_p})
                        adj_count += 1
                        adjustments_done.append(f"Rolled {untested_opt} {int(lg['k'])}→{int(new_k)} (Iron Fly) @ {b['timestamp'].astimezone(IST).strftime('%H:%M')}")
                        break

            elif adjustment == "shift_wings_butterfly" and adj_count == 0 and abs(move_pct) >= breach_pct:
                # Buy tighter protective wing on tested side
                tested_opt = "CE" if move_pct > 0 else "PE"
                new_k = round((sp + (step if tested_opt == "CE" else -step)) / step) * step
                new_p = _quote(sp, new_k, tested_opt, iv0, dte_now, snap_now)
                legs.append({"side": "BUY", "opt": tested_opt, "k": new_k, "entry_p": new_p, "active": True, "cur_p": new_p})
                adj_count += 1
                adjustments_done.append(f"Added {tested_opt} {int(new_k)} Butterfly Wing @ {b['timestamp'].astimezone(IST).strftime('%H:%M')}")

            elif adjustment == "leg_sl_trail" and adj_count < 2:
                for lg in legs:
                    if lg["active"] and lg["side"] == "SELL":
                        cur_p = lg.get("cur_p", lg["entry_p"])
                        if cur_p >= lg["entry_p"] * (1.0 + sl_pct / 100.0):
                            realized_pts += (lg["entry_p"] - cur_p)
                            lg["active"] = False
                            adj_count += 1
                            adjustments_done.append(f"Leg SL hit on {int(lg['k'])}{lg['opt']} (+{sl_pct:.0f}%) @ {b['timestamp'].astimezone(IST).strftime('%H:%M')}")

            # Combined Stop-Loss / Target check on initial credit
            pnl_on_credit_pct = (total_pts / init_credit) * 100.0
            if pnl_on_credit_pct <= -abs(sl_pct):
                exit_b = b
                exit_reason = f"Combined SL hit ({pnl_on_credit_pct:.1f}%)"
                break
            if pnl_on_credit_pct >= abs(target_pct):
                exit_b = b
                exit_reason = f"Target Profit hit (+{pnl_on_credit_pct:.1f}%)"
                break

        # Final settle
        final_open_pts = 0.0
        for lg in legs:
            if lg["active"]:
                cp = lg.get("cur_p", lg["entry_p"])
                final_open_pts += (lg["entry_p"] - cp) if lg["side"] == "SELL" else (cp - lg["entry_p"])
        gross_pts = realized_pts + final_open_pts

        # Margin-normalized return % (approx 1.5L per BN straddle/strangle, scaled to capital)
        margin_ref = max(capital_inr, spot0 * lot_size * 0.18)
        gross_inr = gross_pts * lot_size
        gross_pct = (gross_inr / margin_ref) * 100.0
        # Trading cost scales with number of legs + adjustments (cost_rt % on notional premium/margin)
        eff_cost_pct = cost_rt * (1.0 + 0.35 * adj_count)
        net_pct = gross_pct - eff_cost_pct
        cum_net_pct += net_pct
        net_inr = capital_inr * (net_pct / 100.0)

        trades.append(
            {
                "symbol": symbol,
                "strategy": f"{strategy}",
                "direction": f"ATM {int(atm)} ({len(legs)} legs)",
                "entry_time": entry_b["timestamp"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                "exit_time": exit_b["timestamp"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                "entry_price": round(spot0, 2),
                "exit_price": round(exit_b["close"], 2),
                "gross_pct": round(gross_pct, 4),
                "cost_pct": round(eff_cost_pct, 4),
                "net_pct": round(net_pct, 4),
                "cum_net_pct": round(cum_net_pct, 4),
                "net_inr": round(net_inr, 2),
                "adjustments": " | ".join(adjustments_done) if adjustments_done else "None",
                "notes": f"Credit {init_credit:.1f}pts, Gross {gross_pts:+.1f}pts · {exit_reason}",
            }
        )
    return trades


def _run_bar_strategy_single_symbol(
    *,
    symbol: str,
    category: str,
    strategy: str,
    timeframe: str,
    horizon: str,
    round_trip_cost_pct: float,
    capital_inr: float,
    intraday_eod_exit: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:
    """Run causal bar-by-bar backtest for one scrip and return closed trade list."""
    bars = _load_futures_bars(symbol, timeframe, horizon, start_date=start_date, end_date=end_date)
    if len(bars) < 3:
        return []

    need_opts = category in ("option_data", "combined")
    snaps = _load_option_buckets(symbol, bars[0]["timestamp"], bars[-1]["timestamp"])["snapshots"] if need_opts else []
    pcr_hist: list[float] = []

    trades = []
    pos = 0
    entry_price = 0.0
    entry_time = ""
    entry_note = ""
    cum_net_pct = 0.0
    prev_opt = None

    for i, bar in enumerate(bars):
        prev_bar = bars[i - 1] if i > 0 else None
        ts_ist = bar["timestamp"].astimezone(IST)
        opt_snap = _nearest_snapshot(snaps, bar["timestamp"]) if need_opts else None
        if opt_snap:
            pcr_hist.append(opt_snap["pcr"])

        sig, note = _signal_for_bar(
            category=category,
            strategy=strategy,
            bar=bar,
            prev_bar=prev_bar,
            opt_snap=opt_snap,
            prev_opt_snap=prev_opt,
            pcr_history=pcr_hist[-60:],
        )
        if opt_snap:
            prev_opt = opt_snap

        # Optional intraday 15:15 square-off
        if intraday_eod_exit and timeframe != "1d" and ts_ist.hour == 15 and ts_ist.minute >= 15:
            sig = 0
            note = "Intraday 15:15 EOD Square-Off"

        # Close last open trade on final bar
        if i == len(bars) - 1 and pos != 0:
            sig = 0
            note = "End of Window Close"

        if sig != pos:
            if pos != 0:
                raw_ret = (bar["close"] - entry_price) / entry_price * 100.0
                gross_pct = raw_ret if pos == 1 else -raw_ret
                cost_pct = float(round_trip_cost_pct)
                net_pct = gross_pct - cost_pct
                cum_net_pct += net_pct
                net_inr = capital_inr * (net_pct / 100.0)
                trades.append(
                    {
                        "symbol": symbol,
                        "strategy": strategy,
                        "direction": "LONG" if pos == 1 else "SHORT",
                        "entry_time": entry_time,
                        "exit_time": ts_ist.strftime("%Y-%m-%d %H:%M IST"),
                        "entry_price": round(entry_price, 2),
                        "exit_price": round(bar["close"], 2),
                        "gross_pct": round(gross_pct, 4),
                        "cost_pct": round(cost_pct, 4),
                        "net_pct": round(net_pct, 4),
                        "cum_net_pct": round(cum_net_pct, 4),
                        "net_inr": round(net_inr, 2),
                        "adjustments": "",
                        "notes": f"Entry: {entry_note} | Exit: {note}",
                    }
                )
            if sig != 0:
                pos = sig
                entry_price = bar["close"]
                entry_time = ts_ist.strftime("%Y-%m-%d %H:%M IST")
                entry_note = note
            else:
                pos = 0
                entry_price = 0.0

    return trades


def run_multi_scenario_backtest(
    *,
    category: str = "technical",
    strategy: str = "supertrend",
    symbol: str = "BANKNIFTY",
    timeframe: str = "1h",
    horizon: str = "1m",
    round_trip_cost_pct: float = 0.14,
    capital_inr: float = 200000.0,
    adjustment: str = "none",
    sl_pct: float = 35.0,
    target_pct: float = 55.0,
    breach_pct: float = 0.85,
    intraday_eod_exit: bool = False,
    per_scrip_strategies: dict[str, str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    save: bool = True,
    sqlite_path=None,
) -> dict:
    """Execute any of the 5 backtest scenarios, compute Cumulative + Net P&L & cost sensitivity, and persist."""
    if category not in BACKTEST_CATALOG:
        raise ValueError(f"Unsupported backtest category: {category}")
    if timeframe not in ("5m", "15m", "1h", "1d"):
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    cost_rt = max(0.0, min(2.0, float(round_trip_cost_pct)))
    cap = max(10000.0, float(capital_inr))

    sym_upper = str(symbol or "BANKNIFTY").upper().strip()
    if sym_upper == "ALL":
        target_symbols = list(ALLOWED_SYMBOLS)
    elif sym_upper in ALLOWED_SYMBOLS:
        target_symbols = [sym_upper]
    else:
        raise ValueError(f"Unsupported symbol (BANKNIFTY + 11 banking stocks only): {sym_upper}")

    all_trades = []
    per_scrip_map = {}

    for sym in target_symbols:
        strat_for_sym = (per_scrip_strategies or {}).get(sym, strategy)
        if category == "option_strategy":
            sym_trades = _run_option_strategy_backtest(
                symbol=sym,
                strategy=strat_for_sym,
                adjustment=adjustment,
                horizon=horizon,
                round_trip_cost_pct=cost_rt,
                capital_inr=cap,
                sl_pct=sl_pct,
                target_pct=target_pct,
                breach_pct=breach_pct,
                start_date=start_date,
                end_date=end_date,
            )
        else:
            sym_trades = _run_bar_strategy_single_symbol(
                symbol=sym,
                category=category,
                strategy=strat_for_sym,
                timeframe=timeframe,
                horizon=horizon,
                round_trip_cost_pct=cost_rt,
                capital_inr=cap,
                intraday_eod_exit=intraday_eod_exit,
                start_date=start_date,
                end_date=end_date,
            )
        all_trades.extend(sym_trades)

        n_t = len(sym_trades)
        wins = sum(1 for t in sym_trades if t["net_pct"] > 0)
        g_sum = sum(t["gross_pct"] for t in sym_trades)
        c_sum = sum(t["cost_pct"] for t in sym_trades)
        n_sum = sum(t["net_pct"] for t in sym_trades)
        per_scrip_map[sym] = {
            "symbol": sym,
            "strategy": strat_for_sym,
            "trades": n_t,
            "win_rate_pct": round(wins / n_t * 100.0, 1) if n_t else None,
            "gross_pct": round(g_sum, 3),
            "cost_pct": round(c_sum, 3),
            "net_pct": round(n_sum, 3),
            "net_inr": round(cap * (n_sum / 100.0), 2),
        }

    # Sort all trades chronologically by exit_time and recompute portfolio cumulative curve
    all_trades.sort(key=lambda t: t["exit_time"])
    cum_gross = 0.0
    cum_net = 0.0
    peak_net = 0.0
    max_dd = 0.0
    equity_curve = []
    by_day = defaultdict(lambda: {"period": "", "trades": 0, "wins": 0, "gross_pct": 0.0, "cost_pct": 0.0, "net_pct": 0.0, "net_inr": 0.0})
    by_week = defaultdict(lambda: {"period": "", "trades": 0, "wins": 0, "gross_pct": 0.0, "cost_pct": 0.0, "net_pct": 0.0, "net_inr": 0.0})
    by_month = defaultdict(lambda: {"period": "", "trades": 0, "wins": 0, "gross_pct": 0.0, "cost_pct": 0.0, "net_pct": 0.0, "net_inr": 0.0})

    win_sum = 0.0
    loss_sum = 0.0
    wins_total = 0

    for t in all_trades:
        cum_gross += t["gross_pct"]
        cum_net += t["net_pct"]
        t["cum_net_pct"] = round(cum_net, 4)
        peak_net = max(peak_net, cum_net)
        max_dd = max(max_dd, peak_net - cum_net)

        if t["net_pct"] > 0:
            wins_total += 1
            win_sum += t["net_pct"]
        else:
            loss_sum += abs(t["net_pct"])

        equity_curve.append(
            {
                "time": t["exit_time"],
                "cum_gross_pct": round(cum_gross, 3),
                "cum_net_pct": round(cum_net, 3),
                "cum_net_inr": round(cap * (cum_net / 100.0), 2),
            }
        )

        day_k = t["exit_time"][:10]
        try:
            d_obj = datetime.fromisoformat(day_k).date()
            iso_y, iso_w, _ = d_obj.isocalendar()
            week_k = f"{iso_y}-W{iso_w:02d}"
            month_k = day_k[:7]
        except ValueError:
            week_k = day_k
            month_k = day_k[:7]

        for bucket, key in ((by_day, day_k), (by_week, week_k), (by_month, month_k)):
            slot = bucket[key]
            slot["period"] = key
            slot["trades"] += 1
            if t["net_pct"] > 0:
                slot["wins"] += 1
            slot["gross_pct"] += t["gross_pct"]
            slot["cost_pct"] += t["cost_pct"]
            slot["net_pct"] += t["net_pct"]
            slot["net_inr"] += t["net_inr"]

    def _finalize_buckets(b_map):
        out = []
        running = 0.0
        for k in sorted(b_map.keys()):
            s = b_map[k]
            running += s["net_pct"]
            out.append(
                {
                    "period": s["period"],
                    "trades": s["trades"],
                    "win_rate_pct": round(s["wins"] / s["trades"] * 100.0, 1) if s["trades"] else None,
                    "gross_pct": round(s["gross_pct"], 3),
                    "cost_pct": round(s["cost_pct"], 3),
                    "net_pct": round(s["net_pct"], 3),
                    "cum_net_pct": round(running, 3),
                    "net_inr": round(s["net_inr"], 2),
                }
            )
        return out

    n_total = len(all_trades)
    cost_total = sum(t["cost_pct"] for t in all_trades)
    pf = round(win_sum / loss_sum, 2) if loss_sum > 1e-6 else (9.99 if win_sum > 0 else 0.0)

    # Broker Trading Cost Sensitivity Table (0.14% -> 0.06% + user's chosen cost!)
    cost_levels = sorted({0.14, 0.10, 0.08, 0.06, round(cost_rt, 4)}, reverse=True)
    cost_sensitivity = []
    for c_lvl in cost_levels:
        scale = (c_lvl / cost_rt) if cost_rt > 1e-6 else 0.0
        c_sim = sum((t["cost_pct"] * scale if cost_rt > 1e-6 else c_lvl) for t in all_trades)
        n_sim = cum_gross - c_sim
        cost_sensitivity.append(
            {
                "round_trip_cost_pct": c_lvl,
                "is_selected": abs(c_lvl - cost_rt) < 1e-5,
                "total_cost_pct": round(c_sim, 3),
                "net_pnl_pct": round(n_sim, 3),
                "net_pnl_inr": round(cap * (n_sim / 100.0), 2),
            }
        )

    params = {
        "category": category,
        "strategy": strategy,
        "symbol": sym_upper,
        "timeframe": timeframe,
        "horizon": horizon,
        "round_trip_cost_pct": cost_rt,
        "capital_inr": cap,
        "adjustment": adjustment,
        "sl_pct": sl_pct,
        "target_pct": target_pct,
        "breach_pct": breach_pct,
        "intraday_eod_exit": intraday_eod_exit,
        "per_scrip_strategies": per_scrip_strategies or {},
    }
    metrics = {
        "total_trades": n_total,
        "wins": wins_total,
        "losses": n_total - wins_total,
        "win_rate_pct": round(wins_total / n_total * 100.0, 1) if n_total else None,
        "gross_pnl_pct": round(cum_gross, 3),
        "cost_pnl_pct": round(cost_total, 3),
        "net_pnl_pct": round(cum_net, 3),
        "net_pnl_inr": round(cap * (cum_net / 100.0), 2),
        "max_drawdown_pct": round(max_dd, 3),
        "profit_factor": pf,
    }

    run_name = f"{sym_upper} · {category}/{strategy} ({timeframe}, {horizon}, cost {cost_rt}%)"
    result = {
        "status": "ok",
        "run_name": run_name,
        "params": params,
        "metrics": metrics,
        "cost_sensitivity": cost_sensitivity,
        "equity_curve": equity_curve,
        "period_breakdown": {
            "daily": _finalize_buckets(by_day),
            "weekly": _finalize_buckets(by_week),
            "monthly": _finalize_buckets(by_month),
        },
        "per_scrip_summary": list(per_scrip_map.values()),
        "trades": all_trades,
    }

    if save:
        run_id, backend = save_backtest_run(result, sqlite_path=sqlite_path)
        result["run_id"] = run_id
        result["storage_backend"] = backend

    return result
