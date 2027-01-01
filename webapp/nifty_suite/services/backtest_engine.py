"""Isolated NIFTY 50 Futures/Technical & Option Strategy Backtesting + Auto-Optimizer (`nifty` DB).

Uses ONLY historical Spot, Futures & India VIX candles stored in `DATABASES['nifty']`
and saves all backtest runs exclusively in `nifty_backtest_run`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from zoneinfo import ZoneInfo

from nifty_suite.models import (
    NiftyAggregateCandle,
    NiftyBacktestRun,
    NiftyInstrument,
)
from nifty_suite.services.collector import RISK_FREE_RATE, _bs_price
from nifty_suite.services.indicators import compute_indicator_pack

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_NIFTY_LOT_SIZE = 65


def _load_aligned_bars(role: str, tf: str, limit: int = 4000) -> tuple[NiftyInstrument | None, list[dict[str, Any]]]:
    inst = (
        NiftyInstrument.objects.using("nifty")
        .filter(role=role, is_active=True)
        .first()
    ) or (
        NiftyInstrument.objects.using("nifty")
        .filter(role=NiftyInstrument.ROLE_FUT_CURRENT, is_active=True)
        .first()
    )
    if inst is None:
        return None, []

    rows = list(
        NiftyAggregateCandle.objects.using("nifty")
        .filter(instrument=inst, timeframe=tf)
        .order_by("-timestamp")
        .values("timestamp", "open", "high", "low", "close", "volume", "open_interest")[:limit]
    )
    rows.reverse()

    vix_inst = (
        NiftyInstrument.objects.using("nifty")
        .filter(role=NiftyInstrument.ROLE_VIX, is_active=True)
        .first()
    )
    vix_map: dict[str, float] = {}
    if vix_inst:
        vrows = list(
            NiftyAggregateCandle.objects.using("nifty")
            .filter(instrument=vix_inst, timeframe=tf)
            .order_by("-timestamp")
            .values("timestamp", "close")[:limit]
        )
        for vr in vrows:
            vix_map[vr["timestamp"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST")] = float(vr["close"])

    bars = []
    last_vix = 13.5
    for r in rows:
        t_ist = r["timestamp"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
        if t_ist in vix_map:
            last_vix = vix_map[t_ist]
        bars.append(
            {
                "timestamp": r["timestamp"],
                "time_ist": t_ist,
                "date_ist": t_ist[:10],
                "hhmm": t_ist[11:16],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(r["volume"] or 0),
                "oi": int(r["open_interest"] or 0),
                "vix": last_vix,
            }
        )
    return inst, bars


def _compute_metrics(trades: list[dict[str, Any]], initial_capital: float) -> dict[str, Any]:
    equity = initial_capital
    peak = initial_capital
    max_dd = 0.0
    max_dd_pct = 0.0
    wins = 0
    gross_win = 0.0
    gross_loss = 0.0
    equity_curve = [{"idx": 0, "time": "Start", "equity": round(initial_capital, 2), "dd_pct": 0.0}]

    for idx, t in enumerate(trades, 1):
        pnl = float(t["net_pnl"])
        equity += pnl
        if pnl > 0:
            wins += 1
            gross_win += pnl
        elif pnl < 0:
            gross_loss += abs(pnl)
        if equity > peak:
            peak = equity
        dd = peak - equity
        dd_pct = (dd / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
        equity_curve.append(
            {
                "idx": idx,
                "time": t["exit_time"][:16],
                "equity": round(equity, 2),
                "dd_pct": round(dd_pct, 2),
            }
        )

    n = len(trades)
    net_pnl = equity - initial_capital
    roi_pct = (net_pnl / initial_capital * 100.0) if initial_capital > 0 else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    win_rate = (100.0 * wins / n) if n else 0.0

    # Last 30% Out-of-Sample P&L
    split_idx = int(n * 0.7)
    oos_pnl = sum(float(t["net_pnl"]) for t in trades[split_idx:]) if n >= 4 else 0.0
    calmar = (roi_pct / max(0.5, max_dd_pct)) if roi_pct > 0 else 0.0

    return {
        "total_trades": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate_pct": round(win_rate, 1),
        "net_pnl": round(net_pnl, 2),
        "roi_pct": round(roi_pct, 2),
        "profit_factor": round(min(pf, 99.0), 2),
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "oos_30_pnl": round(oos_pnl, 2),
        "calmar": round(calmar, 2),
        "final_equity": round(equity, 2),
        "avg_trade_pnl": round(net_pnl / n, 2) if n else 0.0,
        "equity_curve": equity_curve,
    }


# ---------------------------------------------------------------------------
# 1. NIFTY Futures / Technical Backtester + Fast Auto-Optimizer (Min DD)
# ---------------------------------------------------------------------------
def _simulate_technical_core(
    bars: list[dict[str, Any]],
    series: list[dict[str, Any]],
    *,
    strategy: str,
    tf: str,
    qty: int,
    sl_pct: float,
    target_pct: float,
    adx_min: float,
    min_vix: float,
    max_vix: float,
    entry_start_time: str,
    direction: str,
    max_trades_per_day: int,
    intraday_sqoff: bool,
    brokerage_per_trade: float,
) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    pos: dict[str, Any] | None = None
    day_count: dict[str, int] = {}

    for i in range(52, len(series)):
        s = series[i]
        b = bars[i]
        vix = b["vix"]
        px = s["close"]
        hi = s["high"]
        lo = s["low"]

        if pos is not None:
            exit_px = None
            reason = None
            if pos["side"] == "LONG":
                if lo <= pos["sl"]:
                    exit_px, reason = pos["sl"], "SL HIT"
                elif hi >= pos["target"]:
                    exit_px, reason = pos["target"], "TARGET HIT"
            else:
                if hi >= pos["sl"]:
                    exit_px, reason = pos["sl"], "SL HIT"
                elif lo <= pos["target"]:
                    exit_px, reason = pos["target"], "TARGET HIT"

            if exit_px is None and intraday_sqoff and tf != "1d" and b["hhmm"] >= "15:15":
                exit_px, reason = px, "EOD SQUAREOFF"
            elif exit_px is None and strategy == "supertrend_flip":
                if (pos["side"] == "LONG" and s["supertrend_dir"] == -1) or (
                    pos["side"] == "SHORT" and s["supertrend_dir"] == 1
                ):
                    exit_px, reason = px, "ST FLIP"

            if exit_px is not None:
                mult = 1.0 if pos["side"] == "LONG" else -1.0
                gross = mult * (exit_px - pos["entry"]) * qty
                net = gross - brokerage_per_trade
                trades.append(
                    {
                        "side": pos["side"],
                        "entry_time": pos["entry_time"],
                        "exit_time": b["time_ist"],
                        "entry_price": round(pos["entry"], 2),
                        "exit_price": round(exit_px, 2),
                        "vix_at_entry": round(pos["vix"], 2),
                        "qty": qty,
                        "gross_pnl": round(gross, 2),
                        "net_pnl": round(net, 2),
                        "reason": reason,
                    }
                )
                pos = None
                continue

        if pos is None:
            if intraday_sqoff and tf != "1d":
                if b["hhmm"] < entry_start_time or b["hhmm"] >= "14:45":
                    continue
            if max_trades_per_day > 0 and day_count.get(b["date_ist"], 0) >= max_trades_per_day:
                continue
            if not (min_vix <= vix <= max_vix):
                continue

            adx = s["adx14"] or 0.0
            rsi = s["rsi14"] or 50.0
            st_dir = s["supertrend_dir"]
            ema9 = s["ema9"] or px
            ema21 = s["ema21"] or px
            prev_s = series[i - 1]
            sig = None

            if strategy == "strategy_no1_trend":
                if adx >= adx_min and st_dir == 1 and rsi >= 55.0:
                    sig = "LONG"
                elif adx >= adx_min and st_dir == -1 and rsi <= 45.0:
                    sig = "SHORT"
            elif strategy == "ema_crossover_adx":
                p_ema9 = prev_s["ema9"] or px
                p_ema21 = prev_s["ema21"] or px
                if adx >= adx_min and p_ema9 <= p_ema21 and ema9 > ema21:
                    sig = "LONG"
                elif adx >= adx_min and p_ema9 >= p_ema21 and ema9 < ema21:
                    sig = "SHORT"
            elif strategy == "supertrend_flip":
                if prev_s["supertrend_dir"] == -1 and st_dir == 1:
                    sig = "LONG"
                elif prev_s["supertrend_dir"] == 1 and st_dir == -1:
                    sig = "SHORT"
            elif strategy == "bb_mean_reversion":
                if s["bb_lower"] and px < s["bb_lower"] and rsi < 35.0:
                    sig = "LONG"
                elif s["bb_upper"] and px > s["bb_upper"] and rsi > 65.0:
                    sig = "SHORT"

            if sig == "LONG" and direction == "SHORT_ONLY":
                sig = None
            elif sig == "SHORT" and direction == "LONG_ONLY":
                sig = None

            if sig:
                sl = px * (1.0 - sl_pct / 100.0) if sig == "LONG" else px * (1.0 + sl_pct / 100.0)
                tgt = px * (1.0 + target_pct / 100.0) if sig == "LONG" else px * (1.0 - target_pct / 100.0)
                pos = {
                    "side": sig,
                    "entry": px,
                    "entry_time": b["time_ist"],
                    "sl": sl,
                    "target": tgt,
                    "vix": vix,
                }
                day_count[b["date_ist"]] = day_count.get(b["date_ist"], 0) + 1

    return trades


def run_nifty_technical_backtest(params: dict[str, Any], save_run: bool = True) -> dict[str, Any]:
    role = str(params.get("role") or "FUT_CURRENT").upper()
    tf = str(params.get("timeframe") or "5m").lower()
    if tf not in ("5m", "15m", "1h", "1d"):
        tf = "5m"
    strategy = str(params.get("strategy") or "ema_crossover_adx")
    capital = max(25000.0, float(params.get("capital") or 200000.0))
    lots = max(1, int(params.get("lots") or 1))
    sl_pct = max(0.1, float(params.get("sl_pct") or 0.5))
    target_pct = max(0.2, float(params.get("target_pct") or 0.6))
    adx_min = float(params.get("adx_min") or 20.0)
    min_vix = float(params.get("min_vix") or 0.0)
    max_vix = float(params.get("max_vix") or 20.0)
    entry_start_time = str(params.get("entry_start_time") or "11:00")
    direction = str(params.get("direction") or "BOTH").upper()
    if direction not in ("BOTH", "LONG_ONLY", "SHORT_ONLY"):
        direction = "BOTH"
    max_trades_per_day = int(params.get("max_trades_per_day") if params.get("max_trades_per_day") is not None else 1)
    intraday_sqoff = bool(params.get("intraday_squareoff", True))
    brokerage_per_trade = float(params.get("cost_per_trade") or 65.0)

    inst, bars = _load_aligned_bars(role, tf, limit=5000)
    if not inst or len(bars) < 60:
        return {"status": "error", "message": "Not enough candles in `nifty` DB to backtest."}

    lot_size = int(inst.lot_size) if inst.lot_size > 1 else DEFAULT_NIFTY_LOT_SIZE
    qty = lots * lot_size
    series = compute_indicator_pack(bars)["series"]

    trades = _simulate_technical_core(
        bars,
        series,
        strategy=strategy,
        tf=tf,
        qty=qty,
        sl_pct=sl_pct,
        target_pct=target_pct,
        adx_min=adx_min,
        min_vix=min_vix,
        max_vix=max_vix,
        entry_start_time=entry_start_time,
        direction=direction,
        max_trades_per_day=max_trades_per_day,
        intraday_sqoff=intraday_sqoff,
        brokerage_per_trade=brokerage_per_trade,
    )

    metrics = _compute_metrics(trades, capital)
    clean_params = {
        "role": inst.role,
        "symbol": inst.fyers_symbol,
        "timeframe": tf,
        "strategy": strategy,
        "capital": capital,
        "lots": lots,
        "lot_size": lot_size,
        "sl_pct": sl_pct,
        "target_pct": target_pct,
        "adx_min": adx_min,
        "min_vix": min_vix,
        "max_vix": max_vix,
        "entry_start_time": entry_start_time,
        "direction": direction,
        "max_trades_per_day": max_trades_per_day,
        "intraday_squareoff": intraday_sqoff,
    }

    run_id = None
    if save_run:
        run_obj = NiftyBacktestRun.objects.using("nifty").create(
            engine="TECHNICAL",
            strategy_name=f"NIFTY {strategy} ({tf} {entry_start_time} {direction})",
            timeframe=tf,
            params_json=clean_params,
            metrics_json={k: v for k, v in metrics.items() if k != "equity_curve"},
            trades_json=trades[-300:],
        )
        run_id = run_obj.id

    return {
        "status": "ok",
        "run_id": run_id,
        "params": clean_params,
        "metrics": metrics,
        "trades": trades[-200:],
    }


def optimize_nifty_technical_strategy(base_params: dict[str, Any]) -> dict[str, Any]:
    """Auto-Optimize across all NIFTY technical strategies for MINIMUM DRAWDOWN + HIGH PF + OOS>0."""
    role = str(base_params.get("role") or "FUT_CURRENT").upper()
    capital = max(25000.0, float(base_params.get("capital") or 200000.0))
    lots = max(1, int(base_params.get("lots") or 1))
    adx_min = float(base_params.get("adx_min") or 20.0)
    max_dd_cap = float(base_params.get("max_dd_cap") or 8.0)

    strategies = ["ema_crossover_adx", "bb_mean_reversion", "supertrend_flip", "strategy_no1_trend"]
    timeframes = ["5m", "15m"]
    start_times = ["09:15", "11:00"]
    directions = ["BOTH", "LONG_ONLY"]
    sl_grid = [0.25, 0.35, 0.50]
    tgt_grid = [0.60, 1.00, 1.50]
    vix_grid = [16.0, 20.0]

    results: list[dict[str, Any]] = []
    tested = 0

    for tf in timeframes:
        inst, bars = _load_aligned_bars(role, tf, limit=5000)
        if not inst or len(bars) < 80:
            continue
        series = compute_indicator_pack(bars)["series"]
        lot_size = int(inst.lot_size) if inst.lot_size > 1 else DEFAULT_NIFTY_LOT_SIZE
        qty = lots * lot_size

        for strat in strategies:
            for start_t in start_times:
                for direc in directions:
                    for sl in sl_grid:
                        for tgt in tgt_grid:
                            for vmax in vix_grid:
                                tested += 1
                                trades = _simulate_technical_core(
                                    bars,
                                    series,
                                    strategy=strat,
                                    tf=tf,
                                    qty=qty,
                                    sl_pct=sl,
                                    target_pct=tgt,
                                    adx_min=adx_min,
                                    min_vix=0.0,
                                    max_vix=vmax,
                                    entry_start_time=start_t,
                                    direction=direc,
                                    max_trades_per_day=1,
                                    intraday_sqoff=True,
                                    brokerage_per_trade=65.0,
                                )
                                if len(trades) < 10:
                                    continue
                                m = _compute_metrics(trades, capital)
                                if m["net_pnl"] <= 0 or m["max_drawdown_pct"] > max_dd_cap or m["profit_factor"] < 1.35:
                                    continue
                                oos_bonus = 1.25 if m["oos_30_pnl"] > 0 else 0.45
                                score = m["calmar"] * min(m["profit_factor"], 4.0) * oos_bonus
                                results.append(
                                    {
                                        "strategy": strat,
                                        "timeframe": tf,
                                        "entry_start_time": start_t,
                                        "direction": direc,
                                        "sl_pct": sl,
                                        "target_pct": tgt,
                                        "max_vix": vmax,
                                        "max_trades_per_day": 1,
                                        "trades": m["total_trades"],
                                        "win_rate_pct": m["win_rate_pct"],
                                        "profit_factor": m["profit_factor"],
                                        "net_pnl": m["net_pnl"],
                                        "roi_pct": m["roi_pct"],
                                        "max_drawdown_pct": m["max_drawdown_pct"],
                                        "oos_30_pnl": m["oos_30_pnl"],
                                        "calmar": m["calmar"],
                                        "score": round(score, 2),
                                    }
                                )

    results.sort(key=lambda r: (r["oos_30_pnl"] > 0, r["calmar"], r["profit_factor"]), reverse=True)
    return {
        "status": "ok",
        "role": role,
        "tested": tested,
        "qualified": len(results),
        "top_configs": results[:12],
    }


# ---------------------------------------------------------------------------
# 2. NIFTY Option Strategy Backtester & Auto-Optimizer (Weekly & Monthly + VIX)
# ---------------------------------------------------------------------------
def _estimate_dte_years(dt_obj: datetime, expiry_cycle: str) -> float:
    d = dt_obj.astimezone(IST).date()
    if expiry_cycle == "MONTHLY":
        days_left = max(1, (28 - d.day) if d.day <= 25 else (30 - d.day + 25))
    else:
        days_left = (1 - d.weekday()) % 7
        if days_left == 0:
            days_left = 1
    return max(0.5, float(days_left)) / 365.0


def _align_trend_onto_5m(
    bars_sig: list[dict[str, Any]],
    series_sig: list[dict[str, Any]],
    bars_5m: list[dict[str, Any]],
    sig_tf_seconds: int,
) -> list[dict[str, Any] | None]:
    """Map the latest COMPLETED signal-timeframe indicator bar onto each 5m bar (zero lookahead)."""
    aligned: list[dict[str, Any] | None] = [None] * len(bars_5m)
    j = 52
    n_sig = len(bars_sig)
    for i5, b5 in enumerate(bars_5m):
        ts5 = b5["timestamp"]
        while j + 1 < n_sig and (ts5 - bars_sig[j + 1]["timestamp"]).total_seconds() >= sig_tf_seconds:
            j += 1
        if j < n_sig and (ts5 - bars_sig[j]["timestamp"]).total_seconds() >= sig_tf_seconds:
            aligned[i5] = series_sig[j]
    return aligned


def _simulate_option_core(
    bars: list[dict[str, Any]],
    series: list[dict[str, Any]],
    *,
    strategy: str,
    expiry_cycle: str,
    qty: int,
    sl_pct: float,
    target_pct: float,
    adx_min: float,
    min_vix: float,
    max_vix: float,
    entry_hhmm: str,
    exit_hhmm: str,
    allow_pe: bool,
    cost_per_trade: float,
    slippage_pts: float = 2.0,
    strict_5m_wicks: bool = True,
    require_5m_vix_rising: bool = True,
    vix_30m_min_delta: float = 0.05,
    bars_5m: list[dict[str, Any]] | None = None,
    aligned_sig_5m: list[dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    exec_bars = bars_5m if (strict_5m_wicks and bars_5m) else bars
    sig_lookup = aligned_sig_5m if (strict_5m_wicks and bars_5m and aligned_sig_5m) else series
    use_5m_exec = bool(strict_5m_wicks and bars_5m)
    vix_lookback_bars = 6 if use_5m_exec else 2  # 6 x 5m = 30 min (or 2 x 15m = 30 min)

    days_idx: dict[str, list[int]] = {}
    for idx in range(52, len(exec_bars)):
        days_idx.setdefault(exec_bars[idx]["date_ist"], []).append(idx)

    half_slip = max(0.0, float(slippage_pts)) / 2.0
    trades: list[dict[str, Any]] = []

    for _, indices in sorted(days_idx.items()):
        for k_pos, idx in enumerate(indices):
            b = exec_bars[idx]
            s = sig_lookup[idx]
            if s is None:
                continue
            if b["hhmm"] < entry_hhmm or b["hhmm"] >= "14:45":
                continue
            vix = max(8.0, b["vix"])
            if not (min_vix <= vix <= max_vix):
                continue

            # 5-minute Rising IV/VIX confirmation (30-min expanding Vega filter for option buyers)
            if require_5m_vix_rising and strategy == "strategy_no1_atm_buyer":
                vix_prev = exec_bars[max(0, idx - vix_lookback_bars)]["vix"]
                if (vix - vix_prev) < vix_30m_min_delta:
                    continue

            spot = b["close"]
            atm = round(spot / 50.0) * 50.0
            sigma = (vix * 1.05) / 100.0
            T_entry = _estimate_dte_years(b["timestamp"], expiry_cycle)

            legs: list[tuple[str, float, str]] = []
            label = ""

            if strategy == "strategy_no1_atm_buyer":
                adx = s["adx14"] or 0.0
                rsi = s["rsi14"] or 50.0
                st_dir = s["supertrend_dir"]
                if adx >= adx_min and st_dir == 1 and rsi >= 55.0:
                    legs = [("BUY", atm, "CE")]
                    label = f"BUY {int(atm)} CE"
                elif allow_pe and adx >= adx_min and st_dir == -1 and rsi <= 45.0:
                    legs = [("BUY", atm, "PE")]
                    label = f"BUY {int(atm)} PE"
                else:
                    continue
            elif strategy == "short_atm_straddle":
                legs = [("SELL", atm, "CE"), ("SELL", atm, "PE")]
                label = f"SELL {int(atm)} Straddle"
            elif strategy == "short_otm_strangle":
                legs = [("SELL", atm + 200, "CE"), ("SELL", atm - 200, "PE")]
                label = f"SELL {int(atm-200)}PE / {int(atm+200)}CE"
            elif strategy == "iron_condor":
                legs = [
                    ("SELL", atm + 150, "CE"),
                    ("BUY", atm + 300, "CE"),
                    ("SELL", atm - 150, "PE"),
                    ("BUY", atm - 300, "PE"),
                ]
                label = f"Iron Condor {int(atm)}"
            else:
                continue

            leg_entries = []
            for side, strike, otype in legs:
                base_px = max(2.0, _bs_price(spot, strike, T_entry, RISK_FREE_RATE, sigma, otype))
                # Apply entry half-slippage against the trader (higher fill on BUY, lower on SELL)
                fill_px = (base_px + half_slip) if side == "BUY" else max(0.5, base_px - half_slip)
                leg_entries.append((side, strike, otype, fill_px))

            if strategy == "strategy_no1_atm_buyer":
                ref_prem = leg_entries[0][3]
            else:
                ref_prem = max(
                    10.0,
                    sum(px if side == "SELL" else -px for side, _, _, px in leg_entries),
                )

            max_loss_pts = ref_prem * (sl_pct / 100.0)
            target_pts = ref_prem * (target_pct / 100.0)

            exit_time = b["time_ist"]
            exit_reason = "TIME EXIT"
            pnl_pts = -half_slip * len(leg_entries)
            exit_prem = ref_prem

            for j in indices[k_pos + 1 :]:
                bj = exec_bars[j]
                elapsed_yrs = max(0.0, (bj["timestamp"] - b["timestamp"]).total_seconds()) / (365.0 * 86400.0)
                Tj = max(0.0005, T_entry - elapsed_yrs)
                sig_j = (max(8.0, bj["vix"]) * 1.05) / 100.0

                if strict_5m_wicks and len(leg_entries) == 1:
                    side, strike, otype, px0 = leg_entries[0]
                    w_spot = bj["low"] if otype == "CE" else bj["high"]
                    b_spot = bj["high"] if otype == "CE" else bj["low"]
                    worst_opt = max(0.5, _bs_price(w_spot, strike, Tj, RISK_FREE_RATE, sig_j, otype))
                    best_opt = max(0.5, _bs_price(b_spot, strike, Tj, RISK_FREE_RATE, sig_j, otype))
                    close_opt = max(0.5, _bs_price(bj["close"], strike, Tj, RISK_FREE_RATE, sig_j, otype))
                    worst_pnl = (worst_opt - px0) if side == "BUY" else (px0 - best_opt)
                    best_pnl = (best_opt - px0) if side == "BUY" else (px0 - worst_opt)
                    close_pnl = (close_opt - px0) if side == "BUY" else (px0 - close_opt)
                else:
                    cur_pnl_pts = 0.0
                    for side, strike, otype, px0 in leg_entries:
                        px_now = max(0.5, _bs_price(bj["close"], strike, Tj, RISK_FREE_RATE, sig_j, otype))
                        cur_pnl_pts += (px_now - px0) if side == "BUY" else (px0 - px_now)
                    worst_pnl = best_pnl = close_pnl = cur_pnl_pts

                exit_slip = half_slip * len(leg_entries)
                if worst_pnl <= -max_loss_pts:
                    pnl_pts = -max_loss_pts - exit_slip
                    exit_prem = ref_prem + pnl_pts if strategy == "strategy_no1_atm_buyer" else ref_prem - pnl_pts
                    exit_time = bj["time_ist"]
                    exit_reason = f"SL -{sl_pct:.0f}%"
                    break
                if best_pnl >= target_pts:
                    pnl_pts = target_pts - exit_slip
                    exit_prem = ref_prem + pnl_pts if strategy == "strategy_no1_atm_buyer" else ref_prem - pnl_pts
                    exit_time = bj["time_ist"]
                    exit_reason = f"TARGET +{target_pct:.0f}%"
                    break
                if bj["hhmm"] >= exit_hhmm:
                    pnl_pts = close_pnl - exit_slip
                    exit_prem = ref_prem + pnl_pts if strategy == "strategy_no1_atm_buyer" else ref_prem - pnl_pts
                    exit_time = bj["time_ist"]
                    exit_reason = f"EXIT {exit_hhmm}"
                    break
                pnl_pts = close_pnl - exit_slip
                exit_prem = ref_prem + pnl_pts if strategy == "strategy_no1_atm_buyer" else ref_prem - pnl_pts
                exit_time = bj["time_ist"]

            gross = pnl_pts * qty
            net = gross - cost_per_trade
            trades.append(
                {
                    "side": label,
                    "entry_time": b["time_ist"],
                    "exit_time": exit_time,
                    "entry_price": round(ref_prem, 2),
                    "exit_price": round(max(0.0, exit_prem), 2),
                    "vix_at_entry": round(vix, 2),
                    "qty": qty,
                    "gross_pnl": round(gross, 2),
                    "net_pnl": round(net, 2),
                    "reason": exit_reason,
                }
            )
            break

    return trades


def run_nifty_option_backtest(params: dict[str, Any], save_run: bool = True) -> dict[str, Any]:
    tf = str(params.get("timeframe") or "15m").lower()
    if tf not in ("5m", "15m", "1h"):
        tf = "15m"
    strategy = str(params.get("strategy") or "strategy_no1_atm_buyer")
    expiry_cycle = str(params.get("expiry_cycle") or "WEEKLY").upper()
    capital = max(25000.0, float(params.get("capital") or 100000.0))
    lots = max(1, int(params.get("lots") or 1))
    sl_pct = max(5.0, float(params.get("sl_pct") or 20.0))
    target_pct = max(10.0, float(params.get("target_pct") or 50.0))
    adx_min = float(params.get("adx_min") or 20.0)
    min_vix = float(params.get("min_vix") or 0.0)
    max_vix = float(params.get("max_vix") or 18.0)
    entry_hhmm = str(params.get("entry_time") or "11:00")
    exit_hhmm = str(params.get("exit_time") or "15:25")
    allow_pe = bool(params.get("allow_pe", True))
    cost_per_trade = float(params.get("cost_per_trade") or 80.0)
    slippage_pts = max(0.0, float(params.get("slippage_pts") if params.get("slippage_pts") is not None else 2.0))
    strict_5m_wicks = bool(params.get("strict_5m_wicks", True))
    require_5m_vix_rising = bool(params.get("require_5m_vix_rising", True))
    vix_30m_min_delta = float(params.get("vix_30m_min_delta") if params.get("vix_30m_min_delta") is not None else 0.05)

    inst, bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, tf, limit=5000)
    if not inst or len(bars) < 80:
        return {"status": "error", "message": "Not enough NIFTY candles in `nifty` DB."}

    lot_size = int(inst.lot_size) if inst.lot_size > 1 else DEFAULT_NIFTY_LOT_SIZE
    qty = lots * lot_size
    series = compute_indicator_pack(bars)["series"]

    bars_5m = None
    aligned_sig_5m = None
    if strict_5m_wicks:
        if tf == "5m":
            bars_5m = bars
            aligned_sig_5m = series
        else:
            _, b5 = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, "5m", limit=15000)
            if len(b5) >= 80:
                bars_5m = b5
                sig_secs = 900 if tf == "15m" else 3600
                aligned_sig_5m = _align_trend_onto_5m(bars, series, b5, sig_secs)

    trades = _simulate_option_core(
        bars,
        series,
        strategy=strategy,
        expiry_cycle=expiry_cycle,
        qty=qty,
        sl_pct=sl_pct,
        target_pct=target_pct,
        adx_min=adx_min,
        min_vix=min_vix,
        max_vix=max_vix,
        entry_hhmm=entry_hhmm,
        exit_hhmm=exit_hhmm,
        allow_pe=allow_pe,
        cost_per_trade=cost_per_trade,
        slippage_pts=slippage_pts,
        strict_5m_wicks=strict_5m_wicks,
        require_5m_vix_rising=require_5m_vix_rising,
        vix_30m_min_delta=vix_30m_min_delta,
        bars_5m=bars_5m,
        aligned_sig_5m=aligned_sig_5m,
    )

    metrics = _compute_metrics(trades, capital)
    clean_params = {
        "strategy": strategy,
        "expiry_cycle": expiry_cycle,
        "timeframe": tf,
        "capital": capital,
        "lots": lots,
        "lot_size": lot_size,
        "sl_pct": sl_pct,
        "target_pct": target_pct,
        "adx_min": adx_min,
        "min_vix": min_vix,
        "max_vix": max_vix,
        "entry_time": entry_hhmm,
        "exit_time": exit_hhmm,
        "allow_pe": allow_pe,
        "slippage_pts": slippage_pts,
        "strict_5m_wicks": strict_5m_wicks,
        "require_5m_vix_rising": require_5m_vix_rising,
    }

    run_id = None
    if save_run:
        run_obj = NiftyBacktestRun.objects.using("nifty").create(
            engine="OPTION",
            strategy_name=f"NIFTY {strategy} ({expiry_cycle} {tf} SL{int(sl_pct)}/TG{int(target_pct)})",
            timeframe=tf,
            params_json=clean_params,
            metrics_json={k: v for k, v in metrics.items() if k != "equity_curve"},
            trades_json=trades[-300:],
        )
        run_id = run_obj.id

    return {
        "status": "ok",
        "run_id": run_id,
        "params": clean_params,
        "metrics": metrics,
        "trades": trades[-200:],
    }


def optimize_nifty_option_strategy(base_params: dict[str, Any]) -> dict[str, Any]:
    """Grid-search TF × Entry Time × CE/PE × SL% × Target% × Max VIX with realistic 5m wicks & slippage."""
    strategy = str(base_params.get("strategy") or "strategy_no1_atm_buyer")
    expiry_cycle = str(base_params.get("expiry_cycle") or "WEEKLY").upper()
    capital = max(25000.0, float(base_params.get("capital") or 100000.0))
    lots = max(1, int(base_params.get("lots") or 1))
    adx_min = float(base_params.get("adx_min") or 20.0)
    slippage_pts = max(0.0, float(base_params.get("slippage_pts") if base_params.get("slippage_pts") is not None else 2.0))
    strict_5m_wicks = bool(base_params.get("strict_5m_wicks", True))
    require_5m_vix_rising = bool(base_params.get("require_5m_vix_rising", True))

    tfs = ["5m", "15m"]
    entry_times = ["10:30", "11:00"]
    sl_grid = [15.0, 20.0, 25.0]
    tgt_grid = [40.0, 50.0, 65.0]
    vix_caps = [16.0, 18.0, 22.0]
    pe_modes = [True, False] if strategy == "strategy_no1_atm_buyer" else [True]

    _, shared_b5 = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, "5m", limit=15000)

    results = []
    tested = 0
    for tf in tfs:
        inst, bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, tf, limit=5000)
        if not inst or len(bars) < 80:
            continue
        series = compute_indicator_pack(bars)["series"]
        lot_size = int(inst.lot_size) if inst.lot_size > 1 else DEFAULT_NIFTY_LOT_SIZE
        qty = lots * lot_size

        b5_use = bars if tf == "5m" else (shared_b5 if len(shared_b5) >= 80 else None)
        aligned_5m = series if tf == "5m" else (
            _align_trend_onto_5m(bars, series, shared_b5, 900) if b5_use else None
        )

        for etime in entry_times:
            for allow_pe in pe_modes:
                for sl in sl_grid:
                    for tgt in tgt_grid:
                        for vmax in vix_caps:
                            tested += 1
                            trades = _simulate_option_core(
                                bars,
                                series,
                                strategy=strategy,
                                expiry_cycle=expiry_cycle,
                                qty=qty,
                                sl_pct=sl,
                                target_pct=tgt,
                                adx_min=adx_min,
                                min_vix=0.0,
                                max_vix=vmax,
                                entry_hhmm=etime,
                                exit_hhmm="15:25",
                                allow_pe=allow_pe,
                                cost_per_trade=80.0,
                                slippage_pts=slippage_pts,
                                strict_5m_wicks=strict_5m_wicks,
                                require_5m_vix_rising=require_5m_vix_rising,
                                bars_5m=b5_use,
                                aligned_sig_5m=aligned_5m,
                            )
                            if len(trades) < 10:
                                continue
                            m = _compute_metrics(trades, capital)
                            oos_bonus = 1.3 if m["oos_30_pnl"] > 0 else 0.4
                            score = m["calmar"] * min(m["profit_factor"], 4.0) * oos_bonus
                            results.append(
                                {
                                    "timeframe": tf,
                                    "entry_time": etime,
                                    "allow_pe": allow_pe,
                                    "sl_pct": sl,
                                    "target_pct": tgt,
                                    "max_vix": vmax,
                                    "trades": m["total_trades"],
                                    "win_rate_pct": m["win_rate_pct"],
                                    "net_pnl": m["net_pnl"],
                                    "roi_pct": m["roi_pct"],
                                    "profit_factor": m["profit_factor"],
                                    "max_drawdown_pct": m["max_drawdown_pct"],
                                    "oos_30_pnl": m["oos_30_pnl"],
                                    "calmar": m["calmar"],
                                    "score": round(score, 2),
                                }
                            )

    results.sort(key=lambda r: (r["oos_30_pnl"] > 0, r["calmar"], r["profit_factor"]), reverse=True)
    return {
        "status": "ok",
        "strategy": strategy,
        "expiry_cycle": expiry_cycle,
        "slippage_pts": slippage_pts,
        "strict_5m_wicks": strict_5m_wicks,
        "require_5m_vix_rising": require_5m_vix_rising,
        "tested": tested,
        "top_configs": results[:12],
    }
