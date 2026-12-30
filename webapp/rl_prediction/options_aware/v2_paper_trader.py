"""Regime-routed live paper-trading engine, NSE risk/math guards, and DB accuracy tracker.

Manual / simulation only: never places broker orders.
Uses existing RLPrediction and RLPredictionOutcome tables in the `rl` database
(`isoquant_rl`) with zero schema modifications; reads futures/options read-only.
"""

from collections import defaultdict
import csv
from datetime import datetime, time, timedelta
import io
from zoneinfo import ZoneInfo

import numpy as np
import torch
from django.db.models import Max
from django.utils import timezone

from options_store.models import OptionChainSnapshot
from prediction_store.models import (
    PredictionAggregateCandle,
    PredictionFutureCandle1m,
)
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.historical_dataset import MIN_CANDLES, iter_historical_datasets
from rl_prediction.data.options_aware_dataset import _aggregate_timestamp
from rl_prediction.data.options_aware_v2_dataset import (
    DAILY_MIN_CANDLES,
    V2_FEATURE_GROUPS,
    V2_FEATURE_NAMES,
    _build_next_contract_lookup,
    _compute_futures_positioning_matrix,
    _compute_pcr_reversal_features,
    _compute_sr_wall_features,
    _infer_strike_step,
)
from rl_prediction.models import RLPrediction, RLPredictionOutcome
from rl_prediction.options_aware.indicators import compute_technical_and_candle_features
from rl_prediction.options_aware.v2_adaptive_learner import (
    extract_adaptive_feature_vector,
    get_adaptive_brain_diagnostics,
    load_adaptive_brain,
    run_causal_walkforward_and_train,
)
from rl_prediction.options_aware.v2_predictor import (
    _TIMEFRAME_DELTAS,
    _load_cached_v2_policy,
    _load_live_bucketed_options,
    _map_action_and_probs,
    build_rollover_warm_series,
    parse_expiry_date,
    select_active_contract_dataset,
    select_active_option_expiry,
    select_latest_v2_run,
)

IST = ZoneInfo("Asia/Kolkata")
PAPER_MODE_KEY = "paper_regime"
DEFAULT_TIMEFRAME = "1h"
DEFAULT_POSITION_FRACTION = 0.25
COST_PER_SIDE_PCT = 0.07  # 0.05% fee + 0.02% slippage per side (matches v2 env)

# NSE math & anti-whipsaw thresholds
ENTRY_MIN_CONFIDENCE_PCT = 75.0
REVERSE_MIN_CONFIDENCE_PCT = 85.0
CHOPPY_MIN_ATR_PCT = 0.30  # > 2x NSE 0.14% round-trip cost
STOP_LOSS_ATR_MULT = 1.5
MAX_BACKFILL_BARS = 14  # ~2 NSE trading days of 1h candles

REGIME_POLICIES = (
    "adaptive_brain",
    "auto_symbol",
    "auto_market",
    "uptrend",
    "downtrend",
    "choppy",
)
DEFAULT_REGIME_POLICY = "adaptive_brain"
CHOPPY_ENGINES = ("specialists", "both_flat")
SESSION_MODES = (
    "nse_hybrid",  # Stocks: LONG overnight OK, SHORT EOD square-off; BANKNIFTY: LONG+SHORT overnight OK
    "intraday",    # All symbols square-off at 15:15 IST; fresh FLAT every morning
    "positional",  # Carry all positions overnight
)
DEFAULT_SESSION_MODE = "nse_hybrid"

_NSE_1H_CLOSES = (
    time(10, 15),
    time(11, 15),
    time(12, 15),
    time(13, 15),
    time(14, 15),
    time(15, 15),
    time(15, 40),
)
_IDX = {name: i for i, name in enumerate(V2_FEATURE_NAMES)}


def _compute_ema_series(values, span=9):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return np.array([], dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _compute_atr_series(candles, period=14):
    """Compute Wilder/SMA ATR(14) in price points from OHLC candles."""
    highs = np.asarray(candles[:, 1], dtype=np.float64)
    lows = np.asarray(candles[:, 2], dtype=np.float64)
    closes = np.asarray(candles[:, 3], dtype=np.float64)
    n = len(closes)
    if n == 0:
        return np.array([], dtype=np.float64)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(0.0, highs[0] - lows[0])
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    atr = np.empty(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - period + 1)
        atr[i] = float(np.mean(tr[start : i + 1]))
    return atr


def classify_market_regime(
    supertrend_dir,
    ema_trend_dist_pct,
    ema_50_dist_pct,
    ema9_dist_pct=None,
):
    """Classify market regime with slow trend + fast EMA9 reversal confirmation.

    - UPTREND: Supertrend UP, EMA9 > EMA21, Close > EMA50 (and Close > EMA9 if provided)
    - DOWNTREND: Supertrend DOWN, EMA9 < EMA21, Close < EMA50 (and Close < EMA9 if provided)
    - CHOPPY: Mixed / neutral or intraday reversal breaking EMA9
    """
    st = float(supertrend_dir)
    ema_fast = float(ema_trend_dist_pct)
    ema_slow = float(ema_50_dist_pct)
    ema9_ok_up = True if ema9_dist_pct is None else (float(ema9_dist_pct) > 0.0)
    ema9_ok_dn = True if ema9_dist_pct is None else (float(ema9_dist_pct) < 0.0)
    if st > 0 and ema_fast > 0 and ema_slow > 0 and ema9_ok_up:
        return "UPTREND"
    if st < 0 and ema_fast < 0 and ema_slow < 0 and ema9_ok_dn:
        return "DOWNTREND"
    return "CHOPPY"


def is_overnight_allowed(symbol, direction, session_mode=DEFAULT_SESSION_MODE):
    """Return True if holding `direction` overnight is permitted under `session_mode`."""
    d = _normalize_direction(direction)
    if d == "FLAT":
        return True
    if session_mode == "positional":
        return True
    if session_mode == "intraday":
        return False
    # nse_hybrid: BANKNIFTY allows LONG & SHORT overnight; stocks allow LONG only overnight
    if str(symbol).upper().strip() == "BANKNIFTY":
        return True
    return d == "LONG"


def is_eod_bar(candle_time, timeframe=DEFAULT_TIMEFRAME):
    """Return True if this completed candle is the closing NSE session bar (15:15 IST for 1h)."""
    if timeframe == "1d":
        return False
    ist_dt = candle_time.astimezone(IST)
    if timeframe == "1h":
        return ist_dt.hour == 15 and ist_dt.minute >= 15
    return ist_dt.hour == 15 and ist_dt.minute >= 15


def _get_nse_macro_bias_map():
    """Safely read cached NSE FII/DII + Delivery % macro bias per symbol (never fails offline)."""
    try:
        from chain.advanced_strategy_engine import get_nse_fii_dii_payload

        payload = get_nse_fii_dii_payload(force_refresh=False)
        if not isinstance(payload, dict):
            return {}
        cash = payload.get("cash") or []
        fii_net = 0.0
        for row in cash:
            cat = str(row.get("category") or "").upper()
            if "FII" in cat or "FPI" in cat:
                fii_net = float(row.get("net_value_cr") or 0.0)
                break
        # Normalize FII cash flow (+3000 Cr -> +0.50, -3000 Cr -> -0.50)
        fii_bias = max(-0.75, min(0.75, fii_net / 6000.0))

        bias_map = {"__MARKET__": round(fii_bias, 4)}
        for row in payload.get("delivery") or []:
            sym = str(row.get("symbol") or "").upper().strip()
            deliv = float(row.get("delivery_pct") or 50.0)
            chg = float(row.get("price_change_pct") or 0.0)
            # High delivery % amplifies institutional direction
            deliv_weight = max(0.0, min(1.0, (deliv - 35.0) / 40.0))
            stock_dir = max(-0.75, min(0.75, chg / 3.0)) * deliv_weight
            bias_map[sym] = round(max(-1.5, min(1.5, fii_bias + stock_dir)), 4)
        return bias_map
    except Exception:
        return {}


def apply_session_carry_rule(
    symbol,
    prev_state,
    current_candle_time,
    session_mode=DEFAULT_SESSION_MODE,
    current_contract_symbol=None,
):
    """Adjust previous logged position across a day boundary or contract expiry rollover."""
    state = dict(prev_state)
    prev_ts = state.get("observed_at")
    if prev_ts is None or state.get("position") == "FLAT":
        return state

    # Automatic expiry rollover guard: never carry an old expired contract's position into the new month!
    prev_contract = state.get("contract_symbol")
    if current_contract_symbol and prev_contract and prev_contract != current_contract_symbol:
        state["position"] = "FLAT"
        state["entry_price"] = None
        state["entry_time"] = None
        state["bars_held"] = 0
        state["session_reset_note"] = (
            f"Auto-rolled from expired {prev_contract} → {current_contract_symbol}; reset position to FLAT."
        )
        return state

    prev_day = prev_ts.astimezone(IST).date()
    cur_day = current_candle_time.astimezone(IST).date()
    if cur_day > prev_day and not is_overnight_allowed(symbol, state["position"], session_mode):
        state["position"] = "FLAT"
        state["entry_price"] = None
        state["entry_time"] = None
        state["bars_held"] = 0
        state["session_reset_note"] = (
            f"Reset prior-day {prev_state['position']} to FLAT at new session open ({session_mode})."
        )
    return state


def apply_nse_math_and_session_guards(
    *,
    symbol,
    candle_time,
    timeframe,
    effective_regime,
    prev_position,
    raw_direction,
    confidence_pct,
    atr_pct,
    decision_reason,
    session_mode=DEFAULT_SESSION_MODE,
    skip_confidence_gates=False,
    active_expiry_date=None,
):
    """Apply cost-aware NSE confidence/ATR guards, expiry-day rollover exit, and EOD session rules.

    - Never blocks risk-reducing exits (`LONG -> FLAT` or `SHORT -> FLAT`).
    - When `skip_confidence_gates=True` (used by Adaptive Brain whose LCB EV gate already calibrated
      probabilities and costs), applies ONLY expiry-day rollover exit & NSE hybrid EOD overnight rules.
    - On contract expiry day at 15:15 IST, exits ALL positions to FLAT so nothing carries into an expired contract.
    """
    prev_pos = _normalize_direction(prev_position)
    target = _normalize_direction(raw_direction)
    conf = float(confidence_pct or 0.0)
    atr_p = float(atr_pct or 0.0)
    notes = [decision_reason]
    guarded = False
    eod_squared_off = False
    overnight_tag = None

    if not skip_confidence_gates:
        # 1. Reversal guard (costs 2x = 0.14% immediately)
        if prev_pos in ("LONG", "SHORT") and target in ("LONG", "SHORT") and target != prev_pos:
            if conf < REVERSE_MIN_CONFIDENCE_PCT:
                target = "FLAT"
                guarded = True
                notes.append(
                    f"Anti-whipsaw: reversal conf {conf:.1f}% < {REVERSE_MIN_CONFIDENCE_PCT:.0f}% → exit to FLAT first."
                )
            elif effective_regime == "CHOPPY" and atr_p < CHOPPY_MIN_ATR_PCT:
                target = "FLAT"
                guarded = True
                notes.append(
                    f"Choppy ATR {atr_p:.2f}% < {CHOPPY_MIN_ATR_PCT:.2f}% cost floor → exit to FLAT instead of reversing."
                )

        # 2. Fresh entry guard from FLAT
        elif prev_pos == "FLAT" and target in ("LONG", "SHORT"):
            if conf < ENTRY_MIN_CONFIDENCE_PCT:
                target = "FLAT"
                guarded = True
                notes.append(
                    f"Confidence gate: {conf:.1f}% < {ENTRY_MIN_CONFIDENCE_PCT:.0f}% min entry threshold → stay FLAT."
                )
            elif effective_regime == "CHOPPY" and atr_p < CHOPPY_MIN_ATR_PCT:
                target = "FLAT"
                guarded = True
                notes.append(
                    f"Choppy ATR filter: 1h ATR {atr_p:.2f}% < {CHOPPY_MIN_ATR_PCT:.2f}% (needs >2x 0.14% NSE cost) → stay FLAT."
                )

    # 3. Expiry-day & EOD overnight session rule (15:15 IST bar)
    exp_d = parse_expiry_date(active_expiry_date)
    cur_d = candle_time.astimezone(IST).date()
    if is_eod_bar(candle_time, timeframe=timeframe) and target in ("LONG", "SHORT"):
        if exp_d is not None and cur_d >= exp_d:
            target = "FLAT"
            eod_squared_off = True
            notes.append(
                f"EXPIRY ROLLOVER EXIT (15:15 IST on {exp_d.isoformat()}): close expiring contract before next-month auto-rollover."
            )
        elif not is_overnight_allowed(symbol, target, session_mode=session_mode):
            target = "FLAT"
            eod_squared_off = True
            if session_mode == "nse_hybrid":
                notes.append(
                    "EOD Square-Off (15:15 IST): stock SHORT not held overnight (only stock LONG & BANKNIFTY both sides carried)."
                )
            else:
                notes.append("EOD Square-Off (15:15 IST): Intraday mode exits all positions before close.")
        else:
            if session_mode == "nse_hybrid":
                overnight_tag = (
                    "OVERNIGHT OK (BN OPTIONS HEDGE)"
                    if str(symbol).upper() == "BANKNIFTY"
                    else "OVERNIGHT LONG OK"
                )
            elif session_mode == "positional":
                overnight_tag = "OVERNIGHT CARRY"

    return {
        "direction": target,
        "raw_direction": _normalize_direction(raw_direction),
        "guarded": guarded,
        "eod_squared_off": eod_squared_off,
        "overnight_tag": overnight_tag,
        "decision_reason": " ".join(notes),
    }


def determine_next_action(prev_position, target_signal, eod_squared_off=False, overnight_tag=None, sl_triggered=False):
    """Return explicit manual execution guidance from previous position to target signal."""
    prev_pos = _normalize_direction(prev_position)
    target = _normalize_direction(target_signal)
    mapping = {
        ("FLAT", "LONG"): {
            "code": "ENTER_LONG",
            "label": "ENTER LONG",
            "urgency": "action",
            "tone": "long",
            "summary": "Open new manual LONG position at next open/LTP.",
        },
        ("LONG", "LONG"): {
            "code": "HOLD_LONG",
            "label": "HOLD LONG",
            "urgency": "hold",
            "tone": "long",
            "summary": "Keep existing LONG position open.",
        },
        ("LONG", "FLAT"): {
            "code": "EXIT_LONG",
            "label": "EXIT LONG → FLAT",
            "urgency": "action",
            "tone": "exit",
            "summary": "Close existing LONG position and move to FLAT.",
        },
        ("FLAT", "SHORT"): {
            "code": "ENTER_SHORT",
            "label": "ENTER SHORT",
            "urgency": "action",
            "tone": "short",
            "summary": "Open new manual SHORT position at next open/LTP.",
        },
        ("SHORT", "SHORT"): {
            "code": "HOLD_SHORT",
            "label": "HOLD SHORT",
            "urgency": "hold",
            "tone": "short",
            "summary": "Keep existing SHORT position open.",
        },
        ("SHORT", "FLAT"): {
            "code": "EXIT_SHORT",
            "label": "EXIT SHORT → FLAT",
            "urgency": "action",
            "tone": "exit",
            "summary": "Close existing SHORT position and move to FLAT.",
        },
        ("LONG", "SHORT"): {
            "code": "REVERSE_TO_SHORT",
            "label": "EXIT LONG & ENTER SHORT",
            "urgency": "action",
            "tone": "short",
            "summary": "Close LONG and reverse into SHORT (choppy/both mode).",
        },
        ("SHORT", "LONG"): {
            "code": "REVERSE_TO_LONG",
            "label": "EXIT SHORT & ENTER LONG",
            "urgency": "action",
            "tone": "long",
            "summary": "Close SHORT and reverse into LONG (choppy/both mode).",
        },
        ("FLAT", "FLAT"): {
            "code": "STAY_FLAT",
            "label": "STAY FLAT / NO TRADE",
            "urgency": "idle",
            "tone": "flat",
            "summary": "No position; wait for next completed candle.",
        },
    }
    act = dict(mapping[(prev_pos, target)])
    if sl_triggered and prev_pos in ("LONG", "SHORT"):
        act["label"] = f"SL EXIT {prev_pos} → FLAT"
        act["summary"] = f"Hard Stop-Loss breached — close {prev_pos} and move to FLAT."
    elif eod_squared_off and prev_pos in ("LONG", "SHORT"):
        act["label"] = f"EOD EXIT {prev_pos} → FLAT"
    elif overnight_tag and target in ("LONG", "SHORT"):
        act["overnight_tag"] = overnight_tag
    return act


def _normalize_direction(signal_text):
    text = str(signal_text or "").upper().strip()
    if text.startswith("LONG"):
        return "LONG"
    if text.startswith("SHORT"):
        return "SHORT"
    return "FLAT"


def _next_1h_close_info(now_dt=None):
    now_ist = (now_dt or timezone.now()).astimezone(IST)
    today = now_ist.date()
    if now_ist.weekday() < 5:
        for close_t in _NSE_1H_CLOSES:
            candidate = datetime.combine(today, close_t, tzinfo=IST)
            if candidate > now_ist:
                mins = max(1, int((candidate - now_ist).total_seconds() // 60) + 1)
                return {
                    "next_close_ist": candidate.strftime("%Y-%m-%d %H:%M IST"),
                    "minutes_remaining": mins,
                    "market_open": now_ist.time() >= time(9, 15),
                }
    nxt = today + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    candidate = datetime.combine(nxt, _NSE_1H_CLOSES[0], tzinfo=IST)
    return {
        "next_close_ist": candidate.strftime("%Y-%m-%d %H:%M IST"),
        "minutes_remaining": None,
        "market_open": False,
    }


def _extract_symbol_series_context(symbol, timeframe=DEFAULT_TIMEFRAME, window=140):
    """Build full 89-feature matrix + EMA9/ATR series once per symbol with auto expiry rollover."""
    min_candles = DAILY_MIN_CANDLES if timeframe == "1d" else MIN_CANDLES
    fut_datasets = list(
        iter_historical_datasets(
            symbols=[symbol],
            timeframes=[timeframe],
            min_candles=3,
        )
    )
    if not fut_datasets:
        return None

    cur_ds, prev_ds, rollover_info = select_active_contract_dataset(fut_datasets)
    timestamps, candles, stitched_count = build_rollover_warm_series(
        cur_ds, prev_ds, window=window, min_warmup=min_candles
    )
    if len(timestamps) < min(10, min_candles):
        return None

    next_map = _build_next_contract_lookup(fut_datasets, cur_ds)
    next_rows = [next_map.get(ts, (0.0, 0.0, 0.0)) for ts in timestamps]
    fut_pos = _compute_futures_positioning_matrix(candles, next_rows)

    end_cutoff = timestamps[-1] + _TIMEFRAME_DELTAS[timeframe]
    active_exp = parse_expiry_date(cur_ds.expiry_date)
    exp_date = select_active_option_expiry(symbol, active_exp, end_cutoff)
    opt_rows, opt_meta = (
        _load_live_bucketed_options(symbol, exp_date, timeframe, timestamps[0], end_cutoff)
        if exp_date
        else ({}, [])
    )
    step = _infer_strike_step(opt_meta)
    opt_mat = np.vstack(
        [
            _aggregate_timestamp(opt_rows.get(ts, []), float(candles[i, 3]), opt_meta)
            for i, ts in enumerate(timestamps)
        ]
    )
    sr_mat = np.vstack(
        [
            _compute_sr_wall_features(symbol, float(candles[i, 3]), opt_rows.get(ts, []), step)
            for i, ts in enumerate(timestamps)
        ]
    )
    pcr_mat = _compute_pcr_reversal_features(opt_mat)
    tech_mat = compute_technical_and_candle_features(candles, fut_pos[:, 1])
    raw_89 = np.concatenate([candles, fut_pos, opt_mat, pcr_mat, sr_mat, tech_mat], axis=1)

    ema9_series = _compute_ema_series(candles[:, 3], span=9)
    atr14_series = _compute_atr_series(candles, period=14)

    latest_1m = (
        PredictionFutureCandle1m.objects.using("prediction")
        .filter(contract_id=cur_ds.contract_id)
        .order_by("-timestamp")
        .values("close", "timestamp")
        .first()
    )
    live_price = float(latest_1m["close"]) if latest_1m else float(candles[-1, 3])
    live_price_time = latest_1m["timestamp"] if latest_1m else timestamps[-1]

    rollover_info["option_expiry_date"] = exp_date.isoformat() if exp_date else None
    rollover_info["stitched_warmup_bars"] = stitched_count

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "contract_id": cur_ds.contract_id,
        "contract_symbol": cur_ds.contract_symbol,
        "active_expiry_date": active_exp.isoformat() if active_exp else None,
        "rollover_info": rollover_info,
        "stitched_warmup_bars": stitched_count,
        "timestamps": timestamps,
        "candles": candles,
        "raw_89": raw_89,
        "ema9_series": ema9_series,
        "atr14_series": atr14_series,
        "live_price": live_price,
        "live_price_time": live_price_time,
    }


def _slice_context_at_index(series_ctx, bar_idx):
    """Build a single-bar view from a precomputed symbol series context."""
    ts = series_ctx["timestamps"][bar_idx]
    close_px = float(series_ctx["candles"][bar_idx, 3])
    last = series_ctx["raw_89"][bar_idx]
    ema9 = float(series_ctx["ema9_series"][bar_idx])
    atr14 = float(series_ctx["atr14_series"][bar_idx])
    ema9_dist_pct = ((close_px - ema9) / ema9 * 100.0) if ema9 > 0 else 0.0
    atr_pct = (atr14 / close_px * 100.0) if close_px > 0 else 0.0

    buildup_label = (
        "Long Buildup"
        if last[_IDX["fut_fresh_long_buildup"]] > 0.5
        else "Short Buildup"
        if last[_IDX["fut_fresh_short_buildup"]] > 0.5
        else "Short Covering"
        if last[_IDX["fut_fresh_short_covering"]] > 0.5
        else "Long Unwinding"
        if last[_IDX["fut_fresh_long_unwinding"]] > 0.5
        else "Neutral"
    )
    st_dir = float(last[_IDX["supertrend_dir"]])
    ema_trend = float(last[_IDX["ema_trend_dist_pct"]])
    ema_50 = float(last[_IDX["ema_50_dist_pct"]])
    detected_regime = classify_market_regime(st_dir, ema_trend, ema_50, ema9_dist_pct=ema9_dist_pct)

    is_latest = bar_idx == len(series_ctx["timestamps"]) - 1
    return {
        "symbol": series_ctx["symbol"],
        "timeframe": series_ctx["timeframe"],
        "contract_id": series_ctx["contract_id"],
        "contract_symbol": series_ctx["contract_symbol"],
        "active_expiry_date": series_ctx.get("active_expiry_date"),
        "rollover_info": series_ctx.get("rollover_info") or {},
        "candle_time": ts,
        "reference_price": close_px,
        "live_price": series_ctx["live_price"] if is_latest else close_px,
        "live_price_time": series_ctx["live_price_time"] if is_latest else ts,
        "raw_89_slice": series_ctx["raw_89"][: bar_idx + 1],
        "detected_regime": detected_regime,
        "atr_14": round(atr14, 2),
        "atr_pct": round(atr_pct, 3),
        "indicators": {
            "rsi_14": round(50.0 + float(last[_IDX["rsi_14"]]) * 50.0, 2),
            "supertrend_dir": 1 if st_dir > 0 else -1,
            "supertrend": ("UP" if st_dir > 0 else "DOWN") + f" ({last[_IDX['supertrend_dist_pct']]:+.2f}%)",
            "ema9_dist_pct": round(ema9_dist_pct, 3),
            "ema_trend_dist_pct": round(ema_trend, 3),
            "ema_50_dist_pct": round(ema_50, 3),
            "atr_14": round(atr14, 2),
            "atr_pct": round(atr_pct, 3),
            "candle_pattern": (
                "Bullish+Vol"
                if last[_IDX["bullish_candle_pattern_vol"]] > 0.5
                else "Bearish+Vol"
                if last[_IDX["bearish_candle_pattern_vol"]] > 0.5
                else "None"
            ),
            "fut_buildup": buildup_label,
            "pcr_oi_percentile": round(float(last[_IDX["pcr_oi_percentile"]]) * 100.0, 1),
            "option_data_available": bool(last[_IDX["option_data_available"]] > 0.5),
        },
    }


def build_portfolio_obs_vector(prev_state, model_mode):
    """Build exact 5-element portfolio vector matching OptionsAwareV2TradingEnv._observation()."""
    pos_map = {"LONG": 1.0, "SHORT": -1.0, "FLAT": 0.0}
    raw_pos = pos_map[_normalize_direction((prev_state or {}).get("position", "FLAT"))]

    # Keep position strictly in-distribution for single-side specialists
    if model_mode == "long_only" and raw_pos < 0:
        pos_val = 0.0
    elif model_mode == "short_only" and raw_pos > 0:
        pos_val = 0.0
    else:
        pos_val = raw_pos

    equity_ratio = float((prev_state or {}).get("equity_ratio", 1.0))
    drawdown = max(0.0, float((prev_state or {}).get("drawdown", 0.0)))
    bars_held = max(0, int((prev_state or {}).get("bars_held", 0))) if pos_val != 0.0 else 0
    trade_rate = max(0.0, min(1.0, float((prev_state or {}).get("trade_rate", 0.0))))

    return np.asarray(
        [
            pos_val,
            equity_ratio,
            drawdown,
            min(bars_held, 10_000) / 10_000.0,
            trade_rate,
        ],
        dtype=np.float32,
    )


def _infer_single_mode(bar_ctx, mode, prev_state=None):
    """Run one trained v2 policy with real tracked portfolio state."""
    run = select_latest_v2_run(
        bar_ctx["symbol"],
        timeframe=bar_ctx["timeframe"],
        mode=mode,
        feature_set="full",
        position_fraction=DEFAULT_POSITION_FRACTION,
    )
    if run is None:
        return None

    run_metrics = run.metrics or {}
    run_mode = run_metrics.get("mode") or "legacy"
    run_fs = run_metrics.get("feature_set") or "full"
    model, processor = _load_cached_v2_policy(run)
    scaled_89 = processor.transform(bar_ctx["raw_89_slice"])
    if run_fs == "futures_options":
        s_col, e_col = V2_FEATURE_GROUPS["technicals_and_candle_patterns"]
        scaled_89[:, s_col:e_col] = 0.0

    port_vec = build_portfolio_obs_vector(prev_state, run_mode)
    obs = np.concatenate([scaled_89[-1], port_vec]).astype(np.float32)

    action_raw, _ = model.predict(obs, deterministic=True)
    action_int = int(np.asarray(action_raw).item())
    obs_tensor, _ = model.policy.obs_to_tensor(obs.reshape(1, -1))
    with torch.no_grad():
        probs_arr = model.policy.get_distribution(obs_tensor).distribution.probs.cpu().numpy()[0]
    sig_label, probs = _map_action_and_probs(action_int, probs_arr, run_mode)
    return {
        "run": run,
        "run_id": run.run_id,
        "mode": run_mode,
        "feature_set": run_fs,
        "position_fraction": run_metrics.get("position_fraction"),
        "direction": _normalize_direction(sig_label),
        "signal_label": sig_label,
        "probabilities": probs,
        "validation_return_pct": round(
            float((run_metrics.get("validation") or {}).get("portfolio_return_pct") or 0.0), 4
        ),
    }


def route_regime_signal(regime, long_res, short_res, both_res=None, choppy_engine="specialists"):
    """Select raw direction, probabilities, primary run, and explanation by market regime."""
    if regime == "UPTREND":
        if long_res is None:
            return None
        return {
            "direction": long_res["direction"],
            "model_label": "long_only",
            "primary_run": long_res["run"],
            "primary_run_id": long_res["run_id"],
            "probabilities": long_res["probabilities"],
            "confidence_pct": (
                long_res["probabilities"]["long"]
                if long_res["direction"] == "LONG"
                else long_res["probabilities"]["flat"]
            ),
            "decision_reason": "Uptrend (Supertrend+EMA9/21/50 aligned) → 1h long_only specialist.",
        }

    if regime == "DOWNTREND":
        if short_res is None:
            return None
        return {
            "direction": short_res["direction"],
            "model_label": "short_only",
            "primary_run": short_res["run"],
            "primary_run_id": short_res["run_id"],
            "probabilities": short_res["probabilities"],
            "confidence_pct": (
                short_res["probabilities"]["short"]
                if short_res["direction"] == "SHORT"
                else short_res["probabilities"]["flat"]
            ),
            "decision_reason": "Downtrend (Supertrend+EMA9/21/50 aligned) → 1h short_only specialist.",
        }

    if choppy_engine == "both_flat" and both_res is not None:
        d = both_res["direction"]
        conf_key = {"LONG": "long", "SHORT": "short", "FLAT": "flat"}[d]
        return {
            "direction": d,
            "model_label": "both_flat",
            "primary_run": both_res["run"],
            "primary_run_id": both_res["run_id"],
            "probabilities": both_res["probabilities"],
            "confidence_pct": both_res["probabilities"].get(conf_key, 0.0),
            "decision_reason": "Choppy/Neutral → 1h both_flat model.",
        }

    l_dir = long_res["direction"] if long_res else "FLAT"
    s_dir = short_res["direction"] if short_res else "FLAT"
    l_prob = float((long_res or {}).get("probabilities", {}).get("long", 0.0))
    s_prob = float((short_res or {}).get("probabilities", {}).get("short", 0.0))
    f_prob = round(
        (
            float((long_res or {}).get("probabilities", {}).get("flat", 0.0))
            + float((short_res or {}).get("probabilities", {}).get("flat", 0.0))
        )
        / 2.0,
        2,
    )
    combined_probs = {"flat": f_prob, "long": l_prob, "short": s_prob}

    if l_dir == "LONG" and s_dir == "FLAT":
        return {
            "direction": "LONG",
            "model_label": "long+short",
            "primary_run": long_res["run"],
            "primary_run_id": long_res["run_id"],
            "probabilities": combined_probs,
            "confidence_pct": l_prob,
            "decision_reason": "Choppy/Neutral → long_only triggered LONG while short_only stayed FLAT.",
        }
    if s_dir == "SHORT" and l_dir == "FLAT":
        return {
            "direction": "SHORT",
            "model_label": "long+short",
            "primary_run": short_res["run"],
            "primary_run_id": short_res["run_id"],
            "probabilities": combined_probs,
            "confidence_pct": s_prob,
            "decision_reason": "Choppy/Neutral → short_only triggered SHORT while long_only stayed FLAT.",
        }
    if l_dir == "LONG" and s_dir == "SHORT":
        return {
            "direction": "FLAT",
            "model_label": "long+short",
            "primary_run": long_res["run"] if long_res else (short_res["run"] if short_res else None),
            "primary_run_id": long_res["run_id"] if long_res else (short_res["run_id"] if short_res else None),
            "probabilities": combined_probs,
            "confidence_pct": round(100.0 - abs(l_prob - s_prob), 2),
            "decision_reason": "Choppy/Neutral → both specialists conflicted → FLAT for safety.",
        }
    return {
        "direction": "FLAT",
        "model_label": "long+short",
        "primary_run": long_res["run"] if long_res else (short_res["run"] if short_res else None),
        "primary_run_id": long_res["run_id"] if long_res else (short_res["run_id"] if short_res else None),
        "probabilities": combined_probs,
        "confidence_pct": f_prob,
        "decision_reason": "Choppy/Neutral → both specialists stayed FLAT.",
    }


def _get_previous_logged_state(
    symbol,
    timeframe,
    before_ts,
    session_mode=DEFAULT_SESSION_MODE,
    current_contract_symbol=None,
):
    """Return latest logged paper position + portfolio stats strictly before `before_ts`."""
    history = list(
        RLPrediction.objects.using("rl")
        .filter(
            instrument=symbol,
            mode=PAPER_MODE_KEY,
            timeframe=timeframe,
            observed_at__lt=before_ts,
        )
        .select_related("outcome")
        .order_by("observed_at")
    )
    if not history:
        return {
            "position": "FLAT",
            "entry_price": None,
            "entry_time": None,
            "observed_at": None,
            "bars_held": 0,
            "equity_ratio": 1.0,
            "peak_equity_ratio": 1.0,
            "drawdown": 0.0,
            "total_trades": 0,
            "total_bars": 0,
            "trade_rate": 0.0,
        }

    equity_ratio = 1.0
    peak_ratio = 1.0
    total_trades = 0
    prev_dir = "FLAT"
    bars_held = 0

    for row in history:
        d = _normalize_direction(row.direction)
        if d != prev_dir:
            total_trades += 1
            bars_held = 1 if d != "FLAT" else 0
        else:
            bars_held = bars_held + 1 if d != "FLAT" else 0
        prev_dir = d

        outcome = getattr(row, "outcome", None)
        if outcome is not None:
            meta = outcome.metadata or {}
            pnet = float(meta.get("portfolio_net_return_pct", DEFAULT_POSITION_FRACTION * float(outcome.reward or 0.0)))
            equity_ratio = max(0.05, equity_ratio * (1.0 + pnet / 100.0))
            peak_ratio = max(peak_ratio, equity_ratio)

    last = history[-1]
    fv = last.feature_values or {}
    pos = _normalize_direction(last.direction)
    drawdown = max(0.0, 1.0 - equity_ratio / peak_ratio) if peak_ratio > 0 else 0.0
    state = {
        "position": pos,
        "contract_symbol": fv.get("contract_symbol"),
        "entry_price": fv.get("active_entry_price") if pos != "FLAT" else None,
        "entry_time": fv.get("active_entry_time") if pos != "FLAT" else None,
        "observed_at": last.observed_at,
        "bars_held": bars_held,
        "equity_ratio": round(equity_ratio, 6),
        "peak_equity_ratio": round(peak_ratio, 6),
        "drawdown": round(drawdown, 6),
        "total_trades": total_trades,
        "total_bars": len(history),
        "trade_rate": round(total_trades / max(1, len(history)), 6),
    }
    return apply_session_carry_rule(
        symbol,
        state,
        before_ts,
        session_mode=session_mode,
        current_contract_symbol=current_contract_symbol,
    )


def _compute_mtm_pnl_pct(position, entry_price, live_price):
    if position == "FLAT" or not entry_price or entry_price <= 0 or not live_price:
        return None
    raw = (float(live_price) - float(entry_price)) / float(entry_price) * 100.0
    signed = raw if position == "LONG" else -raw
    return round(signed - COST_PER_SIDE_PCT, 4)


def _compute_active_entry(prev_state, direction, reference_price, candle_time):
    if direction == "FLAT":
        return None, None
    if prev_state["position"] == direction and prev_state["entry_price"]:
        return float(prev_state["entry_price"]), prev_state["entry_time"]
    return float(reference_price), candle_time.isoformat()


def _compute_suggested_stop_loss(direction, anchor_price, atr_14):
    if direction == "FLAT" or not anchor_price or not atr_14 or atr_14 <= 0:
        return None
    dist = STOP_LOSS_ATR_MULT * float(atr_14)
    if direction == "LONG":
        return round(max(0.05, float(anchor_price) - dist), 2)
    return round(float(anchor_price) + dist, 2)


def _resolve_effective_regime(policy, symbol_regime, market_regime):
    if policy == "adaptive_brain":
        return "ADAPTIVE"
    if policy == "uptrend":
        return "UPTREND"
    if policy == "downtrend":
        return "DOWNTREND"
    if policy == "choppy":
        return "CHOPPY"
    if policy == "auto_market":
        return market_regime
    return symbol_regime


def _evaluate_bar_decision(
    bar_ctx,
    *,
    market_regime,
    regime_policy,
    choppy_engine,
    session_mode,
    prev_state,
    adaptive_brain=None,
    macro_bias_map=None,
    check_stale_age=False,
):
    """Compute adaptive or regime-routed, portfolio-aware, NSE-guarded decision for one completed bar."""
    effective_regime = _resolve_effective_regime(regime_policy, bar_ctx["detected_regime"], market_regime)
    long_res = _infer_single_mode(bar_ctx, "long_only", prev_state=prev_state)
    short_res = _infer_single_mode(bar_ctx, "short_only", prev_state=prev_state)
    both_res = (
        _infer_single_mode(bar_ctx, "both_flat", prev_state=prev_state)
        if (effective_regime == "CHOPPY" and choppy_engine == "both_flat")
        else None
    )

    adaptive_meta = None
    skip_conf_gates = False
    if regime_policy == "adaptive_brain":
        brain = adaptive_brain if adaptive_brain is not None else load_adaptive_brain(timeframe=bar_ctx["timeframe"])
        sp_dict = {
            "long_only": long_res["direction"] if long_res else None,
            "long_prob": long_res["probabilities"]["long"] if long_res else 50.0,
            "short_only": short_res["direction"] if short_res else None,
            "short_prob": short_res["probabilities"]["short"] if short_res else 50.0,
        }
        m_map = macro_bias_map or {}
        m_bias = float(m_map.get(bar_ctx["symbol"], m_map.get("__MARKET__", 0.0)))
        x_vec = extract_adaptive_feature_vector(
            indicators=bar_ctx["indicators"],
            specialists=sp_dict,
            macro_bias=m_bias,
        )
        hr_str = bar_ctx["candle_time"].astimezone(IST).strftime("%H:%M")
        prob_info = brain.predict_proba(x_vec, symbol=bar_ctx["symbol"], hour_ist=hr_str)
        dec = brain.decide_direction(
            prob_info=prob_info,
            prev_position=prev_state["position"],
            atr_pct=float(bar_ctx["atr_pct"] or 0.5),
        )
        primary_run = (
            long_res["run"]
            if (dec["direction"] == "LONG" and long_res)
            else (short_res["run"] if (dec["direction"] == "SHORT" and short_res) else (long_res["run"] if long_res else (short_res["run"] if short_res else None)))
        )
        if primary_run is None:
            return None
        p_l = prob_info["p_long"]
        p_s = prob_info["p_short"]
        p_f = round(max(0.0, 100.0 - max(p_l, p_s)), 2)
        routed = {
            "direction": dec["direction"],
            "model_label": "adaptive_brain",
            "primary_run": primary_run,
            "primary_run_id": primary_run.run_id,
            "probabilities": {"flat": p_f, "long": p_l, "short": p_s},
            "confidence_pct": dec["confidence_pct"],
            "decision_reason": dec["reason"],
        }
        adaptive_meta = {
            "expected_ev_pct": dec["expected_ev_pct"],
            "kelly_pct": dec["kelly_pct"],
            "p_long_lcb": prob_info["p_long_lcb"],
            "p_short_lcb": prob_info["p_short_lcb"],
            "sym_long_post_pct": prob_info["sym_long_post_pct"],
            "sym_short_post_pct": prob_info["sym_short_post_pct"],
            "uncertainty_sd": prob_info["uncertainty_sd"],
            "top_drivers": prob_info["top_drivers"],
            "macro_bias": m_bias,
        }
        skip_conf_gates = True
    else:
        routed = route_regime_signal(
            effective_regime,
            long_res,
            short_res,
            both_res=both_res,
            choppy_engine=choppy_engine,
        )
        if routed is None:
            return None

    guarded = apply_nse_math_and_session_guards(
        symbol=bar_ctx["symbol"],
        candle_time=bar_ctx["candle_time"],
        timeframe=bar_ctx["timeframe"],
        effective_regime=effective_regime,
        prev_position=prev_state["position"],
        raw_direction=routed["direction"],
        confidence_pct=routed["confidence_pct"],
        atr_pct=bar_ctx["atr_pct"],
        decision_reason=routed["decision_reason"],
        session_mode=session_mode,
        skip_confidence_gates=skip_conf_gates,
        active_expiry_date=bar_ctx.get("active_expiry_date"),
    )
    final_dir = guarded["direction"]
    decision_reason = guarded["decision_reason"]
    guarded_flag = bool(guarded["guarded"])
    sl_triggered = False
    triggered_sl_price = None

    # Hard 1.5xATR Stop-Loss enforcement: NEVER allow mean-reversion HOLD to keep a breached loser open!
    prev_pos = _normalize_direction(prev_state.get("position"))
    prev_entry = float(prev_state["entry_price"]) if prev_state.get("entry_price") else None
    if prev_pos in ("LONG", "SHORT") and prev_entry and final_dir == prev_pos:
        hard_sl = _compute_suggested_stop_loss(prev_pos, prev_entry, bar_ctx["atr_14"])
        ref_px = float(bar_ctx["reference_price"] or 0.0)
        if hard_sl is not None and ref_px > 0:
            breached = (prev_pos == "LONG" and ref_px <= hard_sl) or (
                prev_pos == "SHORT" and ref_px >= hard_sl
            )
            if breached:
                final_dir = "FLAT"
                sl_triggered = True
                guarded_flag = True
                triggered_sl_price = hard_sl
                cmp_op = "≤" if prev_pos == "LONG" else "≥"
                decision_reason = (
                    f"HARD SL HIT: Bar Close ₹{ref_px:.2f} {cmp_op} SL ₹{hard_sl:.2f} "
                    f"(Entry ₹{prev_entry:.2f}) → Forced EXIT {prev_pos} to FLAT. "
                    f"[Overrode: {decision_reason}]"
                )

    # Hard Stale-Candle Safety Guard (live board only): NEVER trigger a fake ENTER/REVERSE alarm
    # when a freshly rolled contract still has stale candles (>5 calendar days old, e.g. Dec 4 on Dec 30)!
    stale_blocked = False
    if check_stale_age and bar_ctx.get("candle_time") is not None:
        candle_ist = bar_ctx["candle_time"].astimezone(IST)
        now_ist = timezone.now().astimezone(IST)
        age_days = (now_ist.date() - candle_ist.date()).days
        if age_days > 5 and final_dir != prev_pos and final_dir in ("LONG", "SHORT"):
            final_dir = prev_pos if prev_pos in ("LONG", "SHORT") else "FLAT"
            guarded_flag = True
            stale_blocked = True
            decision_reason = (
                f"STALE CANDLE BLOCKED: Latest {bar_ctx.get('contract_symbol')} bar "
                f"({candle_ist.strftime('%Y-%m-%d %H:%M IST')}) is {age_days} days old — "
                "blocking new signal until fresh post-rollover candles are synced."
            )

    next_action = determine_next_action(
        prev_state["position"],
        final_dir,
        eod_squared_off=guarded["eod_squared_off"],
        overnight_tag=guarded["overnight_tag"],
        sl_triggered=sl_triggered,
    )
    active_entry_price, active_entry_time = _compute_active_entry(
        prev_state, final_dir, bar_ctx["reference_price"], bar_ctx["candle_time"]
    )
    mtm_pct = _compute_mtm_pnl_pct(final_dir, active_entry_price, bar_ctx["live_price"])
    sl_anchor = active_entry_price if active_entry_price else bar_ctx["reference_price"]
    stop_loss_price = _compute_suggested_stop_loss(final_dir, sl_anchor, bar_ctx["atr_14"])

    return {
        "status": "ok",
        "symbol": bar_ctx["symbol"],
        "contract_symbol": bar_ctx["contract_symbol"],
        "active_expiry_date": bar_ctx.get("active_expiry_date"),
        "rollover_info": bar_ctx.get("rollover_info") or {},
        "candle_time": bar_ctx["candle_time"].isoformat(),
        "candle_time_ist": bar_ctx["candle_time"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
        "reference_price": round(bar_ctx["reference_price"], 2),
        "live_price": round(bar_ctx["live_price"], 2),
        "live_price_time_ist": bar_ctx["live_price_time"].astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
        "detected_regime": bar_ctx["detected_regime"],
        "effective_regime": effective_regime,
        "session_mode": session_mode,
        "model_used": routed["model_label"],
        "primary_run": routed["primary_run"],
        "primary_run_id": routed["primary_run_id"],
        "prev_position": prev_state["position"],
        "raw_signal": guarded["raw_direction"],
        "target_signal": final_dir,
        "guarded": guarded_flag,
        "stale_blocked": stale_blocked,
        "sl_triggered": sl_triggered,
        "triggered_sl_price": triggered_sl_price,
        "eod_squared_off": guarded["eod_squared_off"],
        "overnight_tag": guarded["overnight_tag"],
        "next_action": next_action,
        "active_entry_price": round(active_entry_price, 2) if active_entry_price else None,
        "active_entry_time": active_entry_time,
        "suggested_stop_loss": stop_loss_price,
        "stop_loss_pct": round(STOP_LOSS_ATR_MULT * bar_ctx["atr_pct"], 2) if stop_loss_price else None,
        "atr_14": bar_ctx["atr_14"],
        "atr_pct": bar_ctx["atr_pct"],
        "mtm_pnl_pct": mtm_pct,
        "probabilities": routed["probabilities"],
        "confidence_pct": routed["confidence_pct"],
        "adaptive": adaptive_meta,
        "decision_reason": decision_reason,
        "specialists": {
            "long_only": long_res["direction"] if long_res else None,
            "long_prob": long_res["probabilities"]["long"] if long_res else None,
            "short_only": short_res["direction"] if short_res else None,
            "short_prob": short_res["probabilities"]["short"] if short_res else None,
        },
        "indicators": bar_ctx["indicators"],
    }


def evaluate_pending_paper_outcomes(timeframe=DEFAULT_TIMEFRAME):
    """Evaluate all unevaluated RLPrediction paper rows once the next complete candle closes."""
    pending = list(
        RLPrediction.objects.using("rl")
        .filter(mode=PAPER_MODE_KEY, timeframe=timeframe, outcome__isnull=True)
        .order_by("observed_at")
    )
    evaluated = 0
    for pred in pending:
        fv = pred.feature_values or {}
        contract_symbol = fv.get("contract_symbol")
        if not contract_symbol:
            continue
        next_bar = (
            PredictionAggregateCandle.objects.using("prediction")
            .filter(
                future_contract__symbol=contract_symbol,
                timeframe=timeframe,
                is_complete=True,
                timestamp__gt=pred.observed_at,
            )
            .order_by("timestamp")
            .first()
        )
        if next_bar is None:
            continue

        actual_price = float(next_bar.close)
        ref_price = float(pred.reference_price)
        if ref_price <= 0:
            continue
        actual_ret_pct = (actual_price - ref_price) / ref_price * 100.0
        actual_dir = "UP" if actual_ret_pct > 0.0001 else ("DOWN" if actual_ret_pct < -0.0001 else "FLAT")

        pos_map = {"LONG": 1, "SHORT": -1, "FLAT": 0}
        cur_pos = pos_map[_normalize_direction(pred.direction)]
        prev_pos = pos_map[_normalize_direction(fv.get("prev_position", "FLAT"))]
        turnover = abs(cur_pos - prev_pos)

        gross_ret_pct = cur_pos * actual_ret_pct
        cost_pct = turnover * COST_PER_SIDE_PCT
        net_ret_pct = gross_ret_pct - cost_pct
        portfolio_net_pct = DEFAULT_POSITION_FRACTION * net_ret_pct

        hit = None
        if cur_pos == 1:
            hit = actual_ret_pct > 0.0
        elif cur_pos == -1:
            hit = actual_ret_pct < 0.0

        RLPredictionOutcome.objects.using("rl").update_or_create(
            prediction=pred,
            defaults={
                "actual_price": actual_price,
                "actual_return_pct": round(actual_ret_pct, 6),
                "actual_direction": actual_dir,
                "reward": round(net_ret_pct, 6),
                "penalty": round(cost_pct, 6),
                "evaluated_at": timezone.now(),
                "metadata": {
                    "exit_candle_time": next_bar.timestamp.isoformat(),
                    "contract_symbol": contract_symbol,
                    "regime": fv.get("effective_regime"),
                    "session_mode": fv.get("session_mode", DEFAULT_SESSION_MODE),
                    "next_action": fv.get("next_action_code"),
                    "prev_position": fv.get("prev_position", "FLAT"),
                    "turnover": turnover,
                    "gross_trade_return_pct": round(gross_ret_pct, 6),
                    "cost_pct": round(cost_pct, 6),
                    "net_trade_return_pct": round(net_ret_pct, 6),
                    "portfolio_net_return_pct": round(portfolio_net_pct, 6),
                    "position_fraction": DEFAULT_POSITION_FRACTION,
                    "hit": hit,
                },
            },
        )
        evaluated += 1
    return evaluated


def build_paper_trading_board(
    timeframe=DEFAULT_TIMEFRAME,
    regime_policy=DEFAULT_REGIME_POLICY,
    choppy_engine="specialists",
    session_mode=DEFAULT_SESSION_MODE,
    symbols=None,
):
    """Compute live adaptive/regime-routed signals, NEXT ACTIONs, SL guides, rollover, and brain diagnostics."""
    if regime_policy not in REGIME_POLICIES:
        raise ValueError(f"Unsupported regime_policy: {regime_policy}")
    if choppy_engine not in CHOPPY_ENGINES:
        raise ValueError(f"Unsupported choppy_engine: {choppy_engine}")
    if session_mode not in SESSION_MODES:
        raise ValueError(f"Unsupported session_mode: {session_mode}")

    target_symbols = list(symbols) if symbols else list(SUPPORTED_SYMBOLS)
    series_map = {sym: _extract_symbol_series_context(sym, timeframe=timeframe) for sym in target_symbols}

    bn_series = series_map.get("BANKNIFTY")
    if bn_series is None and regime_policy == "auto_market":
        bn_series = _extract_symbol_series_context("BANKNIFTY", timeframe=timeframe)
    bn_latest = _slice_context_at_index(bn_series, len(bn_series["timestamps"]) - 1) if bn_series else None
    market_regime = bn_latest["detected_regime"] if bn_latest else "CHOPPY"

    adaptive_brain = load_adaptive_brain(timeframe=timeframe) if regime_policy == "adaptive_brain" else None
    macro_bias_map = _get_nse_macro_bias_map() if regime_policy == "adaptive_brain" else {}

    rows = []
    action_counts = defaultdict(int)
    regime_counts = defaultdict(int)

    for sym in target_symbols:
        s_ctx = series_map.get(sym)
        if s_ctx is None:
            rows.append({"symbol": sym, "status": "unavailable", "message": "Insufficient candles."})
            continue

        bar_ctx = _slice_context_at_index(s_ctx, len(s_ctx["timestamps"]) - 1)
        prev_state = _get_previous_logged_state(
            sym,
            timeframe,
            bar_ctx["candle_time"],
            session_mode=session_mode,
            current_contract_symbol=bar_ctx["contract_symbol"],
        )
        decision = _evaluate_bar_decision(
            bar_ctx,
            market_regime=market_regime,
            regime_policy=regime_policy,
            choppy_engine=choppy_engine,
            session_mode=session_mode,
            prev_state=prev_state,
            adaptive_brain=adaptive_brain,
            macro_bias_map=macro_bias_map,
            check_stale_age=True,
        )
        if decision is None:
            rows.append({"symbol": sym, "status": "unavailable", "message": "Trained v2 model missing."})
            continue

        already_logged = RLPrediction.objects.using("rl").filter(
            instrument=sym,
            mode=PAPER_MODE_KEY,
            timeframe=timeframe,
            observed_at=bar_ctx["candle_time"],
        ).exists()
        decision.pop("primary_run", None)
        decision["logged_for_candle"] = already_logged

        action_counts[decision["next_action"]["code"]] += 1
        regime_counts[decision["effective_regime"]] += 1
        rows.append(decision)

    urgency_rank = {"action": 0, "hold": 1, "idle": 2}
    rows.sort(
        key=lambda r: (
            urgency_rank.get((r.get("next_action") or {}).get("urgency", "idle"), 3),
            0 if r.get("symbol") == "BANKNIFTY" else 1,
            r.get("symbol", ""),
        )
    )

    bn_rollover = (bn_series.get("rollover_info") if bn_series else None) or (
        next((r.get("rollover_info") for r in rows if r.get("rollover_info")), {})
    )

    return {
        "status": "ok",
        "paper_only": True,
        "timeframe": timeframe,
        "regime_policy": regime_policy,
        "choppy_engine": choppy_engine,
        "session_mode": session_mode,
        "market_regime": market_regime,
        "expiry_rollover": bn_rollover,
        "math_guards": {
            "entry_min_confidence_pct": ENTRY_MIN_CONFIDENCE_PCT,
            "reverse_min_confidence_pct": REVERSE_MIN_CONFIDENCE_PCT,
            "choppy_min_atr_pct": CHOPPY_MIN_ATR_PCT,
            "stop_loss_atr_mult": STOP_LOSS_ATR_MULT,
            "cost_per_side_pct": COST_PER_SIDE_PCT,
        },
        "generated_at_ist": timezone.now().astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "next_close": _next_1h_close_info(),
        "data_freshness": _get_data_freshness(timeframe),
        "counts": {
            "total_symbols": len(rows),
            "regimes": dict(regime_counts),
            "actions": dict(action_counts),
            "actionable_now": sum(
                1 for r in rows if (r.get("next_action") or {}).get("urgency") == "action"
            ),
            "active_long": sum(1 for r in rows if r.get("target_signal") == "LONG"),
            "active_short": sum(1 for r in rows if r.get("target_signal") == "SHORT"),
            "flat": sum(1 for r in rows if r.get("target_signal") == "FLAT"),
            "guarded_blocked": sum(1 for r in rows if r.get("guarded")),
        },
        "rows": rows,
        "accuracy": get_paper_accuracy_summary(timeframe=timeframe),
        "brain": get_adaptive_brain_diagnostics(timeframe=timeframe),
    }


def sync_paper_trading_signals(
    timeframe=DEFAULT_TIMEFRAME,
    regime_policy=DEFAULT_REGIME_POLICY,
    choppy_engine="specialists",
    session_mode=DEFAULT_SESSION_MODE,
    symbols=None,
    apply=True,
    max_backfill_bars=MAX_BACKFILL_BARS,
):
    """Chronologically log latest & missed completed candles, evaluate outcomes, and auto-retrain brain."""
    if regime_policy not in REGIME_POLICIES:
        raise ValueError(f"Unsupported regime_policy: {regime_policy}")
    if choppy_engine not in CHOPPY_ENGINES:
        raise ValueError(f"Unsupported choppy_engine: {choppy_engine}")
    if session_mode not in SESSION_MODES:
        raise ValueError(f"Unsupported session_mode: {session_mode}")

    target_symbols = list(symbols) if symbols else list(SUPPORTED_SYMBOLS)
    series_map = {sym: _extract_symbol_series_context(sym, timeframe=timeframe) for sym in target_symbols}

    bn_series = series_map.get("BANKNIFTY")
    if bn_series is None and regime_policy == "auto_market":
        bn_series = _extract_symbol_series_context("BANKNIFTY", timeframe=timeframe)
    bn_regime_by_ts = {}
    if bn_series is not None:
        for i, ts in enumerate(bn_series["timestamps"]):
            bn_regime_by_ts[ts] = _slice_context_at_index(bn_series, i)["detected_regime"]

    adaptive_brain = load_adaptive_brain(timeframe=timeframe) if regime_policy == "adaptive_brain" else None
    macro_bias_map = _get_nse_macro_bias_map() if regime_policy == "adaptive_brain" else {}

    created = 0
    backfilled = 0
    skipped = 0
    delta = _TIMEFRAME_DELTAS[timeframe]

    for sym in target_symbols:
        s_ctx = series_map.get(sym)
        if s_ctx is None:
            continue
        timestamps = s_ctx["timestamps"]
        stitched_warmup = int(s_ctx.get("stitched_warmup_bars") or 0)
        last_logged_ts = (
            RLPrediction.objects.using("rl")
            .filter(instrument=sym, mode=PAPER_MODE_KEY, timeframe=timeframe)
            .aggregate(Max("observed_at"))["observed_at__max"]
        )
        if last_logged_ts is None:
            candidate_indices = [len(timestamps) - 1]
        else:
            candidate_indices = [
                i for i, ts in enumerate(timestamps) if i >= stitched_warmup and ts > last_logged_ts
            ]
            if len(candidate_indices) > max_backfill_bars:
                candidate_indices = candidate_indices[-max_backfill_bars:]

        if not candidate_indices:
            skipped += 1
            continue

        latest_idx = len(timestamps) - 1
        for bar_idx in candidate_indices:
            bar_ctx = _slice_context_at_index(s_ctx, bar_idx)
            obs_dt = bar_ctx["candle_time"]
            if RLPrediction.objects.using("rl").filter(
                instrument=sym, mode=PAPER_MODE_KEY, timeframe=timeframe, observed_at=obs_dt
            ).exists():
                skipped += 1
                continue

            market_regime = bn_regime_by_ts.get(obs_dt, "CHOPPY")
            prev_state = _get_previous_logged_state(
                sym,
                timeframe,
                obs_dt,
                session_mode=session_mode,
                current_contract_symbol=bar_ctx["contract_symbol"],
            )
            decision = _evaluate_bar_decision(
                bar_ctx,
                market_regime=market_regime,
                regime_policy=regime_policy,
                choppy_engine=choppy_engine,
                session_mode=session_mode,
                prev_state=prev_state,
                adaptive_brain=adaptive_brain,
                macro_bias_map=macro_bias_map,
            )
            if decision is None:
                continue

            if apply:
                probs = decision["probabilities"]
                dir_score = round(float(probs.get("long", 0.0)) - float(probs.get("short", 0.0)), 4)
                RLPrediction.objects.using("rl").create(
                    instrument=sym,
                    mode=PAPER_MODE_KEY,
                    timeframe=timeframe,
                    observed_at=obs_dt,
                    target_at=obs_dt + delta,
                    reference_price=float(decision["reference_price"]),
                    directional_score=dir_score,
                    direction=decision["target_signal"],
                    probabilities=probs,
                    feature_values={
                        "contract_symbol": decision["contract_symbol"],
                        "active_expiry_date": decision.get("active_expiry_date"),
                        "detected_regime": decision["detected_regime"],
                        "effective_regime": decision["effective_regime"],
                        "regime_policy": regime_policy,
                        "choppy_engine": choppy_engine,
                        "session_mode": session_mode,
                        "model_used": decision["model_used"],
                        "prev_position": decision["prev_position"],
                        "raw_signal": decision["raw_signal"],
                        "guarded": decision["guarded"],
                        "eod_squared_off": decision["eod_squared_off"],
                        "overnight_tag": decision["overnight_tag"],
                        "next_action_code": decision["next_action"]["code"],
                        "next_action_label": decision["next_action"]["label"],
                        "active_entry_price": decision["active_entry_price"],
                        "active_entry_time": decision["active_entry_time"],
                        "suggested_stop_loss": decision["suggested_stop_loss"],
                        "atr_14": decision["atr_14"],
                        "atr_pct": decision["atr_pct"],
                        "adaptive": decision.get("adaptive"),
                        "specialists": decision["specialists"],
                        "indicators": decision["indicators"],
                        "decision_reason": decision["decision_reason"],
                        "backfilled_after_gap": bar_idx < latest_idx,
                    },
                    model_version=f"v2:{decision['model_used']}:full",
                    training_run=decision["primary_run"],
                )
            created += 1
            if bar_idx < latest_idx:
                backfilled += 1

    evaluated = evaluate_pending_paper_outcomes(timeframe=timeframe) if apply else 0
    brain_retrained = False
    if apply and evaluated > 0:
        try:
            run_causal_walkforward_and_train(timeframe=timeframe, save=True)
            brain_retrained = True
        except Exception:
            brain_retrained = False

    return {
        "status": "ok",
        "applied": bool(apply),
        "timeframe": timeframe,
        "regime_policy": regime_policy,
        "choppy_engine": choppy_engine,
        "session_mode": session_mode,
        "signals_logged": created,
        "signals_backfilled": backfilled,
        "signals_already_logged": skipped,
        "outcomes_evaluated": evaluated,
        "brain_retrained": brain_retrained,
    }


def export_paper_trades_csv(timeframe=DEFAULT_TIMEFRAME):
    """Export all logged RLPrediction + RLPredictionOutcome rows to CSV text for offline analysis."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "candle_time_ist",
            "symbol",
            "contract_symbol",
            "session_mode",
            "effective_regime",
            "model_used",
            "prev_position",
            "next_action",
            "direction",
            "raw_signal",
            "guarded",
            "confidence_pct",
            "reference_price",
            "suggested_stop_loss",
            "atr_pct",
            "exit_candle_time_ist",
            "actual_price",
            "actual_return_pct",
            "gross_return_pct",
            "cost_pct",
            "net_return_pct",
            "portfolio_net_pct",
            "hit",
            "decision_reason",
        ]
    )
    preds = (
        RLPrediction.objects.using("rl")
        .filter(mode=PAPER_MODE_KEY, timeframe=timeframe)
        .select_related("outcome")
        .order_by("observed_at", "instrument")
    )
    for pred in preds:
        fv = pred.feature_values or {}
        probs = pred.probabilities or {}
        conf = (
            probs.get("long")
            if pred.direction == "LONG"
            else (probs.get("short") if pred.direction == "SHORT" else probs.get("flat"))
        )
        outcome = getattr(pred, "outcome", None)
        meta = (outcome.metadata or {}) if outcome else {}
        exit_ts_raw = meta.get("exit_candle_time")
        exit_ist = (
            datetime.fromisoformat(exit_ts_raw).astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
            if exit_ts_raw
            else ""
        )
        writer.writerow(
            [
                pred.observed_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                pred.instrument,
                fv.get("contract_symbol", ""),
                fv.get("session_mode", ""),
                fv.get("effective_regime", ""),
                fv.get("model_used", pred.model_version),
                fv.get("prev_position", ""),
                fv.get("next_action_label", ""),
                pred.direction,
                fv.get("raw_signal", pred.direction),
                fv.get("guarded", False),
                conf if conf is not None else "",
                round(float(pred.reference_price), 2),
                fv.get("suggested_stop_loss", ""),
                fv.get("atr_pct", ""),
                exit_ist,
                round(float(outcome.actual_price), 2) if outcome else "",
                round(float(outcome.actual_return_pct), 4) if outcome else "",
                round(float(meta.get("gross_trade_return_pct", 0.0)), 4) if outcome else "",
                round(float(outcome.penalty or 0.0), 4) if outcome else "",
                round(float(outcome.reward or 0.0), 4) if outcome else "",
                round(float(meta.get("portfolio_net_return_pct", 0.0)), 4) if outcome else "",
                meta.get("hit", "") if outcome else "",
                fv.get("decision_reason", ""),
            ]
        )
    return buf.getvalue()


def _get_data_freshness(timeframe=DEFAULT_TIMEFRAME):
    fut_1m = PredictionFutureCandle1m.objects.using("prediction").aggregate(Max("timestamp"))["timestamp__max"]
    fut_tf = (
        PredictionAggregateCandle.objects.using("prediction")
        .filter(timeframe=timeframe, future_contract__isnull=False, is_complete=True)
        .aggregate(Max("timestamp"))["timestamp__max"]
    )
    opt_max = OptionChainSnapshot.objects.using("options").aggregate(Max("observed_at"))["observed_at__max"]

    def _fmt(dt):
        return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M IST") if dt else "N/A"

    return {
        "futures_1m_latest": _fmt(fut_1m),
        "futures_completed_candle": _fmt(fut_tf),
        "options_snapshot_latest": _fmt(opt_max),
    }


def get_paper_accuracy_summary(timeframe=DEFAULT_TIMEFRAME, recent_limit=36):
    """Aggregate overall, daily, per-symbol, and recent paper-trading accuracy from isoquant_rl."""
    preds = list(
        RLPrediction.objects.using("rl")
        .filter(mode=PAPER_MODE_KEY, timeframe=timeframe)
        .select_related("outcome")
        .order_by("-observed_at")
    )

    total_logged = len(preds)
    evaluated_count = 0
    active_evaluated = 0
    active_hits = 0
    total_gross_pct = 0.0
    total_net_pct = 0.0
    total_cost_pct = 0.0
    total_portfolio_net_pct = 0.0

    by_day = defaultdict(
        lambda: {
            "date": "",
            "logged": 0,
            "evaluated": 0,
            "active_trades": 0,
            "hits": 0,
            "gross_pct": 0.0,
            "cost_pct": 0.0,
            "net_pct": 0.0,
            "portfolio_net_pct": 0.0,
        }
    )
    by_symbol = defaultdict(
        lambda: {
            "symbol": "",
            "logged": 0,
            "evaluated": 0,
            "active_trades": 0,
            "hits": 0,
            "net_pct": 0.0,
            "portfolio_net_pct": 0.0,
        }
    )
    recent_rows = []

    for pred in preds:
        day_key = pred.observed_at.astimezone(IST).strftime("%Y-%m-%d")
        d_slot = by_day[day_key]
        d_slot["date"] = day_key
        d_slot["logged"] += 1

        s_slot = by_symbol[pred.instrument]
        s_slot["symbol"] = pred.instrument
        s_slot["logged"] += 1

        fv = pred.feature_values or {}
        outcome = getattr(pred, "outcome", None)
        out_info = None
        if outcome is not None:
            meta = outcome.metadata or {}
            gross = float(meta.get("gross_trade_return_pct", 0.0))
            cost = float(outcome.penalty or 0.0)
            net = float(outcome.reward or 0.0)
            pnet = float(meta.get("portfolio_net_return_pct", DEFAULT_POSITION_FRACTION * net))
            hit = meta.get("hit")

            evaluated_count += 1
            total_gross_pct += gross
            total_cost_pct += cost
            total_net_pct += net
            total_portfolio_net_pct += pnet

            d_slot["evaluated"] += 1
            d_slot["gross_pct"] += gross
            d_slot["cost_pct"] += cost
            d_slot["net_pct"] += net
            d_slot["portfolio_net_pct"] += pnet

            s_slot["evaluated"] += 1
            s_slot["net_pct"] += net
            s_slot["portfolio_net_pct"] += pnet

            if pred.direction in ("LONG", "SHORT"):
                active_evaluated += 1
                d_slot["active_trades"] += 1
                s_slot["active_trades"] += 1
                if hit:
                    active_hits += 1
                    d_slot["hits"] += 1
                    s_slot["hits"] += 1

            out_info = {
                "actual_price": round(float(outcome.actual_price), 2),
                "actual_return_pct": round(float(outcome.actual_return_pct), 4),
                "net_return_pct": round(net, 4),
                "cost_pct": round(cost, 4),
                "hit": hit,
            }

        if len(recent_rows) < recent_limit:
            recent_rows.append(
                {
                    "observed_at_ist": pred.observed_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                    "symbol": pred.instrument,
                    "regime": fv.get("effective_regime") or "N/A",
                    "model_used": fv.get("model_used") or pred.model_version,
                    "next_action": fv.get("next_action_label") or pred.direction,
                    "direction": pred.direction,
                    "reference_price": round(float(pred.reference_price), 2),
                    "suggested_stop_loss": fv.get("suggested_stop_loss"),
                    "outcome": out_info,
                }
            )

    daily_list = []
    for day_key in sorted(by_day.keys(), reverse=True):
        d = by_day[day_key]
        hit_rate = round(d["hits"] / d["active_trades"] * 100.0, 1) if d["active_trades"] else None
        daily_list.append(
            {
                "date": d["date"],
                "logged": d["logged"],
                "evaluated": d["evaluated"],
                "active_trades": d["active_trades"],
                "hits": d["hits"],
                "hit_rate_pct": hit_rate,
                "gross_pct": round(d["gross_pct"], 4),
                "cost_pct": round(d["cost_pct"], 4),
                "net_pct": round(d["net_pct"], 4),
                "portfolio_net_pct": round(d["portfolio_net_pct"], 4),
            }
        )

    symbol_list = []
    for sym in sorted(by_symbol.keys()):
        s = by_symbol[sym]
        hit_rate = round(s["hits"] / s["active_trades"] * 100.0, 1) if s["active_trades"] else None
        symbol_list.append(
            {
                "symbol": s["symbol"],
                "logged": s["logged"],
                "evaluated": s["evaluated"],
                "active_trades": s["active_trades"],
                "hits": s["hits"],
                "hit_rate_pct": hit_rate,
                "net_pct": round(s["net_pct"], 4),
                "portfolio_net_pct": round(s["portfolio_net_pct"], 4),
            }
        )

    return {
        "overall": {
            "total_logged": total_logged,
            "evaluated": evaluated_count,
            "pending": total_logged - evaluated_count,
            "active_evaluated": active_evaluated,
            "active_hits": active_hits,
            "hit_rate_pct": round(active_hits / active_evaluated * 100.0, 1) if active_evaluated else None,
            "gross_return_pct": round(total_gross_pct, 4),
            "total_cost_pct": round(total_cost_pct, 4),
            "net_return_pct": round(total_net_pct, 4),
            "portfolio_net_return_pct": round(total_portfolio_net_pct, 4),
        },
        "daily": daily_list,
        "by_symbol": symbol_list,
        "recent": recent_rows,
    }
