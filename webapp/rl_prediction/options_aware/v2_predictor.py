"""Read-only live paper-signal inference for trained options-aware PPO v2 models."""

from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from django.utils import timezone
from stable_baselines3 import PPO

from options_store.models import OptionChainSnapshot
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.historical_dataset import MIN_CANDLES, iter_historical_datasets
from rl_prediction.data.options_aware_dataset import (
    _aggregate_timestamp,
    _as_float,
    _classify_buildup,
    _safe_pct_change,
)
from rl_prediction.data.options_aware_v2_dataset import (
    DAILY_MIN_CANDLES,
    SUPPORTED_TIMEFRAMES,
    V2_FEATURE_GROUPS,
    V2_FEATURE_NAMES,
    _build_next_contract_lookup,
    _compute_futures_positioning_matrix,
    _compute_pcr_reversal_features,
    _compute_sr_wall_features,
    _infer_strike_step,
    option_bucket_timestamp,
)
from rl_prediction.models import RLTrainingRun
from rl_prediction.options_aware.indicators import compute_technical_and_candle_features
from rl_prediction.options_aware.v2_environment import TRADING_MODES
from rl_prediction.options_aware.v2_feature_processor import OptionsAwareV2FeatureProcessor

IST = ZoneInfo("Asia/Kolkata")
NSE_EXPIRY_CLOSE_TIME = time(15, 30)
_MODEL_CACHE = {}
_TIMEFRAME_DELTAS = {
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "1d": timedelta(days=1),
}


def parse_expiry_date(val) -> date | None:
    """Safely parse a contract expiry_date (date, datetime, or YYYY-MM-DD str)."""
    if val is None:
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    try:
        return date.fromisoformat(str(val)[:10])
    except ValueError:
        return None


def select_active_contract_dataset(fut_datasets, now_dt=None):
    """Select the active near-month futures contract with automatic post-expiry rollover.

    Rules (NSE F&O IST):
      - A contract is unexpired if `expiry_date > today_ist`, OR
        `expiry_date == today_ist and now_ist < 15:30 IST`.
      - Among unexpired contracts, ALWAYS pick the NEAREST expiry (so current month is
        traded until it expires; once current month expires, next month is auto-selected!).
      - Also returns the immediately preceding contract (`prev_ds`) for seamless indicator
        warmup stitching on Day 1 right after rollover, plus rich expiry/rollover metadata.
    """
    if not fut_datasets:
        return None, None, {}

    now_ist = (now_dt or timezone.now()).astimezone(IST)
    today = now_ist.date()
    post_expiry_close = now_ist.time() >= NSE_EXPIRY_CLOSE_TIME

    dated = []
    for ds in fut_datasets:
        exp = parse_expiry_date(getattr(ds, "expiry_date", None))
        dated.append((exp or date.min, ds))
    dated.sort(key=lambda pair: pair[0])

    unexpired = [
        (exp, ds)
        for exp, ds in dated
        if exp > today or (exp == today and not post_expiry_close)
    ]

    if unexpired:
        cur_exp, cur_ds = unexpired[0]
        next_exp_ds = unexpired[1][1] if len(unexpired) > 1 else None
        rolled_from_expired = any(exp < cur_exp for exp, _ in dated)
    else:
        cur_exp, cur_ds = max(dated, key=lambda pair: (pair[1].timestamps[-1], pair[0]))
        next_exp_ds = None
        rolled_from_expired = False

    prev_candidates = [ds for exp, ds in dated if exp < cur_exp]
    prev_ds = prev_candidates[-1] if prev_candidates else None
    dte = (cur_exp - today).days if cur_exp > date.min else None

    rollover_info = {
        "active_contract": cur_ds.contract_symbol,
        "active_expiry_date": cur_exp.isoformat() if cur_exp > date.min else None,
        "days_to_expiry": dte,
        "is_expiry_day": bool(cur_exp == today),
        "next_contract": next_exp_ds.contract_symbol if next_exp_ds is not None else None,
        "next_expiry_date": (
            parse_expiry_date(next_exp_ds.expiry_date).isoformat()
            if next_exp_ds is not None and parse_expiry_date(next_exp_ds.expiry_date)
            else None
        ),
        "rolled_from_contract": prev_ds.contract_symbol if (rolled_from_expired and prev_ds is not None) else None,
        "auto_rollover_enabled": True,
    }
    return cur_ds, prev_ds, rollover_info


def build_rollover_warm_series(cur_ds, prev_ds, window=140, min_warmup=60):
    """Return (timestamps, candles, stitched_warmup_count) preserving full EMA50/ATR warmup on rollover Day 1."""
    cur_ts = list(cur_ds.timestamps[-window:])
    cur_candles = np.asarray(cur_ds.candles[-window:], dtype=np.float64)
    if len(cur_ts) >= min_warmup or prev_ds is None or len(prev_ds.timestamps) == 0:
        return cur_ts, cur_candles, 0

    first_cur_ts = cur_ts[0]
    prev_ts_all = list(prev_ds.timestamps)
    prev_c_all = np.asarray(prev_ds.candles, dtype=np.float64)
    keep_idx = [i for i, t in enumerate(prev_ts_all) if t < first_cur_ts]
    if not keep_idx:
        return cur_ts, cur_candles, 0

    need = min(len(keep_idx), max(0, window - len(cur_ts)))
    if need <= 0:
        return cur_ts, cur_candles, 0

    sel = keep_idx[-need:]
    warm_ts = [prev_ts_all[i] for i in sel]
    warm_c = prev_c_all[sel].copy()

    # Back-adjust prior contract OHLC by rollover basis ratio so EMA/RSI/Supertrend have no artificial gap
    prev_last_close = float(warm_c[-1, 3])
    cur_first_open = float(cur_candles[0, 0])
    if prev_last_close > 0 and cur_first_open > 0:
        ratio = cur_first_open / prev_last_close
        warm_c[:, :4] *= ratio

    stitched_ts = warm_ts + cur_ts
    stitched_c = np.vstack([warm_c, cur_candles])
    return stitched_ts, stitched_c, len(warm_ts)


def select_active_option_expiry(symbol, active_expiry_date, end_cutoff, now_dt=None):
    """Select the active options chain expiry matching or following the active futures contract."""
    now_ist = (now_dt or timezone.now()).astimezone(IST)
    today = now_ist.date()
    post_expiry_close = now_ist.time() >= NSE_EXPIRY_CLOSE_TIME
    min_valid_date = (today + timedelta(days=1)) if post_expiry_close else today
    target_min = max(min_valid_date, active_expiry_date) if active_expiry_date else min_valid_date

    exp_date = (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=symbol,
            observed_at__lt=end_cutoff,
            expiry_date__gte=target_min,
        )
        .order_by("expiry_date")
        .values_list("expiry_date", flat=True)
        .first()
    )
    if exp_date is not None:
        return exp_date
    # Fallback: nearest available unexpired option expiry
    return (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=symbol,
            observed_at__lt=end_cutoff,
            expiry_date__gte=min_valid_date,
        )
        .order_by("expiry_date")
        .values_list("expiry_date", flat=True)
        .first()
    )


def select_latest_v2_run(
    symbol,
    timeframe="1h",
    mode="long_only",
    feature_set="full",
    position_fraction=0.25,
):
    """Return latest completed per-symbol PPO_OPTIONS_AWARE_V2 run for selection.

    Preference order (newest started_at within each tier):
      1. Matching mode, feature_set (missing treated as 'full'), and position_fraction
      2. Matching mode and feature_set
      3. Matching mode
      4. Latest non-pooled completed run for (symbol, timeframe)
    """
    qs = RLTrainingRun.objects.using("rl").filter(
        algorithm="PPO_OPTIONS_AWARE_V2",
        status="COMPLETED",
        metrics__symbol=symbol,
        metrics__timeframe=timeframe,
    ).order_by("-started_at")
    best_mode_fs = None
    best_mode = None
    fallback = None
    for run in qs:
        m = run.metrics or {}
        if m.get("pooled"):
            continue
        if fallback is None:
            fallback = run
        run_mode = m.get("mode") or "legacy"
        if run_mode != mode:
            continue
        if best_mode is None:
            best_mode = run
        run_fs = m.get("feature_set") or "full"
        if feature_set is not None and run_fs != feature_set:
            continue
        if best_mode_fs is None:
            best_mode_fs = run
        run_pf = m.get("position_fraction")
        if position_fraction is None or (
            run_pf is not None and abs(float(run_pf) - float(position_fraction)) < 1e-9
        ):
            return run
    return best_mode_fs or best_mode or fallback


def _load_cached_v2_policy(run):
    artifact = Path(run.artifact_path)
    if not artifact.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact}")
    proc_path = artifact.parent / "feature_processor.json"
    if not proc_path.exists():
        raise FileNotFoundError(f"Feature processor not found: {proc_path}")
    cached = _MODEL_CACHE.get(run.run_id)
    if cached is not None:
        return cached
    processor = OptionsAwareV2FeatureProcessor.from_state(json.loads(proc_path.read_text(encoding="utf-8")))
    model = PPO.load(str(artifact), device="cpu")
    _MODEL_CACHE[run.run_id] = (model, processor)
    return model, processor


def _load_live_bucketed_options(symbol, expiry_date, timeframe, start_ts, end_cutoff):
    qs = (
        OptionChainSnapshot.objects.using("options")
        .filter(
            underlying_symbol=symbol,
            expiry_date=expiry_date,
            observed_at__gte=start_ts,
            observed_at__lt=end_cutoff,
        )
        .order_by("observed_at", "strike_price", "option_type")
    )
    by_bucket_obs = {}
    prev_px, prev_oi = {}, {}
    contracts_seen = set()

    for row in qs.iterator(chunk_size=5000):
        px = _as_float(row.last_price)
        oi = _as_float(row.open_interest)
        key = row.option_symbol or f"{row.strike_price}_{row.option_type}"
        prem_chg = _safe_pct_change(px, prev_px.get(key))
        oi_chg = _safe_pct_change(oi, prev_oi.get(key))
        if np.isfinite(px) and px > 0:
            prev_px[key] = px
        if np.isfinite(oi) and oi >= 0:
            prev_oi[key] = oi

        strike = float(row.strike_price)
        contracts_seen.add((strike, row.option_type))
        b_ts = option_bucket_timestamp(row.observed_at, timeframe)
        slot = by_bucket_obs.setdefault(b_ts, {})
        slot.setdefault(row.observed_at, []).append({
            "contract_id": key,
            "strike": strike,
            "type": row.option_type,
            "close": px,
            "volume": _as_float(row.volume),
            "oi": oi,
            "premium_change": prem_chg,
            "oi_change": oi_chg,
            "iv": _as_float(row.implied_volatility),
            "delta": _as_float(row.delta),
            "gamma": _as_float(row.gamma),
            "theta": _as_float(row.theta),
            "vega": _as_float(row.vega),
            "buildup": _classify_buildup(prem_chg, oi_chg),
        })

    bucketed = {}
    for b_ts, obs_map in by_bucket_obs.items():
        latest_obs = max(obs_map)
        bucketed[b_ts] = obs_map[latest_obs]
    meta = [{"strike": s, "type": t} for s, t in sorted(contracts_seen)]
    return bucketed, meta


def _map_action_and_probs(action_int, probs_arr, mode):
    if mode == "long_only":
        sig = "LONG" if action_int == 1 else "FLAT / NEUTRAL"
        probs = {"flat": float(probs_arr[0]), "long": float(probs_arr[1]), "short": 0.0}
    elif mode == "short_only":
        sig = "SHORT" if action_int == 1 else "FLAT / NEUTRAL"
        probs = {"flat": float(probs_arr[0]), "long": 0.0, "short": float(probs_arr[1])}
    elif mode == "both_flat":
        sig = {0: "FLAT / NEUTRAL", 1: "LONG", 2: "SHORT"}[action_int]
        probs = {"flat": float(probs_arr[0]), "long": float(probs_arr[1]), "short": float(probs_arr[2])}
    else:
        sig = {0: "HOLD / NEUTRAL", 1: "LONG", 2: "SHORT"}[action_int]
        probs = {"hold": float(probs_arr[0]), "long": float(probs_arr[1]), "short": float(probs_arr[2])}
    return sig, {k: round(v * 100.0, 2) for k, v in probs.items()}


def predict_live_v2_signal(
    symbol,
    timeframe="1h",
    mode="long_only",
    window=120,
    feature_set="full",
    position_fraction=0.25,
):
    """Run read-only v2 paper-trading inference on latest completed candles."""
    symbol = str(symbol).upper().strip()
    timeframe = str(timeframe).strip()
    mode = str(mode).strip()
    if symbol not in SUPPORTED_SYMBOLS or timeframe not in SUPPORTED_TIMEFRAMES or mode not in TRADING_MODES:
        raise ValueError("Invalid symbol, timeframe, or mode.")

    run = select_latest_v2_run(
        symbol,
        timeframe=timeframe,
        mode=mode,
        feature_set=feature_set,
        position_fraction=position_fraction,
    )
    if run is None:
        return {"status": "unavailable", "message": f"No trained v2 model for {symbol} ({timeframe})."}

    run_metrics = run.metrics or {}
    run_mode = run_metrics.get("mode") or "legacy"
    run_feature_set = run_metrics.get("feature_set") or "full"
    run_position_fraction = run_metrics.get("position_fraction")
    model, processor = _load_cached_v2_policy(run)

    min_candles = DAILY_MIN_CANDLES if timeframe == "1d" else MIN_CANDLES
    # Load with min_candles=3 so a newly rolled next-month contract on Day 1 is never dropped
    fut_datasets = list(iter_historical_datasets(symbols=[symbol], timeframes=[timeframe], min_candles=3))
    if not fut_datasets:
        return {"status": "unavailable", "message": f"Insufficient {timeframe} futures candles for {symbol}."}

    cur_ds, prev_ds, rollover_info = select_active_contract_dataset(fut_datasets)
    timestamps, candles, _ = build_rollover_warm_series(cur_ds, prev_ds, window=window, min_warmup=min_candles)
    if len(timestamps) < min(10, min_candles):
        return {"status": "unavailable", "message": f"Insufficient {timeframe} futures candles for {symbol}."}

    next_map = _build_next_contract_lookup(fut_datasets, cur_ds)
    next_rows = [next_map.get(ts, (0.0, 0.0, 0.0)) for ts in timestamps]
    fut_pos = _compute_futures_positioning_matrix(candles, next_rows)

    end_cutoff = timestamps[-1] + _TIMEFRAME_DELTAS[timeframe]
    active_exp = parse_expiry_date(cur_ds.expiry_date)
    exp_date = select_active_option_expiry(symbol, active_exp, end_cutoff)
    opt_rows, opt_meta = (
        _load_live_bucketed_options(symbol, exp_date, timeframe, timestamps[0], end_cutoff)
        if exp_date else ({}, [])
    )
    step = _infer_strike_step(opt_meta)
    opt_mat = np.vstack([_aggregate_timestamp(opt_rows.get(ts, []), float(candles[i, 3]), opt_meta) for i, ts in enumerate(timestamps)])
    sr_mat = np.vstack([_compute_sr_wall_features(symbol, float(candles[i, 3]), opt_rows.get(ts, []), step) for i, ts in enumerate(timestamps)])
    pcr_mat = _compute_pcr_reversal_features(opt_mat)
    tech_mat = compute_technical_and_candle_features(candles, fut_pos[:, 1])

    raw_89 = np.concatenate([candles, fut_pos, opt_mat, pcr_mat, sr_mat, tech_mat], axis=1)
    scaled_89 = processor.transform(raw_89)
    if (run.metrics or {}).get("feature_set") == "futures_options":
        s_col, e_col = V2_FEATURE_GROUPS["technicals_and_candle_patterns"]
        scaled_89[:, s_col:e_col] = 0.0
    obs = np.concatenate([scaled_89[-1], np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)])

    action_raw, _ = model.predict(obs, deterministic=True)
    action_int = int(np.asarray(action_raw).item())
    obs_tensor, _ = model.policy.obs_to_tensor(obs.reshape(1, -1))
    with torch.no_grad():
        probs_arr = model.policy.get_distribution(obs_tensor).distribution.probs.cpu().numpy()[0]
    signal, probs = _map_action_and_probs(action_int, probs_arr, run_mode)

    last = raw_89[-1]
    idx = {name: i for i, name in enumerate(V2_FEATURE_NAMES)}
    buildup_label = (
        "Long Buildup" if last[idx["fut_fresh_long_buildup"]] > 0.5 else
        "Short Buildup" if last[idx["fut_fresh_short_buildup"]] > 0.5 else
        "Short Covering" if last[idx["fut_fresh_short_covering"]] > 0.5 else
        "Long Unwinding" if last[idx["fut_fresh_long_unwinding"]] > 0.5 else "Neutral"
    )
    val = (run.metrics or {}).get("validation") or {}
    groups = (run.feature_importance or {}).get("groups") or {}

    return {
        "status": "ok",
        "paper_only": True,
        "symbol": symbol,
        "timeframe": timeframe,
        "requested_mode": mode,
        "model_run_id": run.run_id,
        "model_mode": run_mode,
        "feature_set": run_feature_set,
        "position_fraction": run_position_fraction,
        "contract_symbol": cur_ds.contract_symbol,
        "expiry_rollover": rollover_info,
        "option_expiry_date": exp_date.isoformat() if exp_date else None,
        "candle_time": timestamps[-1].isoformat(),
        "signal": signal,
        "probabilities": probs,
        "validation": {
            "portfolio_return_pct": round(float(val.get("portfolio_return_pct") or 0.0), 4),
            "worst_contract_drawdown_pct": round(float(val.get("worst_contract_drawdown_pct") or 0.0), 4),
            "total_trades": int(val.get("total_trades") or 0),
            "total_costs": round(float(val.get("total_costs") or 0.0), 2),
        },
        "learned_weights_pct": {k: g.get("normalized_weight_pct") for k, g in groups.items() if isinstance(g, dict)},
        "v2_indicators": {
            "rsi_14": round(50.0 + float(last[idx["rsi_14"]]) * 50.0, 2),
            "rsi_signal": "OVERBOUGHT (>=80)" if last[idx["rsi_overbought_80"]] > 0.5 else ("OVERSOLD (<=20)" if last[idx["rsi_oversold_20"]] > 0.5 else "Neutral (20-80)"),
            "supertrend": ("UP" if last[idx["supertrend_dir"]] > 0 else "DOWN") + f" ({last[idx['supertrend_dist_pct']]:+.2f}%)",
            "ema_trend_dist_pct": round(float(last[idx["ema_trend_dist_pct"]]), 3),
            "ema_50_dist_pct": round(float(last[idx["ema_50_dist_pct"]]), 3),
            "candle_pattern": "Bullish+Vol" if last[idx["bullish_candle_pattern_vol"]] > 0.5 else ("Bearish+Vol" if last[idx["bearish_candle_pattern_vol"]] > 0.5 else "None"),
            "fut_buildup": buildup_label,
            "fut_long_buildup_pct": round(float(last[idx["fut_long_buildup_pct"]]), 1),
            "fut_short_buildup_pct": round(float(last[idx["fut_short_buildup_pct"]]), 1),
            "ce_pe_oi_diff_pct": round(float(last[idx["ce_pe_oi_diff_pct"]]), 2),
            "pcr_oi_percentile": round(float(last[idx["pcr_oi_percentile"]]) * 100.0, 1),
            "round_level_dist_pct": round(float(last[idx["round_level_dist_pct"]]), 2),
            "next_fut_return_pct": round(float(last[idx["next_fut_return_pct"]]), 2),
            "next_fut_oi_change_pct": round(float(last[idx["next_fut_oi_change_pct"]]), 2),
        },
    }
