"""Read-only v2 options-aware dataset builder for 5m, 15m, 1h, and 1d PPO.

Preserves the existing 5m v1 dataset builder completely untouched while adding:
- Strict expiry matching (never pairs Nov/Dec futures with Oct options)
- Left-labeled IST higher-timeframe options aggregation (15m, 1h, 1d)
- Futures 4-scenario positioning percentages & separate next-month context
- Causal historical reversal PCR extremes & option-chain S/R OI walls
- RSI(14) 80/20, Supertrend(10,3), EMA(9/21/50), and candle+volume patterns
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone as dt_timezone
from zoneinfo import ZoneInfo

import numpy as np
from django.db.models import Count, Q

from historical_options_store.models import (
    HistoricalOptionCandle,
    HistoricalOptionContract,
)
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.historical_dataset import (
    MIN_CANDLES,
    iter_historical_datasets,
)
from rl_prediction.data.options_aware_dataset import (
    ATM_MONEYNESS_BAND,
    OPTION_FEATURE_NAMES,
    OPTIONS_DB,
    OPTIONS_RESOLUTION,
    PCR_RELIABILITY_MIN_COVERAGE,
    OptionsAwareDatasetError,
    OptionsDataUnavailableError,
    _aggregate_timestamp,
    _as_float,
    _classify_buildup,
    _safe_pct_change,
)
from rl_prediction.options_aware.indicators import (
    compute_technical_and_candle_features,
)


IST = ZoneInfo("Asia/Kolkata")
SUPPORTED_TIMEFRAMES = ("5m", "15m", "1h", "1d")
DAILY_MIN_CANDLES = 15
FUTURES_POSITIONING_WINDOW = 20
PCR_HISTORY_WINDOW = 50
SESSION_START_MINUTES = 9 * 60 + 15


FUTURES_INDEX_FEATURE_NAMES = (
    "fut_open",
    "fut_high",
    "fut_low",
    "fut_close",
    "fut_volume",
    "fut_oi",
    "fut_oi_available",
    "index_return",
    "index_range",
    "index_body",
    "index_volume_ratio",
    "index_available",
    "index_volume_available",
)

FUTURES_POSITIONING_FEATURE_NAMES = (
    "fut_oi_change_pct",
    "fut_volume_ratio",
    "fut_fresh_long_buildup",
    "fut_fresh_short_buildup",
    "fut_fresh_short_covering",
    "fut_fresh_long_unwinding",
    "fut_long_buildup_pct",
    "fut_short_buildup_pct",
    "fut_short_covering_pct",
    "fut_long_unwinding_pct",
    "next_fut_return_pct",
    "next_fut_oi_change_pct",
    "next_fut_available",
)

PCR_REVERSAL_FEATURE_NAMES = (
    "pcr_oi_bullish_flag",
    "pcr_oi_percentile",
    "pcr_oi_dist_from_high_pct",
    "pcr_oi_dist_from_low_pct",
)

SR_WALL_FEATURE_NAMES = (
    "pe_max_oi_strike_dist_pct",
    "pe_max_oi_wall_oi_change_pct",
    "ce_max_oi_strike_dist_pct",
    "ce_max_oi_wall_oi_change_pct",
    "ce_pe_oi_diff_pct",
    "above_ce_wall_flag",
    "below_pe_wall_flag",
    "round_level_dist_pct",
)

TECHNICAL_FEATURE_NAMES = (
    "rsi_14",
    "rsi_overbought_80",
    "rsi_oversold_20",
    "supertrend_dir",
    "supertrend_dist_pct",
    "ema_trend_dist_pct",
    "ema_50_dist_pct",
    "candle_body_ratio",
    "candle_upper_wick_ratio",
    "candle_lower_wick_ratio",
    "bullish_candle_pattern_vol",
    "bearish_candle_pattern_vol",
)

V2_FEATURE_NAMES = (
    FUTURES_INDEX_FEATURE_NAMES
    + FUTURES_POSITIONING_FEATURE_NAMES
    + OPTION_FEATURE_NAMES
    + PCR_REVERSAL_FEATURE_NAMES
    + SR_WALL_FEATURE_NAMES
    + TECHNICAL_FEATURE_NAMES
)

V2_FEATURE_GROUPS = {
    "futures_and_index": (0, 13),
    "futures_positioning_and_next": (13, 26),
    "options_chain_and_pcr": (26, 69),
    "option_support_resistance": (69, 77),
    "technicals_and_candle_patterns": (77, 89),
}


@dataclass
class OptionsAwareV2Dataset:
    symbol: str
    timeframe: str
    contract_id: int
    contract_symbol: str
    expiry_date: date
    timestamps: list
    futures_candles: np.ndarray
    option_features: np.ndarray
    feature_names: tuple
    metadata: dict

    @property
    def features(self):
        return np.concatenate(
            [self.futures_candles, self.option_features],
            axis=1,
        )

    @property
    def observations(self):
        return self.features


def option_bucket_timestamp(timestamp, timeframe):
    """Map a left-labeled 5m option timestamp to its left-labeled bucket UTC dt.

    Matches prediction_store resampling:
      origin="start_day", offset="9h15min", label="left", closed="left".
    """
    if timeframe == "5m":
        return timestamp.astimezone(dt_timezone.utc)

    local = timestamp.astimezone(IST)
    session_anchor = datetime(
        local.year, local.month, local.day, 9, 15, tzinfo=IST
    )
    if timeframe == "1d":
        return session_anchor.astimezone(dt_timezone.utc)

    minutes_since_open = int((local - session_anchor).total_seconds() // 60)
    if minutes_since_open < 0:
        return session_anchor.astimezone(dt_timezone.utc)

    bucket_minutes = 15 if timeframe == "15m" else 60
    floored = (minutes_since_open // bucket_minutes) * bucket_minutes
    bucket_ist = session_anchor + timedelta(minutes=floored)
    return bucket_ist.astimezone(dt_timezone.utc)


def _bucket_end_bounds(start_ts, end_ts, timeframe):
    """Expand end_ts so all 5m option bars belonging to end_ts bucket load."""
    if timeframe == "5m":
        return start_ts, end_ts
    if timeframe == "15m":
        return start_ts, end_ts + timedelta(minutes=10)
    if timeframe == "1h":
        return start_ts, end_ts + timedelta(minutes=55)
    return start_ts, end_ts + timedelta(hours=7)


def _load_bucketed_option_rows(symbol, expiry_date, timeframe, start, end):
    """Load option rows grouped into target timeframe buckets without look-ahead."""
    contracts = list(
        HistoricalOptionContract.objects.using(OPTIONS_DB)
        .filter(
            underlying_symbol=symbol,
            expiry_date=expiry_date,
            status=HistoricalOptionContract.Status.DOWNLOADED,
            resolution=OPTIONS_RESOLUTION,
        )
        .values("id", "strike_price", "option_type")
    )
    if not contracts:
        raise OptionsDataUnavailableError(
            f"No option contracts found for {symbol} expiry {expiry_date}."
        )

    contract_map = {
        item["id"]: {
            "strike": float(item["strike_price"]),
            "type": item["option_type"],
        }
        for item in contracts
    }

    q_start, q_end = _bucket_end_bounds(start, end, timeframe)
    rows = (
        HistoricalOptionCandle.objects.using(OPTIONS_DB)
        .filter(
            contract_id__in=contract_map,
            resolution=OPTIONS_RESOLUTION,
            timestamp__gte=q_start,
            timestamp__lte=q_end,
            close__isnull=False,
        )
        .order_by("contract_id", "timestamp_epoch")
        .values_list(
            "contract_id",
            "timestamp",
            "close",
            "volume",
            "open_interest",
            "implied_volatility",
            "delta",
            "gamma",
            "theta",
            "vega",
        )
        .iterator(chunk_size=10000)
    )

    bucketed_raw = {}
    for row in rows:
        (
            contract_id,
            timestamp,
            close,
            volume,
            open_interest,
            iv,
            delta,
            gamma,
            theta,
            vega,
        ) = row
        bucket_ts = option_bucket_timestamp(timestamp, timeframe)
        key = (contract_id, bucket_ts)

        close_val = _as_float(close)
        vol_val = _as_float(volume)
        oi_val = _as_float(open_interest)
        iv_val = _as_float(iv)
        d_val = _as_float(delta)
        g_val = _as_float(gamma)
        t_val = _as_float(theta)
        v_val = _as_float(vega)

        entry = bucketed_raw.get(key)
        if entry is None:
            bucketed_raw[key] = {
                "contract_id": contract_id,
                "bucket_ts": bucket_ts,
                "close": close_val,
                "volume": vol_val if np.isfinite(vol_val) else np.nan,
                "oi": oi_val if np.isfinite(oi_val) else np.nan,
                "iv": iv_val if np.isfinite(iv_val) else np.nan,
                "delta": d_val if np.isfinite(d_val) else np.nan,
                "gamma": g_val if np.isfinite(g_val) else np.nan,
                "theta": t_val if np.isfinite(t_val) else np.nan,
                "vega": v_val if np.isfinite(v_val) else np.nan,
            }
        else:
            entry["close"] = close_val
            if np.isfinite(vol_val):
                entry["volume"] = (
                    vol_val
                    if not np.isfinite(entry["volume"])
                    else entry["volume"] + vol_val
                )
            if np.isfinite(oi_val):
                entry["oi"] = oi_val
            for field, val in (
                ("iv", iv_val),
                ("delta", d_val),
                ("gamma", g_val),
                ("theta", t_val),
                ("vega", v_val),
            ):
                if np.isfinite(val):
                    entry[field] = val

    by_timestamp = defaultdict(list)
    previous_by_contract = {}

    for key in sorted(bucketed_raw, key=lambda item: (item[0], item[1])):
        entry = bucketed_raw[key]
        cid = entry["contract_id"]
        bucket_ts = entry["bucket_ts"]
        prev = previous_by_contract.get(cid)

        premium_change = (
            _safe_pct_change(entry["close"], prev["close"])
            if prev else np.nan
        )
        oi_change = (
            _safe_pct_change(entry["oi"], prev["oi"])
            if prev and np.isfinite(entry["oi"]) and np.isfinite(prev["oi"])
            else np.nan
        )
        previous_by_contract[cid] = {
            "close": entry["close"],
            "oi": entry["oi"],
        }

        contract = contract_map[cid]
        by_timestamp[bucket_ts].append({
            "contract_id": cid,
            "strike": contract["strike"],
            "type": contract["type"],
            "close": entry["close"],
            "volume": entry["volume"],
            "oi": entry["oi"],
            "premium_change": premium_change,
            "oi_change": oi_change,
            "iv": entry["iv"],
            "delta": entry["delta"],
            "gamma": entry["gamma"],
            "theta": entry["theta"],
            "vega": entry["vega"],
            "buildup": _classify_buildup(premium_change, oi_change),
        })

    return by_timestamp, list(contract_map.values())


def _compute_futures_positioning_matrix(candles, next_lookup):
    """Build 13 causal futures positioning & separate next-expiry features."""
    n = len(candles)
    out = np.zeros((n, len(FUTURES_POSITIONING_FEATURE_NAMES)), dtype=np.float64)
    vol_hist = deque(maxlen=FUTURES_POSITIONING_WINDOW)
    scenario_hist = deque(maxlen=FUTURES_POSITIONING_WINDOW)

    prev_close = None
    prev_oi = None

    for i in range(n):
        close = float(candles[i, 3])
        vol = float(candles[i, 4])
        oi = float(candles[i, 5])
        oi_avail = float(candles[i, 6]) > 0.5

        if vol_hist:
            mean_v = sum(vol_hist) / len(vol_hist)
            vol_ratio = vol / mean_v if mean_v > 0 else 0.0
        else:
            vol_ratio = 0.0
        vol_hist.append(vol)

        price_chg = (
            (close / prev_close - 1.0) * 100.0
            if prev_close is not None and prev_close > 0
            else np.nan
        )
        oi_chg = (
            (oi / prev_oi - 1.0) * 100.0
            if oi_avail and prev_oi is not None and prev_oi > 0
            else np.nan
        )

        buildup = _classify_buildup(price_chg, oi_chg)
        if any(b > 0 for b in buildup):
            scenario_hist.append(buildup)

        if scenario_hist:
            denom = float(len(scenario_hist))
            lb_pct = sum(s[0] for s in scenario_hist) / denom * 100.0
            sb_pct = sum(s[1] for s in scenario_hist) / denom * 100.0
            sc_pct = sum(s[2] for s in scenario_hist) / denom * 100.0
            lu_pct = sum(s[3] for s in scenario_hist) / denom * 100.0
        else:
            lb_pct = sb_pct = sc_pct = lu_pct = 0.0

        nxt = next_lookup[i]
        out[i] = [
            oi_chg if np.isfinite(oi_chg) else 0.0,
            vol_ratio,
            buildup[0],
            buildup[1],
            buildup[2],
            buildup[3],
            lb_pct,
            sb_pct,
            sc_pct,
            lu_pct,
            nxt[0],
            nxt[1],
            nxt[2],
        ]

        prev_close = close
        prev_oi = oi if oi_avail else None

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_sr_wall_features(symbol, futures_price, option_rows, strike_step):
    """Compute nearest PE support & CE resistance walls, OI diff %, and levels."""
    if futures_price <= 0 or not option_rows:
        return np.zeros(len(SR_WALL_FEATURE_NAMES), dtype=np.float64)

    lower = futures_price * (1.0 - ATM_MONEYNESS_BAND)
    upper = futures_price * (1.0 + ATM_MONEYNESS_BAND)
    selected = [r for r in option_rows if lower <= r["strike"] <= upper]
    if not selected:
        return np.zeros(len(SR_WALL_FEATURE_NAMES), dtype=np.float64)

    calls = [r for r in selected if r["type"] == "CE" and np.isfinite(r["oi"]) and r["oi"] > 0]
    puts = [r for r in selected if r["type"] == "PE" and np.isfinite(r["oi"]) and r["oi"] > 0]

    ce_oi = sum(float(r["oi"]) for r in calls)
    pe_oi = sum(float(r["oi"]) for r in puts)
    ce_pe_diff = ((pe_oi - ce_oi) / (pe_oi + ce_oi) * 100.0) if (pe_oi + ce_oi) > 0 else 0.0

    if puts:
        pe_wall = max(puts, key=lambda r: float(r["oi"]))
        pe_dist = (futures_price - pe_wall["strike"]) / futures_price * 100.0
        pe_wall_chg = pe_wall["oi_change"] if np.isfinite(pe_wall["oi_change"]) else 0.0
        below_pe = float(futures_price < pe_wall["strike"])
    else:
        pe_dist = pe_wall_chg = below_pe = 0.0

    if calls:
        ce_wall = max(calls, key=lambda r: float(r["oi"]))
        ce_dist = (ce_wall["strike"] - futures_price) / futures_price * 100.0
        ce_wall_chg = ce_wall["oi_change"] if np.isfinite(ce_wall["oi_change"]) else 0.0
        above_ce = float(futures_price > ce_wall["strike"])
    else:
        ce_dist = ce_wall_chg = above_ce = 0.0

    step = 500.0 if symbol == "BANKNIFTY" else strike_step
    if step and step > 0:
        nearest_level = round(futures_price / step) * step
        level_dist = (futures_price - nearest_level) / futures_price * 100.0
    else:
        level_dist = 0.0

    return np.nan_to_num(
        np.asarray(
            [
                pe_dist,
                pe_wall_chg,
                ce_dist,
                ce_wall_chg,
                ce_pe_diff,
                above_ce,
                below_pe,
                level_dist,
            ],
            dtype=np.float64,
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def _compute_pcr_reversal_features(option_matrix):
    """Compute causal rolling historical PCR reversal context (4 cols)."""
    n = len(option_matrix)
    out = np.zeros((n, len(PCR_REVERSAL_FEATURE_NAMES)), dtype=np.float64)
    pcr_idx = OPTION_FEATURE_NAMES.index("pcr_oi")
    rel_idx = OPTION_FEATURE_NAMES.index("pcr_oi_reliable")

    pcr_hist = deque(maxlen=PCR_HISTORY_WINDOW)
    for i in range(n):
        pcr = float(option_matrix[i, pcr_idx])
        reliable = float(option_matrix[i, rel_idx]) > 0.5 and pcr > 0.0
        bullish_flag = float(reliable and pcr > 1.0)

        if reliable:
            pcr_hist.append(pcr)

        if reliable and len(pcr_hist) >= 2:
            arr = list(pcr_hist)
            rank = sum(1 for v in arr if v <= pcr) / float(len(arr))
            hi = max(arr)
            lo = min(arr)
            dist_hi = (pcr / hi - 1.0) * 100.0 if hi > 0 else 0.0
            dist_lo = (pcr / lo - 1.0) * 100.0 if lo > 0 else 0.0
        else:
            rank = 0.5
            dist_hi = 0.0
            dist_lo = 0.0

        out[i] = [bullish_flag, rank, dist_hi, dist_lo]

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _build_next_contract_lookup(futures_datasets, current_dataset):
    """Return {timestamp: (return_pct, oi_change_pct, 1.0)} for next expiry."""
    cur_exp = date.fromisoformat(str(current_dataset.expiry_date))
    candidates = [
        ds for ds in futures_datasets
        if date.fromisoformat(str(ds.expiry_date)) > cur_exp
    ]
    if not candidates:
        return {}

    nxt = min(candidates, key=lambda ds: date.fromisoformat(str(ds.expiry_date)))
    lookup = {}
    prev_c = None
    prev_oi = None

    for i, ts in enumerate(nxt.timestamps):
        c = float(nxt.candles[i, 3])
        oi = float(nxt.candles[i, 5])
        oi_avail = float(nxt.candles[i, 6]) > 0.5
        ret = (c / prev_c - 1.0) * 100.0 if prev_c is not None and prev_c > 0 else 0.0
        oi_chg = (
            (oi / prev_oi - 1.0) * 100.0
            if oi_avail and prev_oi is not None and prev_oi > 0
            else 0.0
        )
        lookup[ts] = (ret, oi_chg, 1.0)
        prev_c = c
        prev_oi = oi if oi_avail else None

    return lookup


def _infer_strike_step(contract_metadata):
    strikes = sorted({float(c["strike"]) for c in contract_metadata})
    diffs = [b - a for a, b in zip(strikes, strikes[1:]) if b > a]
    return min(diffs) if diffs else 0.0


def build_options_aware_v2_datasets(
    symbol,
    timeframe="5m",
    start=None,
    end=None,
):
    """Build v2 contract-isolated datasets with strict expiry matching."""
    symbol = str(symbol).upper().strip()
    if symbol not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {symbol}")

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}. "
            f"Choose one of: {', '.join(SUPPORTED_TIMEFRAMES)}."
        )

    downloaded_expiries = set(
        HistoricalOptionContract.objects.using(OPTIONS_DB)
        .filter(
            underlying_symbol=symbol,
            status=HistoricalOptionContract.Status.DOWNLOADED,
            resolution=OPTIONS_RESOLUTION,
        )
        .annotate(
            usable_candles=Count(
                "candles",
                filter=Q(
                    candles__resolution=OPTIONS_RESOLUTION,
                    candles__close__isnull=False,
                ),
            )
        )
        .filter(usable_candles__gt=0)
        .values_list("expiry_date", flat=True)
        .distinct()
    )
    if not downloaded_expiries:
        raise OptionsDataUnavailableError(
            f"No downloaded historical options found for {symbol}."
        )

    min_candles = DAILY_MIN_CANDLES if timeframe == "1d" else MIN_CANDLES
    futures_datasets = list(
        iter_historical_datasets(
            symbols=[symbol],
            timeframes=[timeframe],
            min_candles=min_candles,
        )
    )
    if not futures_datasets:
        raise OptionsDataUnavailableError(
            f"No historical futures datasets found for {symbol} ({timeframe})."
        )

    results = []
    for dataset in futures_datasets:
        exp_date = date.fromisoformat(str(dataset.expiry_date))
        if exp_date not in downloaded_expiries:
            continue

        timestamps = list(dataset.timestamps)
        candles = np.asarray(dataset.candles, dtype=np.float64)
        if not timestamps:
            continue

        first_ts = start or timestamps[0]
        last_ts = end or timestamps[-1]
        option_rows, contract_metadata = _load_bucketed_option_rows(
            symbol, exp_date, timeframe, first_ts, last_ts
        )
        if not option_rows:
            continue

        min_opt_ts = min(option_rows)
        max_opt_ts = max(option_rows)
        keep_idx = [
            idx for idx, ts in enumerate(timestamps)
            if first_ts <= ts <= last_ts and min_opt_ts <= ts <= max_opt_ts
        ]
        if len(keep_idx) < min_candles:
            continue

        trimmed_ts = [timestamps[idx] for idx in keep_idx]
        trimmed_candles = candles[keep_idx].copy()

        next_map = _build_next_contract_lookup(futures_datasets, dataset)
        next_rows = [next_map.get(ts, (0.0, 0.0, 0.0)) for ts in trimmed_ts]
        fut_pos_matrix = _compute_futures_positioning_matrix(
            trimmed_candles, next_rows
        )

        strike_step = _infer_strike_step(contract_metadata)
        opt_features = []
        sr_features = []

        for i, ts in enumerate(trimmed_ts):
            fut_price = float(trimmed_candles[i, 3])
            bucket_rows = option_rows.get(ts, [])
            opt_features.append(
                _aggregate_timestamp(bucket_rows, fut_price, contract_metadata)
            )
            sr_features.append(
                _compute_sr_wall_features(
                    symbol, fut_price, bucket_rows, strike_step
                )
            )

        opt_matrix = np.vstack(opt_features)
        sr_matrix = np.vstack(sr_features)
        pcr_rev_matrix = _compute_pcr_reversal_features(opt_matrix)

        vol_ratio_col = fut_pos_matrix[:, 1]
        tech_matrix = compute_technical_and_candle_features(
            trimmed_candles, vol_ratio_col
        )

        extra_features = np.concatenate(
            [
                fut_pos_matrix,
                opt_matrix,
                pcr_rev_matrix,
                sr_matrix,
                tech_matrix,
            ],
            axis=1,
        )
        total_cols = trimmed_candles.shape[1] + extra_features.shape[1]
        if total_cols != len(V2_FEATURE_NAMES):
            raise OptionsAwareDatasetError(
                f"Expected {len(V2_FEATURE_NAMES)} v2 features, got {total_cols}"
            )

        avail_idx = OPTION_FEATURE_NAMES.index("option_data_available")
        valid_opt_bars = int(np.sum(opt_matrix[:, avail_idx] > 0.5))

        results.append(
            OptionsAwareV2Dataset(
                symbol=symbol,
                timeframe=timeframe,
                contract_id=dataset.contract_id,
                contract_symbol=dataset.contract_symbol,
                expiry_date=exp_date,
                timestamps=trimmed_ts,
                futures_candles=trimmed_candles,
                option_features=extra_features,
                feature_names=V2_FEATURE_NAMES,
                metadata={
                    "version": "2.0",
                    "options_expiry": str(exp_date),
                    "expiry_matching": "exact",
                    "timestamp_join": (
                        "exact" if timeframe == "5m" else f"bucketed_{timeframe}"
                    ),
                    "available_option_contracts": len(contract_metadata),
                    "total_rows": len(trimmed_ts),
                    "valid_option_rows": valid_opt_bars,
                    "missing_option_rows": len(trimmed_ts) - valid_opt_bars,
                    "next_contract_overlap_rows": int(
                        np.sum(fut_pos_matrix[:, 12] > 0.5)
                    ),
                    "feature_groups": V2_FEATURE_GROUPS,
                },
            )
        )

    if not results:
        raise OptionsDataUnavailableError(
            f"No expiry-matched options-aware v2 datasets found for {symbol} ({timeframe})."
        )

    return results
