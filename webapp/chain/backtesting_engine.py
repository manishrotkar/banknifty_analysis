"""Multi-Scenario Quantitative Backtesting & Auto-Optimization Engine (BANKNIFTY + 11 Banking Stocks Only).

Supports 5 comprehensive backtest scenarios with:
  - Flexible custom timeframes (`1m`, `3m`, `5m`, `9m`, `15m`, `30m`, `1h`, `2h`, `1d`, `1w`, or any `Nm`/`Nh`)
    dynamically resampled from `PredictionFutureCandle1m` anchored to NSE 09:15 IST
  - Realistic contract rollover handling (force-closes expiring contract & re-opens next contract with cost —
    eliminating phantom rollover basis P&L)
  - Full parameterized indicators including Moving Average (EMA/SMA), Supertrend, Kaufman's Adaptive
    Moving Average (KAMA), Money Flow Index (MFI), RSI, MACD, VWAP, Bollinger Bands, ADX
  - Dedicated Exit Position Rules: Signal Flip, KAMA Adaptive Exit, MFI Exhaustion Exit, KAMA OR MFI, KAMA + MFI
  - Multi-Indicator Combination Builder (combine 2+ indicators with ALL/AND or Majority Vote)
  - Fast Auto-Optimizer (Grid Search across parameter ranges & multiple timeframes -> Top 5 Best Results
    with 70/30 In-Sample / Out-of-Sample Walk-Forward scoring) across all sections
  - Flexible broker trading cost % (0.14% -> 0.06% or custom %) & isolated `isoquant_backtest` storage

Strictly read-only on market databases; persists results only in isolated `isoquant_backtest`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import itertools
import math
import re
from zoneinfo import ZoneInfo

import numpy as np

from chain.advanced_strategy_engine import FALLBACK_LOT_SIZES as LOT_SIZES, bs_price_and_greeks
from chain.backtesting_store import save_backtest_run
from options_store.models import OptionChainSnapshot
from prediction_store.models import PredictionAggregateCandle, PredictionFutureCandle1m
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS

IST = ZoneInfo("Asia/Kolkata")
ALLOWED_SYMBOLS = tuple(sorted(SUPPORTED_SYMBOLS))

HORIZON_DAYS = {
    "1d": 1,
    "1w": 7,
    "1m": 31,
    "3m": 95,
    "6m": 185,
}

HORIZON_LABELS = {
    "1d": "1 Day",
    "1w": "1 Week",
    "1m": "1 Month",
    "3m": "3 Months",
    "6m": "6 Months",
    "custom": "Custom Range",
}

EXIT_RULES = {
    "signal_flip": "Strategy Signal Flip / Flat (Default)",
    "kama_exit": "KAMA Trailing Stop-Loss / Exit (Long exit if Close < KAMA, Short exit if Close > KAMA)",
    "mfi_exit": "MFI Exhaustion Exit (Long exit if MFI ≥ OB, Short exit if MFI ≤ OS)",
    "kama_or_mfi_exit": "KAMA SL OR MFI Exit (Whichever Triggers First)",
    "kama_and_mfi_exit": "KAMA SL + MFI Confirmed Exit (Both Must Trigger)",
}

COMBO_INDICATORS = {
    "supertrend": "Supertrend (Period, Multiplier)",
    "rsi_trend": "RSI Trend Filter (Long: RSI 50–75 | Short: RSI 25–50)",
    "ma_crossover": "MA Crossover (EMA/SMA Fast vs Slow)",
    "kama": "Kaufman's Adaptive MA (KAMA)",
    "mfi": "Money Flow Index (MFI Volume Momentum)",
    "rsi": "RSI Reversal (Long ≤ 32 | Short ≥ 68)",
    "macd": "MACD Histogram",
    "vwap": "Intraday VWAP Position",
    "bollinger": "Bollinger Bands",
    "adx": "ADX Trend Strength + DI",
    "fut_oi": "Futures OI Buildup Confirmation",
    "opt_pcr": "Options PCR Sentiment Confirmation",
}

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
        "label": "Technical Indicator-Wise (Single, KAMA/MFI, Multi-Indicator Combo & Per-Scrip)",
        "strategies": {
            "supertrend": "Supertrend (Period, Mult) Trend Follower",
            "ma_crossover": "Moving Average Crossover (Custom Fast / Slow EMA or SMA)",
            "ema_crossover": "EMA 9 / 21 / 50 Triple Alignment",
            "kama_trend": "Kaufman's Adaptive Moving Average (KAMA) Trend",
            "mfi_reversion": "Money Flow Index (MFI) Volume Overbought/Oversold",
            "rsi_mean_reversion": "RSI Mean-Reversion (Custom Period & OB/OS)",
            "macd_crossover": "MACD Histogram Crossover (Custom Fast/Slow/Signal)",
            "vwap_bollinger": "VWAP + Bollinger Bands Breakout/Reversion",
            "adx_trend_filter": "ADX Filtered Supertrend + EMA Trend",
            "multi_indicator": "Custom Multi-Indicator Combination (2+ Indicators)",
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
    "exit_rules": EXIT_RULES,
    "combo_indicators": COMBO_INDICATORS,
    "horizon_labels": HORIZON_LABELS,
}

_NATIVE_AGG_TIMEFRAMES = {"5m", "15m", "1h", "1d"}
_TF_RE = re.compile(r"^\s*(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|wk|week|weeks)\s*$", re.I)


def parse_timeframe(raw: str) -> tuple[str, str, int]:
    """Parse flexible timeframe strings like `3m`, `9m`, `15m`, `1h`, `2h`, `1d`, `1w`.

    Returns `(canonical_label, unit, minutes_or_days)` where `unit` is `'m'`, `'d'`, or `'w'`.
    """
    s = str(raw or "1h").strip().lower()
    if s.isdigit():
        val = int(s)
        unit_raw = "m"
    else:
        m = _TF_RE.match(s)
        if not m:
            raise ValueError(
                f"Invalid timeframe '{raw}'. Examples: 1m, 3m, 5m, 9m, 15m, 30m, 1h, 2h, 1d, 1w."
            )
        val = int(m.group(1))
        unit_raw = m.group(2).lower()

    if unit_raw.startswith("m"):
        if val < 1 or val > 375:
            raise ValueError(f"Minute timeframe must be between 1m and 375m (got {val}m).")
        if val == 60:
            return "1h", "m", 60
        return f"{val}m", "m", val
    if unit_raw.startswith("h"):
        if val < 1 or val > 6:
            raise ValueError(f"Hour timeframe must be between 1h and 6h (got {val}h).")
        return f"{val}h", "m", val * 60
    if unit_raw.startswith("d"):
        if val != 1:
            raise ValueError("Daily timeframe currently supports `1d`.")
        return "1d", "d", 1
    if unit_raw.startswith("w"):
        if val != 1:
            raise ValueError("Weekly timeframe currently supports `1w`.")
        return "1w", "w", 7
    raise ValueError(f"Unsupported timeframe: {raw}")


# =============================================================================
# Fast Vectorized NumPy Indicators (EMA, SMA, Supertrend, KAMA, MFI, RSI, MACD, BB, ADX, VWAP)
# =============================================================================

def _calc_ema(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < p:
        return out
    alpha = 2.0 / (p + 1.0)
    out[p - 1] = float(np.mean(arr[:p]))
    for i in range(p, n):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _calc_sma(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < p:
        return out
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    out[p - 1 :] = (cs[p:] - cs[:-p]) / p
    return out


def _calc_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    p = max(2, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= p:
        return out
    delta = np.diff(close)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_g = float(np.mean(gains[:p]))
    avg_l = float(np.mean(losses[:p]))
    out[p] = 100.0 if avg_l == 0 else (100.0 - 100.0 / (1.0 + avg_g / avg_l))
    for i in range(p + 1, n):
        avg_g = (avg_g * (p - 1) + gains[i - 1]) / p
        avg_l = (avg_l * (p - 1) + losses[i - 1]) / p
        out[i] = 100.0 if avg_l == 0 else (100.0 - 100.0 / (1.0 + avg_g / avg_l))
    return out


def _calc_supertrend(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(direction_arr [+1/-1/0], supertrend_line)`."""
    n = len(close)
    p = max(2, int(period))
    mult = max(0.5, float(multiplier))
    dirs = np.zeros(n, dtype=np.int8)
    st_line = np.full(n, np.nan, dtype=np.float64)
    if n <= p:
        return dirs, st_line

    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = np.full(n, np.nan, dtype=np.float64)
    atr[p - 1] = float(np.mean(tr[:p]))
    for i in range(p, n):
        atr[i] = (atr[i - 1] * (p - 1) + tr[i]) / p

    hl2 = (high + low) * 0.5
    basic_ub = hl2 + mult * atr
    basic_lb = hl2 - mult * atr
    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)

    for i in range(p, n):
        if np.isnan(final_ub[i - 1]):
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            dirs[i] = 1 if close[i] >= hl2[i] else -1
            st_line[i] = final_lb[i] if dirs[i] == 1 else final_ub[i]
            continue

        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]) else final_lb[i - 1]

        prev_d = dirs[i - 1]
        if prev_d == -1 and close[i] > final_ub[i]:
            dirs[i] = 1
        elif prev_d == 1 and close[i] < final_lb[i]:
            dirs[i] = -1
        else:
            dirs[i] = prev_d if prev_d != 0 else (1 if close[i] >= final_lb[i] else -1)
        st_line[i] = final_lb[i] if dirs[i] == 1 else final_ub[i]
    return dirs, st_line


def _calc_kama(
    close: np.ndarray,
    er_period: int = 10,
    fast_period: int = 2,
    slow_period: int = 30,
) -> np.ndarray:
    """Kaufman's Adaptive Moving Average (KAMA) — adapts smoothing speed via Efficiency Ratio."""
    n = len(close)
    p = max(2, int(er_period))
    f_p = max(1, int(fast_period))
    s_p = max(f_p + 1, int(slow_period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= p:
        return out

    fast_sc = 2.0 / (f_p + 1.0)
    slow_sc = 2.0 / (s_p + 1.0)
    abs_diff = np.abs(np.diff(close, prepend=close[0]))
    out[p - 1] = close[p - 1]
    for i in range(p, n):
        change = abs(close[i] - close[i - p])
        volatility = float(np.sum(abs_diff[i - p + 1 : i + 1]))
        er = (change / volatility) if volatility > 1e-12 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (close[i] - out[i - 1])
    return out


def _calc_mfi(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """Money Flow Index (MFI) — volume-weighted 0..100 momentum oscillator."""
    n = len(close)
    p = max(2, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= p:
        return out

    tp = (high + low + close) / 3.0
    vol = np.where(volume > 0, volume, 1.0)
    rmf = tp * vol
    tp_diff = np.diff(tp, prepend=tp[0])
    pos_mf = np.where(tp_diff > 0, rmf, 0.0)
    neg_mf = np.where(tp_diff < 0, rmf, 0.0)
    pos_mf[0] = 0.0
    neg_mf[0] = 0.0

    cs_pos = np.cumsum(np.insert(pos_mf, 0, 0.0))
    cs_neg = np.cumsum(np.insert(neg_mf, 0, 0.0))
    sum_pos = cs_pos[p + 1 :] - cs_pos[1 : n - p + 1]
    sum_neg = cs_neg[p + 1 :] - cs_neg[1 : n - p + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mfi_vals = np.where(
            sum_neg <= 1e-12,
            np.where(sum_pos <= 1e-12, 50.0, 100.0),
            100.0 - (100.0 / (1.0 + sum_pos / sum_neg)),
        )
    out[p:] = mfi_vals
    return out


def _calc_macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = max(2, int(fast))
    s = max(f + 1, int(slow))
    sig_p = max(2, int(signal))
    ef = _calc_ema(close, f)
    es = _calc_ema(close, s)
    macd_line = ef - es
    n = len(close)
    sig_line = np.full(n, np.nan, dtype=np.float64)
    valid_idx = np.where(~np.isnan(macd_line))[0]
    if len(valid_idx) >= sig_p:
        start = valid_idx[0]
        sig_sub = _calc_ema(macd_line[start:], sig_p)
        sig_line[start:] = sig_sub
    hist = macd_line - sig_line
    return macd_line, sig_line, hist


def _calc_bollinger(close: np.ndarray, period: int = 20, std_mult: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    p = max(3, int(period))
    mid = _calc_sma(close, p)
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    if n < p:
        return mid, upper, lower
    for i in range(p - 1, n):
        sd = float(np.std(close[i - p + 1 : i + 1]))
        upper[i] = mid[i] + std_mult * sd
        lower[i] = mid[i] - std_mult * sd
    return mid, upper, lower


def _calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    p = max(2, int(period))
    adx = np.full(n, np.nan, dtype=np.float64)
    pdi = np.full(n, np.nan, dtype=np.float64)
    mdi = np.full(n, np.nan, dtype=np.float64)
    if n <= 2 * p:
        return adx, pdi, mdi

    up_move = np.diff(high, prepend=high[0])
    dn_move = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))

    tr_s = float(np.sum(tr[1 : p + 1]))
    pdm_s = float(np.sum(plus_dm[1 : p + 1]))
    mdm_s = float(np.sum(minus_dm[1 : p + 1]))
    dx_arr = np.full(n, np.nan, dtype=np.float64)

    for i in range(p, n):
        if i > p:
            tr_s = tr_s - (tr_s / p) + tr[i]
            pdm_s = pdm_s - (pdm_s / p) + plus_dm[i]
            mdm_s = mdm_s - (mdm_s / p) + minus_dm[i]
        p_val = (100.0 * pdm_s / tr_s) if tr_s > 1e-12 else 0.0
        m_val = (100.0 * mdm_s / tr_s) if tr_s > 1e-12 else 0.0
        pdi[i] = p_val
        mdi[i] = m_val
        denom = p_val + m_val
        dx_arr[i] = (100.0 * abs(p_val - m_val) / denom) if denom > 1e-12 else 0.0

    start_adx = 2 * p - 1
    if start_adx < n:
        adx[start_adx] = float(np.nanmean(dx_arr[p : start_adx + 1]))
        for i in range(start_adx + 1, n):
            adx[i] = (adx[i - 1] * (p - 1) + dx_arr[i]) / p
    return adx, pdi, mdi


def _calc_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray, day_keys: list[str]) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    cur_d = None
    for i in range(n):
        d = day_keys[i]
        if d != cur_d:
            cur_d = d
            cum_pv = 0.0
            cum_v = 0.0
        tp = (high[i] + low[i] + close[i]) / 3.0
        v = volume[i] if volume[i] > 0 else 1.0
        cum_pv += tp * v
        cum_v += v
        out[i] = cum_pv / cum_v if cum_v > 0 else tp
    return out


# =============================================================================
# Data Loading & Custom Timeframe Resampling (from PredictionAggregateCandle or 1m raw!)
# =============================================================================

def _dedupe_active_contract(rows: list[dict], exp_key: str) -> list[dict]:
    """Keep the nearest unexpired contract for every timestamp."""
    by_ts = {}
    for r in rows:
        ts = r["timestamp"]
        exp = r[exp_key]
        cur = by_ts.get(ts)
        if cur is None:
            by_ts[ts] = r
        else:
            d_ts = ts.astimezone(IST).date()
            c_exp = cur[exp_key]
            if (exp >= d_ts and c_exp < d_ts) or (exp >= d_ts and c_exp >= d_ts and exp < c_exp):
                by_ts[ts] = r
    return [by_ts[k] for k in sorted(by_ts.keys())]


def _resample_1m_rows(rows_1m: list[dict], unit: str, step_val: int) -> list[dict]:
    """Resample chronological 1-minute rows into arbitrary NSE 09:15-anchored bars without blending contracts."""
    if not rows_1m:
        return []
    if unit == "m" and step_val == 1:
        return [
            {
                "timestamp": r["timestamp"],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"] or 0.0),
                "open_interest": float(r["open_interest"] or 0.0),
                "contract_symbol": r["contract__symbol"],
            }
            for r in rows_1m
        ]

    buckets: dict[tuple, dict] = {}
    bucket_order: list[tuple] = []
    for r in rows_1m:
        ts_ist = r["timestamp"].astimezone(IST)
        csym = r["contract__symbol"]
        if unit == "w":
            iso_y, iso_w, _ = ts_ist.date().isocalendar()
            bkey = (iso_y, iso_w, csym)
            bts = ts_ist.replace(hour=9, minute=15, second=0, microsecond=0)
        elif unit == "d":
            bkey = (ts_ist.date(), csym)
            bts = ts_ist.replace(hour=9, minute=15, second=0, microsecond=0)
        else:
            # Intraday NSE session anchored at 09:15 IST (minute 555)
            mins = ts_ist.hour * 60 + ts_ist.minute
            offset = max(0, mins - 555)
            b_idx = offset // step_val
            b_start_min = 555 + b_idx * step_val
            bh, bm = divmod(min(b_start_min, 23 * 60 + 59), 60)
            bkey = (ts_ist.date(), b_idx, csym)
            bts = ts_ist.replace(hour=bh, minute=bm, second=0, microsecond=0)

        o = float(r["open"])
        h = float(r["high"])
        l = float(r["low"])
        c = float(r["close"])
        v = float(r["volume"] or 0.0)
        oi = float(r["open_interest"] or 0.0)

        cur = buckets.get(bkey)
        if cur is None:
            buckets[bkey] = {
                "timestamp": bts,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "open_interest": oi,
                "contract_symbol": csym,
            }
            bucket_order.append(bkey)
        else:
            if h > cur["high"]:
                cur["high"] = h
            if l < cur["low"]:
                cur["low"] = l
            cur["close"] = c
            cur["volume"] += v
            cur["open_interest"] = oi

    out = [buckets[k] for k in bucket_order]
    out.sort(key=lambda x: x["timestamp"])
    return out


def _load_raw_bars_with_warmup(
    symbol: str,
    timeframe: str,
    horizon: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[list[dict], int]:
    """Load chronological bars with indicator warmup prefix, returning `(all_bars, slice_start_idx)`.

    Every indicator is computed on `all_bars` (including warmup) and trading begins strictly at `slice_start_idx`.
    """
    tf_label, unit, step_val = parse_timeframe(timeframe)

    # Determine date window to query (+ generous warmup days for 250-bar slow MAs)
    if tf_label in _NATIVE_AGG_TIMEFRAMES:
        qs = (
            PredictionAggregateCandle.objects.using("prediction")
            .filter(
                future_contract__underlying__symbol=symbol,
                timeframe=tf_label,
                is_complete=True,
            )
            .select_related("future_contract")
            .order_by("timestamp")
        )
        rows = list(
            qs.values(
                "timestamp", "open", "high", "low", "close", "volume", "open_interest",
                "future_contract__symbol", "future_contract__expiry_date",
            )
        )
        ordered = _dedupe_active_contract(rows, "future_contract__expiry_date")
        all_bars = [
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
            for r in ordered[-16000:]
        ]
    else:
        # Custom timeframe (1m, 3m, 9m, 30m, 2h, 1w, etc.) -> load raw 1-minute candles!
        latest_row = (
            PredictionFutureCandle1m.objects.using("prediction")
            .filter(contract__underlying__symbol=symbol)
            .order_by("-timestamp")
            .values("timestamp")
            .first()
        )
        if not latest_row:
            return [], 0
        latest_dt = latest_row["timestamp"]
        if start_date and end_date:
            s_d = datetime.fromisoformat(start_date[:10]).date()
            e_d = datetime.fromisoformat(end_date[:10]).date()
            warmup_days = 45 if unit in ("d", "w") else (25 if step_val >= 30 else 12)
            fetch_start = datetime.combine(s_d - timedelta(days=warmup_days), datetime.min.time(), tzinfo=IST)
            fetch_end = datetime.combine(e_d + timedelta(days=1), datetime.min.time(), tzinfo=IST)
        else:
            h_days = HORIZON_DAYS.get(horizon, 31)
            warmup_days = 90 if unit == "w" else (45 if step_val >= 60 else (20 if step_val >= 15 else 10))
            fetch_start = latest_dt - timedelta(days=h_days + warmup_days)
            fetch_end = latest_dt + timedelta(days=1)

        qs1m = (
            PredictionFutureCandle1m.objects.using("prediction")
            .filter(
                contract__underlying__symbol=symbol,
                timestamp__gte=fetch_start,
                timestamp__lte=fetch_end,
            )
            .select_related("contract")
            .order_by("timestamp")
        )
        rows_1m = list(
            qs1m.values(
                "timestamp", "open", "high", "low", "close", "volume", "open_interest",
                "contract__symbol", "contract__expiry_date",
            )
        )
        ordered_1m = _dedupe_active_contract(rows_1m, "contract__expiry_date")
        all_bars = _resample_1m_rows(ordered_1m, unit, step_val)

    if not all_bars:
        return [], 0

    last_d = all_bars[-1]["timestamp"].astimezone(IST).date()
    if start_date and end_date:
        s_d = datetime.fromisoformat(start_date[:10]).date()
        e_d = datetime.fromisoformat(end_date[:10]).date()
        all_bars = [b for b in all_bars if b["timestamp"].astimezone(IST).date() <= e_d]
        slice_idx = next((i for i, b in enumerate(all_bars) if b["timestamp"].astimezone(IST).date() >= s_d), len(all_bars))
    else:
        days = HORIZON_DAYS.get(horizon, 31)
        if horizon == "1d":
            cutoff_d = last_d
        else:
            cutoff_d = last_d - timedelta(days=days)
        slice_idx = next((i for i, b in enumerate(all_bars) if b["timestamp"].astimezone(IST).date() >= cutoff_d), len(all_bars))

    return all_bars, slice_idx


def _load_futures_bars(
    symbol: str,
    timeframe: str,
    horizon: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:
    """Backward-compatible helper returning sliced bars for option strategy simulator & tests."""
    all_bars, slice_idx = _load_raw_bars_with_warmup(symbol, timeframe, horizon, start_date=start_date, end_date=end_date)
    return all_bars[slice_idx:]


def _load_option_buckets(symbol: str, start_ts: datetime, end_ts: datetime) -> dict:
    """Aggregate OptionChainSnapshot per IST snapshot for option-data & combined backtests."""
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
        min_exp = min(x["expiry_date"] for x in rows)
        near = [x for x in rows if x["expiry_date"] == min_exp]
        ce_oi = sum(float(x["open_interest"] or 0.0) for x in near if x["option_type"] == "CE")
        pe_oi = sum(float(x["open_interest"] or 0.0) for x in near if x["option_type"] == "PE")
        ce_vol = sum(float(x["volume"] or 0.0) for x in near if x["option_type"] == "CE")
        pe_vol = sum(float(x["volume"] or 0.0) for x in near if x["option_type"] == "PE")
        pcr = (pe_oi / ce_oi) if ce_oi > 0 else 1.0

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


# =============================================================================
# Precomputed Bar Arrays + Parameterized Signal Generation (Fast for Single & Grid Search!)
# =============================================================================

class _BarSeriesCache:
    """Holds NumPy arrays & memoized indicators for one `(symbol, timeframe, horizon)` slice."""

    def __init__(self, all_bars: list[dict], slice_idx: int, timeframe: str, snaps: list[dict] | None = None):
        self.all_bars = all_bars
        self.slice_idx = slice_idx
        self.timeframe = timeframe
        self.n = len(all_bars)
        self.open = np.array([b["open"] for b in all_bars], dtype=np.float64)
        self.high = np.array([b["high"] for b in all_bars], dtype=np.float64)
        self.low = np.array([b["low"] for b in all_bars], dtype=np.float64)
        self.close = np.array([b["close"] for b in all_bars], dtype=np.float64)
        self.volume = np.array([b["volume"] for b in all_bars], dtype=np.float64)
        self.oi = np.array([b["open_interest"] for b in all_bars], dtype=np.float64)
        self.contracts = [b["contract_symbol"] for b in all_bars]
        self.ts_ist = [b["timestamp"].astimezone(IST) for b in all_bars]
        self.day_keys = [t.strftime("%Y-%m-%d") for t in self.ts_ist]
        self.eod_flags = np.array(
            [t.hour == 15 and t.minute >= 15 for t in self.ts_ist],
            dtype=bool,
        )
        self.rollover_flags = np.zeros(self.n, dtype=bool)
        for i in range(1, self.n):
            if self.contracts[i] != self.contracts[i - 1]:
                self.rollover_flags[i] = True

        # Precompute futures price & OI delta %
        self.d_px_pct = np.zeros(self.n, dtype=np.float64)
        self.d_oi_pct = np.zeros(self.n, dtype=np.float64)
        for i in range(1, self.n):
            if not self.rollover_flags[i]:
                if self.close[i - 1] > 0:
                    self.d_px_pct[i] = (self.close[i] - self.close[i - 1]) / self.close[i - 1] * 100.0
                if self.oi[i - 1] > 0:
                    self.d_oi_pct[i] = (self.oi[i] - self.oi[i - 1]) / self.oi[i - 1] * 100.0

        # Align option snapshots once if provided
        self.snaps = snaps or []
        self.bar_pcr = np.full(self.n, np.nan, dtype=np.float64)
        self.bar_pcr_pct = np.full(self.n, np.nan, dtype=np.float64)
        self.bar_d_ce_oi = np.zeros(self.n, dtype=np.float64)
        self.bar_d_pe_oi = np.zeros(self.n, dtype=np.float64)
        self.bar_mp_dist = np.full(self.n, np.nan, dtype=np.float64)
        self.bar_ce_vol_share = np.full(self.n, np.nan, dtype=np.float64)
        if self.snaps:
            pcr_hist: list[float] = []
            prev_s = None
            for i in range(self.n):
                s = _nearest_snapshot(self.snaps, all_bars[i]["timestamp"])
                if s:
                    pcr = s["pcr"]
                    pcr_hist.append(pcr)
                    win = pcr_hist[-60:]
                    self.bar_pcr[i] = pcr
                    self.bar_pcr_pct[i] = sum(1 for x in win if x <= pcr) / len(win) * 100.0
                    if prev_s is not None:
                        self.bar_d_ce_oi[i] = s["ce_oi"] - prev_s["ce_oi"]
                        self.bar_d_pe_oi[i] = s["pe_oi"] - prev_s["pe_oi"]
                    if s["max_pain"] > 0:
                        self.bar_mp_dist[i] = (self.close[i] - s["max_pain"]) / s["max_pain"] * 100.0
                    tv = s["ce_vol"] + s["pe_vol"]
                    if tv > 0:
                        self.bar_ce_vol_share[i] = s["ce_vol"] / tv
                    prev_s = s

        self._memo: dict[tuple, object] = {}

    def ma(self, ma_type: str, period: int) -> np.ndarray:
        key = ("ma", ma_type, int(period))
        if key not in self._memo:
            self._memo[key] = _calc_sma(self.close, period) if ma_type == "sma" else _calc_ema(self.close, period)
        return self._memo[key]  # type: ignore[return-value]

    def rsi(self, period: int) -> np.ndarray:
        key = ("rsi", int(period))
        if key not in self._memo:
            self._memo[key] = _calc_rsi(self.close, period)
        return self._memo[key]  # type: ignore[return-value]

    def supertrend(self, period: int, mult: float) -> tuple[np.ndarray, np.ndarray]:
        key = ("st", int(period), round(float(mult), 3))
        if key not in self._memo:
            self._memo[key] = _calc_supertrend(self.high, self.low, self.close, period, mult)
        return self._memo[key]  # type: ignore[return-value]

    def kama(self, er_period: int, fast: int, slow: int) -> np.ndarray:
        key = ("kama", int(er_period), int(fast), int(slow))
        if key not in self._memo:
            self._memo[key] = _calc_kama(self.close, er_period, fast, slow)
        return self._memo[key]  # type: ignore[return-value]

    def mfi(self, period: int) -> np.ndarray:
        key = ("mfi", int(period))
        if key not in self._memo:
            self._memo[key] = _calc_mfi(self.high, self.low, self.close, self.volume, period)
        return self._memo[key]  # type: ignore[return-value]

    def macd(self, fast: int, slow: int, signal: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("macd", int(fast), int(slow), int(signal))
        if key not in self._memo:
            self._memo[key] = _calc_macd(self.close, fast, slow, signal)
        return self._memo[key]  # type: ignore[return-value]

    def bollinger(self, period: int, std_mult: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("bb", int(period), round(float(std_mult), 3))
        if key not in self._memo:
            self._memo[key] = _calc_bollinger(self.close, period, std_mult)
        return self._memo[key]  # type: ignore[return-value]

    def adx(self, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("adx", int(period))
        if key not in self._memo:
            self._memo[key] = _calc_adx(self.high, self.low, self.close, period)
        return self._memo[key]  # type: ignore[return-value]

    def vwap(self) -> np.ndarray:
        key = ("vwap",)
        if key not in self._memo:
            self._memo[key] = _calc_vwap(self.high, self.low, self.close, self.volume, self.day_keys)
        return self._memo[key]  # type: ignore[return-value]


def _indicator_vote_array(cache: _BarSeriesCache, ind_key: str, ip: dict) -> np.ndarray:
    """Compute a +1 / -1 / 0 signal array for a single indicator with custom parameters."""
    n = cache.n
    sig = np.zeros(n, dtype=np.int8)
    c = cache.close

    if ind_key == "ma_crossover":
        ma_type = str(ip.get("ma_type") or "ema").lower()
        fast = max(2, int(ip.get("ma_fast", 9)))
        slow = max(fast + 1, int(ip.get("ma_slow", 21)))
        f_arr = cache.ma(ma_type, fast)
        s_arr = cache.ma(ma_type, slow)
        valid = (~np.isnan(f_arr)) & (~np.isnan(s_arr))
        sig[valid & (f_arr > s_arr)] = 1
        sig[valid & (f_arr < s_arr)] = -1
        return sig

    if ind_key == "supertrend":
        dirs, _ = cache.supertrend(int(ip.get("st_period", 10)), float(ip.get("st_mult", 3.0)))
        return dirs

    if ind_key == "kama":
        k_arr = cache.kama(int(ip.get("kama_er", 10)), int(ip.get("kama_fast", 2)), int(ip.get("kama_slow", 30)))
        k_prev = np.roll(k_arr, 1)
        k_prev[0] = np.nan
        valid = (~np.isnan(k_arr)) & (~np.isnan(k_prev))
        sig[valid & (c > k_arr) & (k_arr >= k_prev)] = 1
        sig[valid & (c < k_arr) & (k_arr <= k_prev)] = -1
        return sig

    if ind_key == "mfi":
        mfi = cache.mfi(int(ip.get("mfi_period", 14)))
        ob = float(ip.get("mfi_ob", 80.0))
        os_lvl = float(ip.get("mfi_os", 20.0))
        valid = ~np.isnan(mfi)
        sig[valid & (mfi <= os_lvl)] = 1
        sig[valid & (mfi >= ob)] = -1
        return sig

    if ind_key == "rsi_trend":
        rsi = cache.rsi(int(ip.get("rsi_period", 14)))
        ob = float(ip.get("rsi_ob", 75.0))
        os_lvl = float(ip.get("rsi_os", 25.0))
        valid = ~np.isnan(rsi)
        sig[valid & (rsi >= 50.0) & (rsi <= ob)] = 1
        sig[valid & (rsi <= 50.0) & (rsi >= os_lvl)] = -1
        return sig

    if ind_key == "rsi":
        rsi = cache.rsi(int(ip.get("rsi_period", 14)))
        ob = float(ip.get("rsi_ob", 68.0))
        os_lvl = float(ip.get("rsi_os", 32.0))
        valid = ~np.isnan(rsi)
        sig[valid & (rsi <= os_lvl)] = 1
        sig[valid & (rsi >= ob)] = -1
        return sig

    if ind_key == "macd":
        _, _, hist = cache.macd(int(ip.get("macd_fast", 12)), int(ip.get("macd_slow", 26)), int(ip.get("macd_signal", 9)))
        h_prev = np.roll(hist, 1)
        h_prev[0] = np.nan
        valid = (~np.isnan(hist)) & (~np.isnan(h_prev))
        sig[valid & (hist > 0) & (hist >= h_prev)] = 1
        sig[valid & (hist < 0) & (hist <= h_prev)] = -1
        return sig

    if ind_key == "vwap":
        vw = cache.vwap()
        valid = ~np.isnan(vw)
        sig[valid & (c > vw)] = 1
        sig[valid & (c < vw)] = -1
        return sig

    if ind_key == "bollinger":
        _, u, l = cache.bollinger(int(ip.get("bb_period", 20)), float(ip.get("bb_std", 2.0)))
        valid = (~np.isnan(u)) & (~np.isnan(l))
        sig[valid & (c >= u * 0.998)] = 1
        sig[valid & (c <= l * 1.002)] = -1
        return sig

    if ind_key == "adx":
        adx, pdi, mdi = cache.adx(int(ip.get("adx_period", 14)))
        thresh = float(ip.get("adx_thresh", 22.0))
        valid = (~np.isnan(adx)) & (~np.isnan(pdi)) & (~np.isnan(mdi))
        sig[valid & (adx >= thresh) & (pdi > mdi)] = 1
        sig[valid & (adx >= thresh) & (mdi > pdi)] = -1
        return sig

    if ind_key == "fut_oi":
        oi_th = float(ip.get("oi_thresh_pct", 0.0))
        px_th = float(ip.get("px_thresh_pct", 0.0))
        sig[(cache.d_px_pct > px_th) & (cache.d_oi_pct > oi_th)] = 1
        sig[(cache.d_px_pct < -px_th) & (cache.d_oi_pct > oi_th)] = -1
        return sig

    if ind_key == "opt_pcr":
        pcr_hi = float(ip.get("pcr_high", 1.05))
        pcr_lo = float(ip.get("pcr_low", 0.80))
        valid = ~np.isnan(cache.bar_pcr)
        sig[valid & ((cache.bar_pcr >= pcr_hi) | (cache.bar_d_pe_oi > cache.bar_d_ce_oi))] = 1
        sig[valid & ((cache.bar_pcr <= pcr_lo) | (cache.bar_d_ce_oi > cache.bar_d_pe_oi))] = -1
        return sig

    return sig


def _build_strategy_signal_array(
    cache: _BarSeriesCache,
    *,
    category: str,
    strategy: str,
    indicator_params: dict | None = None,
    combo_indicators: list[str] | None = None,
    combo_mode: str = "all",
) -> tuple[np.ndarray, str]:
    """Compute vectorized +1/-1/0 target signal array for any bar-based category & strategy."""
    ip = indicator_params or {}
    n = cache.n
    sig = np.zeros(n, dtype=np.int8)
    c = cache.close

    if category == "technical":
        if strategy == "supertrend":
            p = int(ip.get("st_period", 10))
            m = float(ip.get("st_mult", 3.0))
            dirs, _ = cache.supertrend(p, m)
            return dirs, f"Supertrend({p},{m:g})"

        if strategy == "ma_crossover":
            mt = str(ip.get("ma_type") or "ema").lower()
            f = max(2, int(ip.get("ma_fast", 9)))
            s = max(f + 1, int(ip.get("ma_slow", 21)))
            return _indicator_vote_array(cache, "ma_crossover", {"ma_type": mt, "ma_fast": f, "ma_slow": s}), f"{mt.upper()}({f}/{s})"

        if strategy == "ema_crossover":
            f = max(2, int(ip.get("ma_fast", 9)))
            s = max(f + 1, int(ip.get("ma_slow", 21)))
            tr = max(s + 1, int(ip.get("ma_trend", 50)))
            ef = cache.ma("ema", f)
            es = cache.ma("ema", s)
            et = cache.ma("ema", tr)
            valid = (~np.isnan(ef)) & (~np.isnan(es)) & (~np.isnan(et))
            sig[valid & (ef > es) & (c > et)] = 1
            sig[valid & (ef < es) & (c < et)] = -1
            return sig, f"EMA({f}/{s}/{tr})"

        if strategy == "kama_trend":
            er = int(ip.get("kama_er", 10))
            kf = int(ip.get("kama_fast", 2))
            ks = int(ip.get("kama_slow", 30))
            return _indicator_vote_array(cache, "kama", {"kama_er": er, "kama_fast": kf, "kama_slow": ks}), f"KAMA({er},{kf},{ks})"

        if strategy == "mfi_reversion":
            mp = int(ip.get("mfi_period", 14))
            ob = float(ip.get("mfi_ob", 80.0))
            os_l = float(ip.get("mfi_os", 20.0))
            return _indicator_vote_array(cache, "mfi", {"mfi_period": mp, "mfi_ob": ob, "mfi_os": os_l}), f"MFI({mp},{os_l:g}/{ob:g})"

        if strategy == "rsi_mean_reversion":
            rp = int(ip.get("rsi_period", 14))
            ob = float(ip.get("rsi_ob", 68.0))
            os_l = float(ip.get("rsi_os", 32.0))
            return _indicator_vote_array(cache, "rsi", {"rsi_period": rp, "rsi_ob": ob, "rsi_os": os_l}), f"RSI({rp},{os_l:g}/{ob:g})"

        if strategy == "macd_crossover":
            mf = int(ip.get("macd_fast", 12))
            ms = int(ip.get("macd_slow", 26))
            msig = int(ip.get("macd_signal", 9))
            return _indicator_vote_array(cache, "macd", {"macd_fast": mf, "macd_slow": ms, "macd_signal": msig}), f"MACD({mf},{ms},{msig})"

        if strategy == "vwap_bollinger":
            bp = int(ip.get("bb_period", 20))
            bs = float(ip.get("bb_std", 2.0))
            vw = cache.vwap()
            _, u, l = cache.bollinger(bp, bs)
            valid = (~np.isnan(vw)) & (~np.isnan(u)) & (~np.isnan(l))
            sig[valid & (c > vw) & (c >= u * 0.998)] = 1
            sig[valid & (c < vw) & (c <= l * 1.002)] = -1
            return sig, f"VWAP+BB({bp},{bs:g})"

        if strategy == "adx_trend_filter":
            ap = int(ip.get("adx_period", 14))
            ath = float(ip.get("adx_thresh", 22.0))
            stp = int(ip.get("st_period", 10))
            stm = float(ip.get("st_mult", 3.0))
            adx, _, _ = cache.adx(ap)
            st_d, _ = cache.supertrend(stp, stm)
            ef = cache.ma("ema", int(ip.get("ma_fast", 9)))
            es = cache.ma("ema", int(ip.get("ma_slow", 21)))
            valid = (~np.isnan(adx)) & (~np.isnan(ef)) & (~np.isnan(es))
            sig[valid & (adx >= ath) & (st_d == 1) & (ef > es)] = 1
            sig[valid & (adx >= ath) & (st_d == -1) & (ef < es)] = -1
            return sig, f"ADX({ap}>={ath:g})+ST({stp},{stm:g})"

        if strategy == "multi_indicator":
            inds = [k for k in (combo_indicators or ["ma_crossover", "supertrend"]) if k in COMBO_INDICATORS]
            if not inds:
                inds = ["ma_crossover", "supertrend"]
            votes = np.stack([_indicator_vote_array(cache, k, ip) for k in inds], axis=0)
            k_cnt = len(inds)
            pos_sum = np.sum(votes == 1, axis=0)
            neg_sum = np.sum(votes == -1, axis=0)
            need = k_cnt if str(combo_mode).lower() == "all" else max(1, (k_cnt + 1) // 2)
            sig[pos_sum >= need] = 1
            sig[neg_sum >= need] = -1
            mode_lbl = "ALL" if need == k_cnt else f"{need}/{k_cnt}"
            desc_parts = []
            for k in inds:
                if k == "ma_crossover":
                    desc_parts.append(f"{str(ip.get('ma_type','ema')).upper()}({int(ip.get('ma_fast',9))}/{int(ip.get('ma_slow',21))})")
                elif k == "supertrend":
                    desc_parts.append(f"ST({int(ip.get('st_period',10))},{float(ip.get('st_mult',3.0)):g})")
                elif k == "kama":
                    desc_parts.append(f"KAMA({int(ip.get('kama_er',10))},{int(ip.get('kama_slow',30))})")
                elif k == "mfi":
                    desc_parts.append(f"MFI({int(ip.get('mfi_period',14))},{float(ip.get('mfi_os',20)):g}/{float(ip.get('mfi_ob',80)):g})")
                elif k == "rsi_trend":
                    desc_parts.append(f"RSI-T({int(ip.get('rsi_period',14))},{float(ip.get('rsi_os',25)):g}-{float(ip.get('rsi_ob',75)):g})")
                elif k == "rsi":
                    desc_parts.append(f"RSI({int(ip.get('rsi_period',14))},{float(ip.get('rsi_os',32)):g}/{float(ip.get('rsi_ob',68)):g})")
                else:
                    desc_parts.append(k.upper())
            return sig, f"Combo({mode_lbl}:{' + '.join(desc_parts)})"

    if category == "futures":
        oi_th = float(ip.get("oi_thresh_pct", 0.0))
        px_th = float(ip.get("px_thresh_pct", 0.0))
        if strategy == "long_short_buildup":
            sig[(cache.d_px_pct > px_th) & (cache.d_oi_pct > oi_th)] = 1
            sig[(cache.d_px_pct < -px_th) & (cache.d_oi_pct > oi_th)] = -1
            return sig, f"FutBuildup(px>{px_th:g}%,oi>{oi_th:g}%)"
        if strategy == "short_covering_unwinding":
            sig[(cache.d_px_pct > px_th) & (cache.d_oi_pct < -oi_th)] = 1
            sig[(cache.d_px_pct < -px_th) & (cache.d_oi_pct < -oi_th)] = -1
            return sig, f"FutCovUnw(px>{px_th:g}%,oi<-{oi_th:g}%)"
        if strategy == "oi_breakout":
            bo_oi = float(ip.get("oi_thresh_pct", 0.25))
            sig[(cache.d_oi_pct >= bo_oi) & (cache.d_px_pct > px_th)] = 1
            sig[(cache.d_oi_pct >= bo_oi) & (cache.d_px_pct < -px_th)] = -1
            return sig, f"OIBreakout(oi>={bo_oi:g}%)"

    if category == "option_data":
        valid = ~np.isnan(cache.bar_pcr)
        rsi_fb = cache.rsi(14)
        if strategy == "pcr_extremes":
            pcr_hi = float(ip.get("pcr_high", 1.15))
            pcr_lo = float(ip.get("pcr_low", 0.72))
            pct_hi = float(ip.get("pcr_pct_high", 72.0))
            pct_lo = float(ip.get("pcr_pct_low", 28.0))
            sig[valid & ((cache.bar_pcr_pct >= pct_hi) | (cache.bar_pcr >= pcr_hi))] = 1
            sig[valid & ((cache.bar_pcr_pct <= pct_lo) | (cache.bar_pcr <= pcr_lo))] = -1
            if not np.any(valid):
                sig[(~np.isnan(rsi_fb)) & (rsi_fb < 35.0)] = 1
                sig[(~np.isnan(rsi_fb)) & (rsi_fb > 65.0)] = -1
            return sig, f"PCR({pcr_lo:g}/{pcr_hi:g})"
        if strategy == "oi_buildup_flow":
            sig[valid & (cache.bar_d_pe_oi > cache.bar_d_ce_oi) & (cache.bar_d_pe_oi > 0)] = 1
            sig[valid & (cache.bar_d_ce_oi > cache.bar_d_pe_oi) & (cache.bar_d_ce_oi > 0)] = -1
            if not np.any(valid):
                sig[(~np.isnan(rsi_fb)) & (rsi_fb < 35.0)] = 1
                sig[(~np.isnan(rsi_fb)) & (rsi_fb > 65.0)] = -1
            return sig, "OptionOIFlow"
        if strategy == "max_pain_magnet":
            md = float(ip.get("mp_dist_pct", 0.65))
            v_mp = ~np.isnan(cache.bar_mp_dist)
            sig[v_mp & (cache.bar_mp_dist <= -md)] = 1
            sig[v_mp & (cache.bar_mp_dist >= md)] = -1
            if not np.any(v_mp):
                sig[(~np.isnan(rsi_fb)) & (rsi_fb < 35.0)] = 1
                sig[(~np.isnan(rsi_fb)) & (rsi_fb > 65.0)] = -1
            return sig, f"MaxPain(±{md:g}%)"
        if strategy == "option_volume_spike":
            vs = float(ip.get("vol_share_thresh", 0.58))
            v_vs = ~np.isnan(cache.bar_ce_vol_share)
            sig[v_vs & (cache.bar_ce_vol_share >= vs) & (cache.d_px_pct > 0)] = 1
            sig[v_vs & (cache.bar_ce_vol_share <= (1.0 - vs)) & (cache.d_px_pct < 0)] = -1
            if not np.any(v_vs):
                sig[(~np.isnan(rsi_fb)) & (rsi_fb < 35.0)] = 1
                sig[(~np.isnan(rsi_fb)) & (rsi_fb > 65.0)] = -1
            return sig, f"OptVolSpike({vs*100:.0f}%)"

    if category == "combined":
        opt_v = _indicator_vote_array(cache, "opt_pcr", ip)
        fut_v = np.where(cache.d_px_pct > 0, 1, np.where(cache.d_px_pct < 0, -1, 0))
        st_d, _ = cache.supertrend(int(ip.get("st_period", 10)), float(ip.get("st_mult", 3.0)))
        ef = cache.ma("ema", int(ip.get("ma_fast", 9)))
        es = cache.ma("ema", int(ip.get("ma_slow", 21)))
        tech_v = np.where((st_d == 1) & (ef > es), 1, np.where((st_d == -1) & (ef < es), -1, 0))
        score = opt_v + fut_v + tech_v
        need = 3 if strategy == "consensus_3of3" else 2
        sig[score >= need] = 1
        sig[score <= -need] = -1
        return sig, f"Consensus({need}/3)"

    return sig, strategy


def _simulate_signals_with_rollover_and_exits(
    cache: _BarSeriesCache,
    sig_arr: np.ndarray,
    *,
    symbol: str,
    strategy_label: str,
    round_trip_cost_pct: float,
    capital_inr: float,
    intraday_eod_exit: bool = False,
    exit_rule: str = "signal_flip",
    indicator_params: dict | None = None,
    record_trades: bool = True,
) -> tuple[list[dict], dict]:
    """Causal bar-by-bar simulator with REAL contract-rollover closing and KAMA/MFI exit rules.

    When `record_trades=False`, runs in ultra-fast mode for Grid Search Optimization!
    """
    ip = indicator_params or {}
    start_i = cache.slice_idx
    n = cache.n
    if n - start_i < 2:
        return [], {
            "total_trades": 0, "wins": 0, "gross_pnl_pct": 0.0, "cost_pnl_pct": 0.0,
            "net_pnl_pct": 0.0, "max_drawdown_pct": 0.0, "profit_factor": 0.0,
            "is_net_pnl_pct": 0.0, "oos_net_pnl_pct": 0.0,
        }

    use_kama_exit = exit_rule in ("kama_exit", "kama_or_mfi_exit", "kama_and_mfi_exit")
    use_mfi_exit = exit_rule in ("mfi_exit", "kama_or_mfi_exit", "kama_and_mfi_exit")
    kama_arr = cache.kama(
        int(ip.get("exit_kama_er", ip.get("kama_er", 10))),
        int(ip.get("exit_kama_fast", ip.get("kama_fast", 2))),
        int(ip.get("exit_kama_slow", ip.get("kama_slow", 30))),
    ) if use_kama_exit else None
    mfi_arr = cache.mfi(int(ip.get("exit_mfi_period", ip.get("mfi_period", 14)))) if use_mfi_exit else None
    mfi_exit_ob = float(ip.get("exit_mfi_ob", ip.get("mfi_ob", 80.0)))
    mfi_exit_os = float(ip.get("exit_mfi_os", ip.get("mfi_os", 20.0)))

    cost_rt = float(round_trip_cost_pct)
    is_daily_or_weekly = cache.timeframe in ("1d", "1w")
    oos_split_i = start_i + int((n - start_i) * 0.70)

    trades: list[dict] = []
    pos = 0
    entry_price = 0.0
    entry_idx = start_i
    entry_contract = ""
    entry_note = ""
    cooldown_dir = 0  # Prevents immediate re-entry on same bar after KAMA/MFI exit until signal resets

    cum_gross = 0.0
    cum_cost = 0.0
    cum_net = 0.0
    is_net = 0.0
    oos_net = 0.0
    peak_net = 0.0
    max_dd = 0.0
    wins = 0
    total_trades = 0
    win_sum = 0.0
    loss_sum = 0.0

    close_arr = cache.close
    open_arr = cache.open
    roll_arr = cache.rollover_flags
    eod_arr = cache.eod_flags

    def _book_trade(exit_i: int, exit_px: float, exit_reason: str, c_sym: str):
        nonlocal cum_gross, cum_cost, cum_net, is_net, oos_net, peak_net, max_dd, wins, total_trades, win_sum, loss_sum
        raw_ret = (exit_px - entry_price) / entry_price * 100.0
        gross_pct = raw_ret if pos == 1 else -raw_ret
        net_pct = gross_pct - cost_rt
        cum_gross += gross_pct
        cum_cost += cost_rt
        cum_net += net_pct
        if exit_i < oos_split_i:
            is_net += net_pct
        else:
            oos_net += net_pct
        if cum_net > peak_net:
            peak_net = cum_net
        dd = peak_net - cum_net
        if dd > max_dd:
            max_dd = dd
        total_trades += 1
        if net_pct > 0:
            wins += 1
            win_sum += net_pct
        else:
            loss_sum += abs(net_pct)

        if record_trades:
            t_in = cache.ts_ist[entry_idx]
            t_out = cache.ts_ist[exit_i]
            dur_h = max(0.0, (t_out - t_in).total_seconds() / 3600.0)
            dur_lbl = f"{dur_h/24.0:.1f}d" if dur_h >= 24.0 else (f"{dur_h:.1f}h" if dur_h >= 1.0 else f"{int(dur_h*60)}m")
            trades.append(
                {
                    "symbol": symbol,
                    "strategy": strategy_label,
                    "direction": "LONG" if pos == 1 else "SHORT",
                    "entry_time": t_in.strftime("%Y-%m-%d %H:%M IST"),
                    "exit_time": t_out.strftime("%Y-%m-%d %H:%M IST"),
                    "entry_price": round(float(entry_price), 2),
                    "exit_price": round(float(exit_px), 2),
                    "gross_pct": round(gross_pct, 4),
                    "cost_pct": round(cost_rt, 4),
                    "net_pct": round(net_pct, 4),
                    "cum_net_pct": round(cum_net, 4),
                    "net_inr": round(capital_inr * (net_pct / 100.0), 2),
                    "adjustments": f"Hold {dur_lbl} · {c_sym}",
                    "notes": f"Entry: {entry_note} | Exit: {exit_reason}",
                }
            )

    for i in range(start_i, n):
        # 1. Realistic Contract Rollover: NEVER blend prices across expiring & next futures contracts!
        if pos != 0 and i > start_i and roll_arr[i]:
            prev_i = i - 1
            old_c = entry_contract
            new_c = cache.contracts[i]
            _book_trade(prev_i, float(close_arr[prev_i]), f"Contract Rollover ({old_c} → {new_c})", old_c)
            # Re-open on the new contract at open price if signal remains same direction
            if int(sig_arr[i]) == pos:
                entry_price = float(open_arr[i])
                entry_idx = i
                entry_contract = new_c
                entry_note = f"Rollover Re-Entry ({new_c})"
            else:
                pos = 0
                entry_price = 0.0

        raw_sig = int(sig_arr[i])
        if cooldown_dir != 0 and raw_sig != cooldown_dir:
            cooldown_dir = 0

        target_sig = raw_sig
        exit_reason = f"{strategy_label} flip"

        # 2. Check dedicated KAMA / MFI Exit Rules while holding a position
        if pos != 0 and exit_rule != "signal_flip":
            # Hold position through neutral entry pauses (raw_sig == 0) so KAMA/MFI actually controls the exit/SL!
            if target_sig == 0:
                target_sig = pos
            kama_trig = False
            mfi_trig = False
            if use_kama_exit and kama_arr is not None and not np.isnan(kama_arr[i]):
                if pos == 1 and close_arr[i] < kama_arr[i]:
                    kama_trig = True
                elif pos == -1 and close_arr[i] > kama_arr[i]:
                    kama_trig = True
            if use_mfi_exit and mfi_arr is not None and not np.isnan(mfi_arr[i]):
                if pos == 1 and mfi_arr[i] >= mfi_exit_ob:
                    mfi_trig = True
                elif pos == -1 and mfi_arr[i] <= mfi_exit_os:
                    mfi_trig = True

            triggered = False
            if exit_rule == "kama_exit" and kama_trig:
                triggered = True
                exit_reason = f"KAMA Exit (Close {close_arr[i]:.1f} vs KAMA {kama_arr[i]:.1f})"
            elif exit_rule == "mfi_exit" and mfi_trig:
                triggered = True
                exit_reason = f"MFI Exit (MFI {mfi_arr[i]:.1f})"
            elif exit_rule == "kama_or_mfi_exit" and (kama_trig or mfi_trig):
                triggered = True
                parts = []
                if kama_trig:
                    parts.append(f"KAMA {kama_arr[i]:.1f}")
                if mfi_trig:
                    parts.append(f"MFI {mfi_arr[i]:.1f}")
                exit_reason = "Exit: " + " + ".join(parts)
            elif exit_rule == "kama_and_mfi_exit" and (kama_trig and mfi_trig):
                triggered = True
                exit_reason = f"KAMA ({kama_arr[i]:.1f}) + MFI ({mfi_arr[i]:.1f}) Exit"

            if triggered:
                target_sig = 0
                cooldown_dir = pos

        # Respect cooldown after a KAMA/MFI exit so we don't churn back in on the next bar
        if pos == 0 and cooldown_dir != 0 and target_sig == cooldown_dir:
            target_sig = 0

        # 3. Optional Intraday 15:15 square-off
        if intraday_eod_exit and not is_daily_or_weekly and eod_arr[i]:
            target_sig = 0
            exit_reason = "Intraday 15:15 EOD Square-Off"

        # 4. End of backtest window close
        if i == n - 1 and pos != 0:
            target_sig = 0
            exit_reason = "End of Window Close"

        if target_sig != pos:
            if pos != 0:
                _book_trade(i, float(close_arr[i]), exit_reason, entry_contract)
            if target_sig != 0 and i < n - 1:
                pos = target_sig
                entry_price = float(close_arr[i])
                entry_idx = i
                entry_contract = cache.contracts[i]
                entry_note = f"{strategy_label} {'LONG' if pos == 1 else 'SHORT'}"
            else:
                pos = 0
                entry_price = 0.0

    pf = round(win_sum / loss_sum, 2) if loss_sum > 1e-6 else (9.99 if win_sum > 0 else 0.0)
    summary = {
        "total_trades": total_trades,
        "wins": wins,
        "losses": total_trades - wins,
        "win_rate_pct": round(wins / total_trades * 100.0, 1) if total_trades else 0.0,
        "gross_pnl_pct": round(cum_gross, 3),
        "cost_pnl_pct": round(cum_cost, 3),
        "net_pnl_pct": round(cum_net, 3),
        "net_pnl_inr": round(capital_inr * (cum_net / 100.0), 2),
        "max_drawdown_pct": round(max_dd, 3),
        "profit_factor": pf,
        "is_net_pnl_pct": round(is_net, 3),
        "oos_net_pnl_pct": round(oos_net, 3),
    }
    return trades, summary


# =============================================================================
# Option Strategy Backtester (Straddle / Strangle / Condor / Butterfly + Adjustments)
# =============================================================================

def _run_option_strategy_backtest(
    *,
    symbol: str,
    strategy: str,
    adjustment: str,
    horizon: str,
    round_trip_cost_pct: float,
    capital_inr: float,
    timeframe: str = "15m",
    sl_pct: float = 35.0,
    target_pct: float = 55.0,
    breach_pct: float = 0.85,
    start_date: str | None = None,
    end_date: str | None = None,
    preloaded_bars: list[dict] | None = None,
    preloaded_snaps: list[dict] | None = None,
) -> list[dict]:
    """Simulate Option Strategies (Straddle/Strangle/Condor/Butterfly) WITH Adjustments on any intraday timeframe."""
    if preloaded_bars is not None:
        bars = preloaded_bars
    else:
        tf_use = timeframe if timeframe not in ("1d", "1w") else "15m"
        bars = _load_futures_bars(symbol, tf_use, horizon, start_date=start_date, end_date=end_date)
        if len(bars) < 4:
            bars = _load_futures_bars(symbol, "15m", horizon, start_date=start_date, end_date=end_date)
        if len(bars) < 4:
            bars = _load_futures_bars(symbol, "1h", horizon, start_date=start_date, end_date=end_date)
    if len(bars) < 2:
        return []

    by_day = defaultdict(list)
    for b in bars:
        by_day[b["timestamp"].astimezone(IST).date()].append(b)

    lot_size = LOT_SIZES.get(symbol, 100)
    ref_px = bars[-1]["close"]
    step = 100.0 if symbol == "BANKNIFTY" else (20.0 if ref_px > 1000 else (10.0 if ref_px > 300 else 5.0))
    snaps = preloaded_snaps if preloaded_snaps is not None else _load_option_buckets(symbol, bars[0]["timestamp"], bars[-1]["timestamp"])["snapshots"]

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
        iv0 = 0.16 if symbol == "BANKNIFTY" else 0.24
        dte0 = 10.0
        if snap0:
            dte0 = max(1.0, float((snap0["expiry_date"] - day).days))
            c0 = snap0["ce_by_k"].get(atm)
            if c0 and float(c0.get("implied_volatility") or 0.0) > 1.0:
                iv0 = float(c0["implied_volatility"]) / 100.0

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
        else:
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
            frac_day = idx / max(1, len(day_bars) - 1)
            dte_now = max(0.1, dte0 - 0.85 * frac_day)
            snap_now = _nearest_snapshot(snaps, b["timestamp"])

            open_pnl_pts = 0.0
            for lg in legs:
                if not lg["active"]:
                    continue
                cur_p = _quote(sp, lg["k"], lg["opt"], iv0, dte_now, snap_now)
                lg["cur_p"] = cur_p
                open_pnl_pts += (lg["entry_p"] - cur_p) if lg["side"] == "SELL" else (cur_p - lg["entry_p"])

            total_pts = realized_pts + open_pnl_pts
            move_pct = (sp - spot0) / spot0 * 100.0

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

            pnl_on_credit_pct = (total_pts / init_credit) * 100.0
            if pnl_on_credit_pct <= -abs(sl_pct):
                exit_b = b
                exit_reason = f"Combined SL hit ({pnl_on_credit_pct:.1f}%)"
                break
            if pnl_on_credit_pct >= abs(target_pct):
                exit_b = b
                exit_reason = f"Target Profit hit (+{pnl_on_credit_pct:.1f}%)"
                break

        final_open_pts = 0.0
        for lg in legs:
            if lg["active"]:
                cp = lg.get("cur_p", lg["entry_p"])
                final_open_pts += (lg["entry_p"] - cp) if lg["side"] == "SELL" else (cp - lg["entry_p"])
        gross_pts = realized_pts + final_open_pts

        margin_ref = max(capital_inr, spot0 * lot_size * 0.18)
        gross_inr = gross_pts * lot_size
        gross_pct = (gross_inr / margin_ref) * 100.0
        eff_cost_pct = cost_rt * (1.0 + 0.35 * adj_count)
        net_pct = gross_pct - eff_cost_pct
        cum_net_pct += net_pct
        net_inr = capital_inr * (net_pct / 100.0)

        trades.append(
            {
                "symbol": symbol,
                "strategy": strategy,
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
    exit_rule: str = "signal_flip",
    indicator_params: dict | None = None,
    combo_indicators: list[str] | None = None,
    combo_mode: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:
    all_bars, slice_idx = _load_raw_bars_with_warmup(symbol, timeframe, horizon, start_date=start_date, end_date=end_date)
    if len(all_bars) - slice_idx < 2:
        return []

    need_opts = category in ("option_data", "combined") or (
        strategy == "multi_indicator" and "opt_pcr" in (combo_indicators or [])
    )
    snaps = _load_option_buckets(symbol, all_bars[slice_idx]["timestamp"], all_bars[-1]["timestamp"])["snapshots"] if need_opts else []
    tf_label, _, _ = parse_timeframe(timeframe)
    cache = _BarSeriesCache(all_bars, slice_idx, tf_label, snaps=snaps)
    sig_arr, strat_label = _build_strategy_signal_array(
        cache,
        category=category,
        strategy=strategy,
        indicator_params=indicator_params,
        combo_indicators=combo_indicators,
        combo_mode=combo_mode,
    )
    trades, _ = _simulate_signals_with_rollover_and_exits(
        cache,
        sig_arr,
        symbol=symbol,
        strategy_label=strat_label,
        round_trip_cost_pct=round_trip_cost_pct,
        capital_inr=capital_inr,
        intraday_eod_exit=intraday_eod_exit,
        exit_rule=exit_rule,
        indicator_params=indicator_params,
        record_trades=True,
    )
    return trades


# =============================================================================
# Main Multi-Scenario Backtest Runner
# =============================================================================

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
    exit_rule: str = "signal_flip",
    indicator_params: dict | None = None,
    combo_indicators: list[str] | None = None,
    combo_mode: str = "all",
    per_scrip_strategies: dict[str, str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    save: bool = True,
    sqlite_path=None,
) -> dict:
    """Execute any of the 5 backtest scenarios with custom timeframe, KAMA/MFI exits, and rollover fidelity."""
    if category not in ("option_data", "futures", "technical", "option_strategy", "combined"):
        raise ValueError(f"Unsupported backtest category: {category}")
    tf_label, _, _ = parse_timeframe(timeframe)
    if exit_rule not in EXIT_RULES:
        exit_rule = "signal_flip"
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
                timeframe=tf_label,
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
                timeframe=tf_label,
                horizon=horizon,
                round_trip_cost_pct=cost_rt,
                capital_inr=cap,
                intraday_eod_exit=intraday_eod_exit,
                exit_rule=exit_rule,
                indicator_params=indicator_params,
                combo_indicators=combo_indicators,
                combo_mode=combo_mode,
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

    h_label = HORIZON_LABELS.get(horizon, horizon)
    exit_tag = f", exit={exit_rule}" if exit_rule != "signal_flip" else ""
    params = {
        "category": category,
        "strategy": strategy,
        "symbol": sym_upper,
        "timeframe": tf_label,
        "horizon": horizon,
        "horizon_label": h_label,
        "round_trip_cost_pct": cost_rt,
        "capital_inr": cap,
        "adjustment": adjustment,
        "sl_pct": sl_pct,
        "target_pct": target_pct,
        "breach_pct": breach_pct,
        "intraday_eod_exit": intraday_eod_exit,
        "exit_rule": exit_rule,
        "indicator_params": indicator_params or {},
        "combo_indicators": combo_indicators or [],
        "combo_mode": combo_mode,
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

    run_name = f"{sym_upper} · {category}/{strategy} (TF:{tf_label}, {h_label}{exit_tag}, cost {cost_rt}%)"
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


# =============================================================================
# Automated Multi-Timeframe & Parameter-Range Grid Search Optimizer (Top 5!)
# =============================================================================

def _expand_range(min_v: float, max_v: float, step_v: float, *, as_int: bool = True, floor_v: float | None = None, cap_n: int = 45) -> list:
    lo = float(min_v)
    hi = float(max_v)
    if floor_v is not None:
        lo = max(lo, floor_v)
        hi = max(hi, lo)
    if hi < lo:
        lo, hi = hi, lo
    st = max(1e-6, abs(float(step_v)))
    vals = []
    cur = lo
    while cur <= hi + 1e-9 and len(vals) < 500:
        vals.append(int(round(cur)) if as_int else round(cur, 3))
        cur += st
    if not vals:
        vals = [int(round(lo)) if as_int else round(lo, 3)]
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for v in vals:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    if len(uniq) > cap_n:
        idxs = np.linspace(0, len(uniq) - 1, cap_n).round().astype(int)
        uniq = [uniq[i] for i in sorted(set(idxs.tolist()))]
    return uniq


def _build_param_grid(category: str, strategy: str, param_ranges: dict, base_params: dict, combo_indicators: list[str] | None = None) -> list[dict]:
    """Generate list of parameter dicts to evaluate for the chosen category/strategy."""
    pr = param_ranges or {}
    bp = dict(base_params or {})

    def _rng(key, def_min, def_max, def_step, as_int=True, floor_v=None):
        cfg = pr.get(key)
        if isinstance(cfg, dict):
            return _expand_range(
                cfg.get("min", def_min),
                cfg.get("max", def_max),
                cfg.get("step", def_step),
                as_int=as_int,
                floor_v=floor_v,
            )
        if isinstance(cfg, list) and cfg:
            return cfg
        return _expand_range(def_min, def_max, def_step, as_int=as_int, floor_v=floor_v)

    combos: list[dict] = []

    if category == "technical":
        if strategy == "ma_crossover":
            ma_types = pr.get("ma_types") or [bp.get("ma_type", "ema")]
            fasts = _rng("ma_fast", 5, 50, 5, as_int=True, floor_v=2)
            slows = _rng("ma_slow", 15, 200, 15, as_int=True, floor_v=3)
            for mt, f, s in itertools.product(ma_types, fasts, slows):
                if f < s:
                    combos.append({**bp, "ma_type": mt, "ma_fast": f, "ma_slow": s})
        elif strategy == "ema_crossover":
            fasts = _rng("ma_fast", 5, 25, 4, as_int=True, floor_v=2)
            slows = _rng("ma_slow", 15, 60, 5, as_int=True, floor_v=3)
            trends = _rng("ma_trend", 40, 150, 20, as_int=True, floor_v=10)
            for f, s, tr in itertools.product(fasts, slows, trends):
                if f < s < tr:
                    combos.append({**bp, "ma_fast": f, "ma_slow": s, "ma_trend": tr})
        elif strategy == "supertrend":
            ps = _rng("st_period", 7, 21, 2, as_int=True, floor_v=3)
            ms = _rng("st_mult", 1.5, 4.5, 0.5, as_int=False, floor_v=0.5)
            for p, m in itertools.product(ps, ms):
                combos.append({**bp, "st_period": p, "st_mult": m})
        elif strategy == "kama_trend":
            ers = _rng("kama_er", 6, 20, 2, as_int=True, floor_v=2)
            fs = _rng("kama_fast", 2, 6, 2, as_int=True, floor_v=2)
            ss = _rng("kama_slow", 20, 50, 10, as_int=True, floor_v=8)
            for er, f, s in itertools.product(ers, fs, ss):
                if f < s:
                    combos.append({**bp, "kama_er": er, "kama_fast": f, "kama_slow": s})
        elif strategy == "mfi_reversion":
            ps = _rng("mfi_period", 8, 22, 2, as_int=True, floor_v=3)
            obs = _rng("mfi_ob", 70, 90, 5, as_int=False, floor_v=55)
            oss = _rng("mfi_os", 10, 35, 5, as_int=False, floor_v=5)
            for p, ob, os_l in itertools.product(ps, obs, oss):
                if os_l < ob - 15:
                    combos.append({**bp, "mfi_period": p, "mfi_ob": ob, "mfi_os": os_l})
        elif strategy == "rsi_mean_reversion":
            ps = _rng("rsi_period", 7, 21, 2, as_int=True, floor_v=3)
            obs = _rng("rsi_ob", 65, 85, 5, as_int=False, floor_v=55)
            oss = _rng("rsi_os", 15, 35, 5, as_int=False, floor_v=5)
            for p, ob, os_l in itertools.product(ps, obs, oss):
                if os_l < ob - 15:
                    combos.append({**bp, "rsi_period": p, "rsi_ob": ob, "rsi_os": os_l})
        elif strategy == "macd_crossover":
            fs = _rng("macd_fast", 6, 16, 2, as_int=True, floor_v=2)
            ss = _rng("macd_slow", 18, 36, 4, as_int=True, floor_v=6)
            sigs = _rng("macd_signal", 5, 13, 2, as_int=True, floor_v=2)
            for f, s, sg in itertools.product(fs, ss, sigs):
                if f < s:
                    combos.append({**bp, "macd_fast": f, "macd_slow": s, "macd_signal": sg})
        elif strategy == "vwap_bollinger":
            ps = _rng("bb_period", 12, 30, 3, as_int=True, floor_v=5)
            sds = _rng("bb_std", 1.5, 3.0, 0.5, as_int=False, floor_v=0.5)
            for p, sd in itertools.product(ps, sds):
                combos.append({**bp, "bb_period": p, "bb_std": sd})
        elif strategy == "adx_trend_filter":
            aths = _rng("adx_thresh", 16, 32, 4, as_int=False, floor_v=10)
            stps = _rng("st_period", 7, 17, 2, as_int=True, floor_v=3)
            stms = _rng("st_mult", 2.0, 4.0, 0.5, as_int=False, floor_v=1.0)
            for ath, p, m in itertools.product(aths, stps, stms):
                combos.append({**bp, "adx_thresh": ath, "st_period": p, "st_mult": m})
        elif strategy == "multi_indicator":
            inds = set(combo_indicators or ["ma_crossover", "supertrend"])
            axes = []
            if "ma_crossover" in inds:
                fasts = _rng("ma_fast", 5, 45, 10, as_int=True, floor_v=2)
                slows = _rng("ma_slow", 20, 120, 20, as_int=True, floor_v=5)
                axes.append([("ma", f, s) for f, s in itertools.product(fasts, slows) if f < s][:25])
            if "supertrend" in inds:
                ps = _rng("st_period", 7, 17, 3, as_int=True, floor_v=3)
                ms = _rng("st_mult", 2.0, 4.0, 0.5, as_int=False, floor_v=1.0)
                axes.append([("st", p, m) for p, m in itertools.product(ps, ms)][:15])
            if "kama" in inds:
                ers = _rng("kama_er", 8, 18, 5, as_int=True, floor_v=2)
                ss = _rng("kama_slow", 20, 40, 10, as_int=True, floor_v=8)
                axes.append([("kama", er, s) for er, s in itertools.product(ers, ss)][:12])
            if "mfi" in inds:
                ps = _rng("mfi_period", 10, 18, 4, as_int=True, floor_v=3)
                obs = _rng("mfi_ob", 75, 85, 5, as_int=False, floor_v=55)
                oss = _rng("mfi_os", 15, 25, 5, as_int=False, floor_v=5)
                axes.append([("mfi", p, ob, os_l) for p, ob, os_l in itertools.product(ps, obs, oss) if os_l < ob - 15][:12])
            if "rsi" in inds or "rsi_trend" in inds:
                ps = _rng("rsi_period", 10, 18, 4, as_int=True, floor_v=3)
                obs = _rng("rsi_ob", 65, 80, 5, as_int=False, floor_v=55)
                oss = _rng("rsi_os", 20, 35, 5, as_int=False, floor_v=5)
                axes.append([("rsi", p, ob, os_l) for p, ob, os_l in itertools.product(ps, obs, oss) if os_l < ob - 15][:12])
            if not axes:
                combos.append(bp)
            else:
                for prod in itertools.product(*axes):
                    item = dict(bp)
                    for part in prod:
                        tag = part[0]
                        if tag == "ma":
                            item["ma_fast"], item["ma_slow"] = part[1], part[2]
                        elif tag == "st":
                            item["st_period"], item["st_mult"] = part[1], part[2]
                        elif tag == "kama":
                            item["kama_er"], item["kama_slow"] = part[1], part[2]
                        elif tag == "mfi":
                            item["mfi_period"], item["mfi_ob"], item["mfi_os"] = part[1], part[2], part[3]
                        elif tag == "rsi":
                            item["rsi_period"], item["rsi_ob"], item["rsi_os"] = part[1], part[2], part[3]
                    combos.append(item)

    elif category == "futures":
        ois = _rng("oi_thresh_pct", 0.0, 1.0, 0.2, as_int=False, floor_v=0.0)
        pxs = _rng("px_thresh_pct", 0.0, 0.5, 0.1, as_int=False, floor_v=0.0)
        for oi_t, px_t in itertools.product(ois, pxs):
            combos.append({**bp, "oi_thresh_pct": oi_t, "px_thresh_pct": px_t})

    elif category == "option_data":
        if strategy == "max_pain_magnet":
            mds = _rng("mp_dist_pct", 0.3, 1.5, 0.2, as_int=False, floor_v=0.1)
            for md in mds:
                combos.append({**bp, "mp_dist_pct": md})
        elif strategy == "option_volume_spike":
            vss = _rng("vol_share_thresh", 0.52, 0.68, 0.04, as_int=False, floor_v=0.51)
            for vs in vss:
                combos.append({**bp, "vol_share_thresh": vs})
        else:
            his = _rng("pcr_high", 1.0, 1.35, 0.05, as_int=False, floor_v=0.9)
            los = _rng("pcr_low", 0.60, 0.90, 0.05, as_int=False, floor_v=0.4)
            for hi, lo in itertools.product(his, los):
                if lo < hi - 0.1:
                    combos.append({**bp, "pcr_high": hi, "pcr_low": lo})

    elif category == "combined":
        stps = _rng("st_period", 7, 17, 3, as_int=True, floor_v=3)
        stms = _rng("st_mult", 2.0, 4.0, 0.5, as_int=False, floor_v=1.0)
        pcr_hs = _rng("pcr_high", 1.0, 1.25, 0.1, as_int=False, floor_v=0.9)
        for p, m, ph in itertools.product(stps, stms, pcr_hs):
            combos.append({**bp, "st_period": p, "st_mult": m, "pcr_high": ph})

    return combos or [bp]


def optimize_backtest_grid(
    *,
    category: str = "technical",
    strategy: str = "ma_crossover",
    symbol: str = "BANKNIFTY",
    timeframes: list[str] | None = None,
    horizon: str = "3m",
    round_trip_cost_pct: float = 0.11,
    capital_inr: float = 200000.0,
    intraday_eod_exit: bool = False,
    exit_rules: list[str] | None = None,
    combo_indicators: list[str] | None = None,
    combo_mode: str = "all",
    param_ranges: dict | None = None,
    base_params: dict | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    top_k: int = 5,
    min_trades: int = 3,
    max_evaluations: int = 3000,
) -> dict:
    """Evaluate parameter ranges across multiple timeframes & exit rules and return Top-K best combinations."""
    if category not in ("option_data", "futures", "technical", "option_strategy", "combined"):
        raise ValueError(f"Unsupported category: {category}")
    sym_upper = str(symbol or "BANKNIFTY").upper().strip()
    if sym_upper == "ALL":
        sym_upper = "BANKNIFTY"
    if sym_upper not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym_upper}")

    cost_rt = max(0.0, min(2.0, float(round_trip_cost_pct)))
    cap = max(10000.0, float(capital_inr))
    raw_tfs = timeframes or ["5m", "15m", "30m", "1h", "1d"]
    parsed_tfs = []
    for t in raw_tfs:
        lbl, _, _ = parse_timeframe(t)
        if lbl not in parsed_tfs:
            parsed_tfs.append(lbl)
    if not parsed_tfs:
        parsed_tfs = ["15m", "1h"]

    results = []
    total_space = 0
    evaluated = 0

    if category == "option_strategy":
        pr = param_ranges or {}
        adjs = pr.get("adjustments") or ["none", "roll_untested_to_iron_fly", "shift_wings_butterfly", "leg_sl_trail"]
        sls = _expand_range(pr.get("sl_pct", {}).get("min", 25), pr.get("sl_pct", {}).get("max", 55), pr.get("sl_pct", {}).get("step", 15), as_int=False, floor_v=10)
        tgs = _expand_range(pr.get("target_pct", {}).get("min", 35), pr.get("target_pct", {}).get("max", 75), pr.get("target_pct", {}).get("step", 20), as_int=False, floor_v=15)
        brs = _expand_range(pr.get("breach_pct", {}).get("min", 0.6), pr.get("breach_pct", {}).get("max", 1.4), pr.get("breach_pct", {}).get("step", 0.4), as_int=False, floor_v=0.2)
        intraday_tfs = [t for t in parsed_tfs if t not in ("1d", "1w")] or ["15m"]

        grid = list(itertools.product(intraday_tfs, adjs, sls, tgs, brs))
        total_space = len(grid)
        if len(grid) > max_evaluations:
            idxs = np.linspace(0, len(grid) - 1, max_evaluations).round().astype(int)
            grid = [grid[i] for i in sorted(set(idxs.tolist()))]

        # Preload bars & snaps once per timeframe!
        tf_cache = {}
        for tf in intraday_tfs:
            b_list = _load_futures_bars(sym_upper, tf, horizon, start_date=start_date, end_date=end_date)
            snaps = _load_option_buckets(sym_upper, b_list[0]["timestamp"], b_list[-1]["timestamp"])["snapshots"] if b_list else []
            tf_cache[tf] = (b_list, snaps)

        for tf, adj, sl, tg, br in grid:
            b_list, snaps = tf_cache[tf]
            if len(b_list) < 2:
                continue
            evaluated += 1
            tr = _run_option_strategy_backtest(
                symbol=sym_upper,
                strategy=strategy,
                adjustment=adj,
                horizon=horizon,
                timeframe=tf,
                round_trip_cost_pct=cost_rt,
                capital_inr=cap,
                sl_pct=sl,
                target_pct=tg,
                breach_pct=br,
                preloaded_bars=b_list,
                preloaded_snaps=snaps,
            )
            n_t = len(tr)
            if n_t == 0:
                continue
            wins = sum(1 for x in tr if x["net_pct"] > 0)
            net_p = sum(x["net_pct"] for x in tr)
            gross_p = sum(x["gross_pct"] for x in tr)
            split = int(n_t * 0.7)
            is_p = sum(x["net_pct"] for x in tr[:split])
            oos_p = sum(x["net_pct"] for x in tr[split:])
            cum = 0.0
            pk = 0.0
            mdd = 0.0
            ws = 0.0
            ls = 0.0
            for x in tr:
                cum += x["net_pct"]
                pk = max(pk, cum)
                mdd = max(mdd, pk - cum)
                if x["net_pct"] > 0:
                    ws += x["net_pct"]
                else:
                    ls += abs(x["net_pct"])
            pf = round(ws / ls, 2) if ls > 1e-6 else (9.99 if ws > 0 else 0.0)
            score = 0.55 * net_p + 0.45 * oos_p - 0.35 * mdd
            results.append(
                {
                    "timeframe": tf,
                    "exit_rule": adj,
                    "params_label": f"Adj={adj} | SL={sl:g}% | TG={tg:g}% | Breach={br:g}%",
                    "net_pnl_pct": round(net_p, 3),
                    "gross_pnl_pct": round(gross_p, 3),
                    "net_pnl_inr": round(cap * (net_p / 100.0), 2),
                    "is_net_pnl_pct": round(is_p, 3),
                    "oos_net_pnl_pct": round(oos_p, 3),
                    "total_trades": n_t,
                    "win_rate_pct": round(wins / n_t * 100.0, 1),
                    "profit_factor": pf,
                    "max_drawdown_pct": round(mdd, 3),
                    "score": round(score, 3),
                    "apply_payload": {
                        "category": category,
                        "strategy": strategy,
                        "symbol": sym_upper,
                        "timeframe": tf,
                        "horizon": horizon,
                        "round_trip_cost_pct": cost_rt,
                        "capital_inr": cap,
                        "adjustment": adj,
                        "sl_pct": sl,
                        "target_pct": tg,
                        "breach_pct": br,
                    },
                }
            )
    else:
        ex_list = [e for e in (exit_rules or ["signal_flip"]) if e in EXIT_RULES] or ["signal_flip"]
        param_grid = _build_param_grid(category, strategy, param_ranges or {}, base_params or {}, combo_indicators=combo_indicators)
        full_grid = list(itertools.product(parsed_tfs, ex_list, param_grid))
        total_space = len(full_grid)
        if len(full_grid) > max_evaluations:
            idxs = np.linspace(0, len(full_grid) - 1, max_evaluations).round().astype(int)
            full_grid = [full_grid[i] for i in sorted(set(idxs.tolist()))]

        # Preload bar series cache once per timeframe
        need_opts = category in ("option_data", "combined") or (
            strategy == "multi_indicator" and "opt_pcr" in (combo_indicators or [])
        )
        tf_caches: dict[str, _BarSeriesCache] = {}
        for tf in parsed_tfs:
            bars, s_idx = _load_raw_bars_with_warmup(sym_upper, tf, horizon, start_date=start_date, end_date=end_date)
            if len(bars) - s_idx >= 3:
                snaps = _load_option_buckets(sym_upper, bars[s_idx]["timestamp"], bars[-1]["timestamp"])["snapshots"] if need_opts else []
                tf_caches[tf] = _BarSeriesCache(bars, s_idx, tf, snaps=snaps)

        for tf, ex_rule, ip in full_grid:
            cache = tf_caches.get(tf)
            if cache is None:
                continue
            evaluated += 1
            sig_arr, strat_label = _build_strategy_signal_array(
                cache,
                category=category,
                strategy=strategy,
                indicator_params=ip,
                combo_indicators=combo_indicators,
                combo_mode=combo_mode,
            )
            _, summary = _simulate_signals_with_rollover_and_exits(
                cache,
                sig_arr,
                symbol=sym_upper,
                strategy_label=strat_label,
                round_trip_cost_pct=cost_rt,
                capital_inr=cap,
                intraday_eod_exit=intraday_eod_exit,
                exit_rule=ex_rule,
                indicator_params=ip,
                record_trades=False,
            )
            if summary["total_trades"] == 0:
                continue
            score = (
                0.55 * summary["net_pnl_pct"]
                + 0.45 * summary["oos_net_pnl_pct"]
                - 0.35 * summary["max_drawdown_pct"]
            )
            ex_short = ex_rule.replace("_", " ").upper()
            results.append(
                {
                    "timeframe": tf,
                    "exit_rule": ex_rule,
                    "params_label": f"{strat_label} | Exit: {ex_short}",
                    "net_pnl_pct": summary["net_pnl_pct"],
                    "gross_pnl_pct": summary["gross_pnl_pct"],
                    "net_pnl_inr": summary["net_pnl_inr"],
                    "is_net_pnl_pct": summary["is_net_pnl_pct"],
                    "oos_net_pnl_pct": summary["oos_net_pnl_pct"],
                    "total_trades": summary["total_trades"],
                    "win_rate_pct": summary["win_rate_pct"],
                    "profit_factor": summary["profit_factor"],
                    "max_drawdown_pct": summary["max_drawdown_pct"],
                    "score": round(score, 3),
                    "apply_payload": {
                        "category": category,
                        "strategy": strategy,
                        "symbol": sym_upper,
                        "timeframe": tf,
                        "horizon": horizon,
                        "round_trip_cost_pct": cost_rt,
                        "capital_inr": cap,
                        "intraday_eod_exit": intraday_eod_exit,
                        "exit_rule": ex_rule,
                        "indicator_params": ip,
                        "combo_indicators": combo_indicators or [],
                        "combo_mode": combo_mode,
                    },
                }
            )

    eligible = [r for r in results if r["total_trades"] >= max(1, int(min_trades))]
    if not eligible:
        eligible = results
    eligible.sort(key=lambda r: (r["score"], r["net_pnl_pct"], r["profit_factor"]), reverse=True)
    top_rows = eligible[: max(1, min(20, int(top_k)))]
    for rank, row in enumerate(top_rows, start=1):
        row["rank"] = rank

    return {
        "status": "ok",
        "symbol": sym_upper,
        "category": category,
        "strategy": strategy,
        "horizon": horizon,
        "horizon_label": HORIZON_LABELS.get(horizon, horizon),
        "timeframes_tested": parsed_tfs,
        "total_combinations_space": total_space,
        "evaluated_combinations": evaluated,
        "valid_results_count": len(results),
        "min_trades_filter": min_trades,
        "top_results": top_rows,
    }
