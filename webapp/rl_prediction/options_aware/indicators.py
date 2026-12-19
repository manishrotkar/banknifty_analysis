"""Independent causal technical and candlestick indicators for PPO v2."""

import numpy as np


def ema_series(values, period):
    """Calculate causal exponential moving average."""
    if period < 1:
        raise ValueError("period must be at least 1")

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    seed = float(np.mean(arr[:period]))
    out[period - 1] = seed
    alpha = 2.0 / (period + 1.0)
    for i in range(period, n):
        seed = alpha * float(arr[i]) + (1.0 - alpha) * seed
        out[i] = seed
    return out


def rsi_series(values, period=14):
    """Calculate causal Wilder's RSI."""
    if period < 1:
        raise ValueError("period must be at least 1")

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out

    changes = np.diff(arr)
    avg_gain = float(np.mean(np.maximum(changes[:period], 0.0)))
    avg_loss = float(np.mean(np.maximum(-changes[:period], 0.0)))

    def _rsi(gain, loss):
        if loss == 0.0:
            return 100.0 if gain > 0.0 else 50.0
        return 100.0 - (100.0 / (1.0 + gain / loss))

    out[period] = _rsi(avg_gain, avg_loss)
    for i in range(period + 1, n):
        change = float(changes[i - 1])
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        avg_gain = ((avg_gain * (period - 1)) + gain) / period
        avg_loss = ((avg_loss * (period - 1)) + loss) / period
        out[i] = _rsi(avg_gain, avg_loss)
    return out


def supertrend_series(highs, lows, closes, period=10, multiplier=3.0):
    """Calculate causal Supertrend using Wilder ATR.

    Returns (directions, values) where directions are +1.0 (UP), -1.0 (DOWN),
    or 0.0 during warmup.
    """
    if period < 1 or multiplier <= 0:
        raise ValueError("period and multiplier must be positive")

    h = np.asarray(highs, dtype=np.float64)
    l = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    n = len(c)

    directions = np.zeros(n, dtype=np.float64)
    values = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return directions, values

    tr = np.empty(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))

    atr = np.full(n, np.nan, dtype=np.float64)
    atr[period - 1] = float(np.mean(tr[:period]))
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    final_upper = np.full(n, np.nan, dtype=np.float64)
    final_lower = np.full(n, np.nan, dtype=np.float64)

    for i in range(period - 1, n):
        mid = (h[i] + l[i]) / 2.0
        basic_upper = mid + multiplier * atr[i]
        basic_lower = mid - multiplier * atr[i]

        if i == period - 1:
            final_upper[i] = basic_upper
            final_lower[i] = basic_lower
            directions[i] = 1.0 if c[i] >= mid else -1.0
        else:
            final_upper[i] = (
                basic_upper
                if basic_upper < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]
                else final_upper[i - 1]
            )
            final_lower[i] = (
                basic_lower
                if basic_lower > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]
                else final_lower[i - 1]
            )
            prev_dir = directions[i - 1]
            if prev_dir < 0:
                directions[i] = 1.0 if c[i] > final_upper[i] else -1.0
            else:
                directions[i] = -1.0 if c[i] < final_lower[i] else 1.0

        values[i] = final_lower[i] if directions[i] > 0 else final_upper[i]

    return directions, values


def compute_technical_and_candle_features(ohlc_matrix, volume_ratios):
    """Build 12 causal technical + candlestick/volume-confirmation features."""
    o = np.asarray(ohlc_matrix[:, 0], dtype=np.float64)
    h = np.asarray(ohlc_matrix[:, 1], dtype=np.float64)
    l = np.asarray(ohlc_matrix[:, 2], dtype=np.float64)
    c = np.asarray(ohlc_matrix[:, 3], dtype=np.float64)
    vr = np.asarray(volume_ratios, dtype=np.float64)
    n = len(c)

    rsi14 = rsi_series(c, period=14)
    st_dir, st_val = supertrend_series(h, l, c, period=10, multiplier=3.0)
    ema9 = ema_series(c, 9)
    ema21 = ema_series(c, 21)
    ema50 = ema_series(c, 50)

    out = np.zeros((n, 12), dtype=np.float64)

    for i in range(n):
        rsi_val = rsi14[i]
        rsi_norm = (rsi_val - 50.0) / 50.0 if np.isfinite(rsi_val) else 0.0
        rsi_ob = float(np.isfinite(rsi_val) and rsi_val >= 80.0)
        rsi_os = float(np.isfinite(rsi_val) and rsi_val <= 20.0)

        st_d = float(st_dir[i])
        st_dist = (
            (c[i] - st_val[i]) / c[i] * 100.0
            if np.isfinite(st_val[i]) and c[i] > 0
            else 0.0
        )
        ema_trend = (
            (ema9[i] - ema21[i]) / c[i] * 100.0
            if np.isfinite(ema9[i]) and np.isfinite(ema21[i]) and c[i] > 0
            else 0.0
        )
        ema50_dist = (
            (c[i] - ema50[i]) / c[i] * 100.0
            if np.isfinite(ema50[i]) and c[i] > 0
            else 0.0
        )

        rng = h[i] - l[i]
        if rng > 0:
            body_ratio = (c[i] - o[i]) / rng
            upper_wick = (h[i] - max(o[i], c[i])) / rng
            lower_wick = (min(o[i], c[i]) - l[i]) / rng
        else:
            body_ratio = 0.0
            upper_wick = 0.0
            lower_wick = 0.0

        vol_ok = vr[i] >= 1.2 if np.isfinite(vr[i]) else False
        abs_body = abs(c[i] - o[i])
        small_body = rng > 0 and abs_body <= 0.35 * rng

        bull_engulf = (
            i >= 1
            and c[i - 1] < o[i - 1]
            and c[i] > o[i]
            and o[i] <= c[i - 1]
            and c[i] >= o[i - 1]
        )
        bull_pin = (
            rng > 0
            and small_body
            and (min(o[i], c[i]) - l[i]) >= 2.0 * max(abs_body, 1e-6)
            and (h[i] - max(o[i], c[i])) <= 0.20 * rng
            and c[i] >= l[i] + 0.60 * rng
        )
        bear_engulf = (
            i >= 1
            and c[i - 1] > o[i - 1]
            and c[i] < o[i]
            and o[i] >= c[i - 1]
            and c[i] <= o[i - 1]
        )
        bear_pin = (
            rng > 0
            and small_body
            and (h[i] - max(o[i], c[i])) >= 2.0 * max(abs_body, 1e-6)
            and (min(o[i], c[i]) - l[i]) <= 0.20 * rng
            and c[i] <= h[i] - 0.60 * rng
        )

        out[i] = [
            rsi_norm,
            rsi_ob,
            rsi_os,
            st_d,
            st_dist,
            ema_trend,
            ema50_dist,
            body_ratio,
            upper_wick,
            lower_wick,
            float(vol_ok and (bull_engulf or bull_pin)),
            float(vol_ok and (bear_engulf or bear_pin)),
        ]

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
