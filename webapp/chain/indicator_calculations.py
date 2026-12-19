
"""Pure-Python technical indicators for OHLC candle sequences.

Input candles must be in chronological order.
This module does not access or modify any database.
"""


def ema(values, period):
    """Calculate the exponential moving average."""
    if period < 1:
        raise ValueError("period must be at least 1")

    values = [float(v) for v in values]
    result = [None] * len(values)

    if len(values) < period:
        return result

    seed = sum(values[:period]) / period
    result[period - 1] = seed
    alpha = 2.0 / (period + 1)

    for i in range(period, len(values)):
        seed = alpha * values[i] + (1.0 - alpha) * seed
        result[i] = seed

    return result


def rsi(values, period=14):
    """Calculate Wilder's RSI using average gains and losses."""
    if period < 1:
        raise ValueError("period must be at least 1")

    values = [float(v) for v in values]
    result = [None] * len(values)

    if len(values) <= period:
        return result

    changes = [values[i] - values[i - 1]
               for i in range(1, len(values))]

    avg_gain = sum(max(change, 0.0)
                   for change in changes[:period]) / period
    avg_loss = sum(max(-change, 0.0)
                   for change in changes[:period]) / period

    def calculate_rsi(gain, loss):
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        return 100.0 - (100.0 / (1.0 + gain / loss))

    result[period] = calculate_rsi(avg_gain, avg_loss)

    for i in range(period + 1, len(values)):
        change = changes[i - 1]
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        avg_gain = ((avg_gain * (period - 1)) + gain) / period
        avg_loss = ((avg_loss * (period - 1)) + loss) / period

        result[i] = calculate_rsi(avg_gain, avg_loss)

    return result


def supertrend(highs, lows, closes, period=10, multiplier=3.0):
    """Calculate Supertrend using Wilder ATR and final bands.

    Returns a list of dictionaries containing:
      atr, upper_band, lower_band, value, direction

    direction is "UP", "DOWN", or None before the indicator is ready.
    """
    if period < 1 or multiplier <= 0:
        raise ValueError("period must be positive and multiplier must be positive")

    highs = [float(v) for v in highs]
    lows = [float(v) for v in lows]
    closes = [float(v) for v in closes]

    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs, lows and closes must have equal lengths")

    n = len(closes)
    true_ranges = [None] * n
    atr_values = [None] * n

    for i in range(n):
        if i == 0:
            true_ranges[i] = highs[i] - lows[i]
        else:
            true_ranges[i] = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )

    if n < period:
        return [{
            "atr": None, "upper_band": None, "lower_band": None,
            "value": None, "direction": None
        } for _ in range(n)]

    atr_values[period - 1] = sum(true_ranges[:period]) / period

    for i in range(period, n):
        atr_values[i] = (
            atr_values[i - 1] * (period - 1) + true_ranges[i]
        ) / period

    final_upper = [None] * n
    final_lower = [None] * n
    trend_values = [None] * n
    directions = [None] * n

    for i in range(period - 1, n):
        midpoint = (highs[i] + lows[i]) / 2.0
        basic_upper = midpoint + multiplier * atr_values[i]
        basic_lower = midpoint - multiplier * atr_values[i]

        if i == period - 1:
            final_upper[i] = basic_upper
            final_lower[i] = basic_lower
            directions[i] = "UP" if closes[i] >= midpoint else "DOWN"
        else:
            final_upper[i] = (
                basic_upper
                if basic_upper < final_upper[i - 1]
                or closes[i - 1] > final_upper[i - 1]
                else final_upper[i - 1]
            )
            final_lower[i] = (
                basic_lower
                if basic_lower > final_lower[i - 1]
                or closes[i - 1] < final_lower[i - 1]
                else final_lower[i - 1]
            )

            previous_direction = directions[i - 1]
            if previous_direction == "DOWN":
                directions[i] = (
                    "UP" if closes[i] > final_upper[i] else "DOWN"
                )
            else:
                directions[i] = (
                    "DOWN" if closes[i] < final_lower[i] else "UP"
                )

        trend_values[i] = (
            final_lower[i] if directions[i] == "UP"
            else final_upper[i]
        )

    return [{
        "atr": atr_values[i],
        "upper_band": final_upper[i],
        "lower_band": final_lower[i],
        "value": trend_values[i],
        "direction": directions[i],
    } for i in range(n)]


import math
from zoneinfo import ZoneInfo

_IST = ZoneInfo("Asia/Kolkata")


def vwap(candles):
    """Session-resetting intraday VWAP (resets each IST calendar day)."""
    result = []
    cur_day = None
    cum_pv = 0.0
    cum_v = 0.0
    for row in candles:
        ts = row.get("timestamp")
        day_key = None
        if hasattr(ts, "astimezone"):
            day_key = ts.astimezone(_IST).date()
        elif isinstance(ts, str) and len(ts) >= 10:
            day_key = ts[:10]
        if day_key is not None and day_key != cur_day:
            cur_day = day_key
            cum_pv = 0.0
            cum_v = 0.0
        tp = (float(row["high"]) + float(row["low"]) + float(row["close"])) / 3.0
        vol = max(0.0, float(row.get("volume") or 0.0))
        if vol > 0:
            cum_pv += tp * vol
            cum_v += vol
        result.append(round(cum_pv / cum_v, 4) if cum_v > 0 else round(tp, 4))
    return result


def bollinger_bands(values, period=20, std_mult=2.0):
    """Bollinger Bands (SMA20 +/- 2*std) plus bandwidth %."""
    vals = [float(v) for v in values]
    n = len(vals)
    upper = [None] * n
    mid = [None] * n
    lower = [None] * n
    width_pct = [None] * n
    for i in range(period - 1, n):
        window = vals[i - period + 1 : i + 1]
        mean = sum(window) / period
        var = sum((x - mean) ** 2 for x in window) / period
        sd = math.sqrt(max(0.0, var))
        u = mean + std_mult * sd
        l = mean - std_mult * sd
        upper[i] = round(u, 4)
        mid[i] = round(mean, 4)
        lower[i] = round(l, 4)
        width_pct[i] = round((u - l) / mean * 100.0, 3) if mean > 0 else 0.0
    return upper, mid, lower, width_pct


def macd(values, fast=12, slow=26, signal_period=9):
    """MACD line, Signal line, and Histogram."""
    ema_fast = ema(values, fast)
    ema_slow = ema(values, slow)
    n = len(values)
    macd_line = [
        (ema_fast[i] - ema_slow[i]) if (ema_fast[i] is not None and ema_slow[i] is not None) else None
        for i in range(n)
    ]
    valid_vals = [v for v in macd_line if v is not None]
    sig_valid = ema(valid_vals, signal_period) if valid_vals else []
    signal_line = [None] * n
    hist = [None] * n
    vi = 0
    for i in range(n):
        if macd_line[i] is not None:
            sv = sig_valid[vi] if vi < len(sig_valid) else None
            signal_line[i] = round(sv, 4) if sv is not None else None
            macd_line[i] = round(macd_line[i], 4)
            if sv is not None:
                hist[i] = round(macd_line[i] - sv, 4)
            vi += 1
    return macd_line, signal_line, hist


def adx(highs, lows, closes, period=14):
    """Wilder ADX(14), +DI(14), and -DI(14) trend strength oscillator."""
    h = [float(v) for v in highs]
    l = [float(v) for v in lows]
    c = [float(v) for v in closes]
    n = len(c)
    adx_out = [None] * n
    pdi_out = [None] * n
    mdi_out = [None] * n
    if n <= period * 2:
        return adx_out, pdi_out, mdi_out

    tr = [0.0] * n
    pdm = [0.0] * n
    mdm = [0.0] * n
    for i in range(1, n):
        up = h[i] - h[i - 1]
        dn = l[i - 1] - l[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))

    tr_s = sum(tr[1 : period + 1])
    pdm_s = sum(pdm[1 : period + 1])
    mdm_s = sum(mdm[1 : period + 1])
    dx_vals = []
    for i in range(period, n):
        if i > period:
            tr_s = tr_s - (tr_s / period) + tr[i]
            pdm_s = pdm_s - (pdm_s / period) + pdm[i]
            mdm_s = mdm_s - (mdm_s / period) + mdm[i]
        pdi = (100.0 * pdm_s / tr_s) if tr_s > 0 else 0.0
        mdi = (100.0 * mdm_s / tr_s) if tr_s > 0 else 0.0
        pdi_out[i] = round(pdi, 2)
        mdi_out[i] = round(mdi, 2)
        dx = (100.0 * abs(pdi - mdi) / (pdi + mdi)) if (pdi + mdi) > 0 else 0.0
        dx_vals.append(dx)
        if len(dx_vals) == period:
            adx_val = sum(dx_vals) / period
            adx_out[i] = round(adx_val, 2)
        elif len(dx_vals) > period:
            adx_val = (adx_val * (period - 1) + dx) / period
            adx_out[i] = round(adx_val, 2)
    return adx_out, pdi_out, mdi_out


def calculate_indicators(candles):
    """Add EMA 9/21/50, RSI 14, Supertrend(10,3), VWAP, Bollinger Bands, MACD, ADX(14) & ATR% to candles.

    Each candle requires open, high, low, close and timestamp.
    Input dictionaries are copied rather than modified.
    """
    rows = [dict(candle) for candle in candles]
    closes = [float(row["close"]) for row in rows]
    highs = [float(row["high"]) for row in rows]
    lows = [float(row["low"]) for row in rows]

    ema9 = ema(closes, 9)
    ema21 = ema(closes, 21)
    ema50 = ema(closes, 50)
    rsi14 = rsi(closes, 14)
    st = supertrend(highs, lows, closes, period=10, multiplier=3.0)
    vwap_vals = vwap(rows)
    bb_u, bb_m, bb_l, bb_w = bollinger_bands(closes, period=20, std_mult=2.0)
    macd_l, macd_s, macd_h = macd(closes, fast=12, slow=26, signal_period=9)
    adx14, pdi14, mdi14 = adx(highs, lows, closes, period=14)

    for i, row in enumerate(rows):
        row["ema9"] = ema9[i]
        row["ema21"] = ema21[i]
        row["ema50"] = ema50[i]
        row["rsi14"] = rsi14[i]
        row["supertrend"] = st[i]["value"]
        row["supertrend_direction"] = st[i]["direction"]
        row["atr10"] = st[i]["atr"]
        row["atr_pct"] = round(st[i]["atr"] / closes[i] * 100.0, 3) if (st[i]["atr"] is not None and closes[i] > 0) else None
        row["vwap"] = vwap_vals[i]
        row["bb_upper"] = bb_u[i]
        row["bb_mid"] = bb_m[i]
        row["bb_lower"] = bb_l[i]
        row["bb_width_pct"] = bb_w[i]
        row["macd"] = macd_l[i]
        row["macd_signal"] = macd_s[i]
        row["macd_hist"] = macd_h[i]
        row["adx14"] = adx14[i]
        row["plus_di14"] = pdi14[i]
        row["minus_di14"] = mdi14[i]

    return rows
