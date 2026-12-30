"""Technical indicators & India VIX regime analytics for the isolated NIFTY 50 suite."""

from __future__ import annotations

import math
from typing import Any


def classify_vix_regime(vix: float | None) -> dict[str, str]:
    if vix is None:
        return {"label": "UNKNOWN", "tone": "muted", "note": "India VIX data unavailable"}
    if vix < 12.0:
        return {
            "label": "LOW VOL / CALM",
            "tone": "good",
            "note": "Compressed IV (<12) — directional trend breakouts & debit spreads preferred",
        }
    if vix < 16.0:
        return {
            "label": "NORMAL",
            "tone": "info",
            "note": "Balanced regime (12–16) — both option buying & defined-risk selling viable",
        }
    if vix < 22.0:
        return {
            "label": "ELEVATED",
            "tone": "warn",
            "note": "Higher intraday swings (16–22) — widen stops, favor hedged credit/strangle setups",
        }
    return {
        "label": "HIGH FEAR",
        "tone": "bad",
        "note": "High volatility (≥22) — strict risk sizing & defined-risk hedges mandatory",
    }


def _ema(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if len(values) < period or period <= 0:
        return out
    k = 2.0 / (period + 1.0)
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    prev = seed
    for i in range(period, len(values)):
        prev = values[i] * k + prev * (1.0 - k)
        out[i] = prev
    return out


def _rsi(closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out
    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        d = closes[i] - closes[i - 1]
        gains[i] = d if d > 0 else 0.0
        losses[i] = -d if d < 0 else 0.0
    avg_g = sum(gains[1 : period + 1]) / period
    avg_l = sum(losses[1 : period + 1]) / period
    out[period] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    return out


def _atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out
    trs = [highs[0] - lows[0]]
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    atr_val = sum(trs[1 : period + 1]) / period
    out[period] = atr_val
    for i in range(period + 1, n):
        atr_val = (atr_val * (period - 1) + trs[i]) / period
        out[i] = atr_val
    return out


def _adx(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period * 2:
        return out
    tr = [0.0] * n
    pdm = [0.0] * n
    mdm = [0.0] * n
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        dn = lows[i - 1] - lows[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))

    tr_s = sum(tr[1 : period + 1])
    pdm_s = sum(pdm[1 : period + 1])
    mdm_s = sum(mdm[1 : period + 1])
    dx_list: list[float] = []

    for i in range(period, n):
        if i > period:
            tr_s = tr_s - (tr_s / period) + tr[i]
            pdm_s = pdm_s - (pdm_s / period) + pdm[i]
            mdm_s = mdm_s - (mdm_s / period) + mdm[i]
        pdi = (100.0 * pdm_s / tr_s) if tr_s > 0 else 0.0
        mdi = (100.0 * mdm_s / tr_s) if tr_s > 0 else 0.0
        denom = pdi + mdi
        dx = (100.0 * abs(pdi - mdi) / denom) if denom > 0 else 0.0
        dx_list.append(dx)
        if len(dx_list) == period:
            adx_val = sum(dx_list) / period
            out[i] = adx_val
        elif len(dx_list) > period:
            adx_val = ((out[i - 1] or 0.0) * (period - 1) + dx) / period
            out[i] = adx_val
    return out


def _supertrend(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 10,
    mult: float = 3.0,
) -> tuple[list[float | None], list[int]]:
    n = len(closes)
    atr_vals = _atr(highs, lows, closes, period)
    st_line: list[float | None] = [None] * n
    st_dir: list[int] = [0] * n
    upper = [0.0] * n
    lower = [0.0] * n

    for i in range(period, n):
        a = atr_vals[i]
        if a is None:
            continue
        hl2 = 0.5 * (highs[i] + lows[i])
        bu = hl2 + mult * a
        bl = hl2 - mult * a
        if i == period:
            upper[i] = bu
            lower[i] = bl
            st_dir[i] = 1 if closes[i] >= hl2 else -1
            st_line[i] = lower[i] if st_dir[i] == 1 else upper[i]
            continue

        upper[i] = bu if (bu < upper[i - 1] or closes[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = bl if (bl > lower[i - 1] or closes[i - 1] < lower[i - 1]) else lower[i - 1]

        prev_dir = st_dir[i - 1] or 1
        if prev_dir == 1:
            if closes[i] < lower[i]:
                st_dir[i] = -1
                st_line[i] = upper[i]
            else:
                st_dir[i] = 1
                st_line[i] = lower[i]
        else:
            if closes[i] > upper[i]:
                st_dir[i] = 1
                st_line[i] = lower[i]
            else:
                st_dir[i] = -1
                st_line[i] = upper[i]

    return st_line, st_dir


def compute_indicator_pack(candles: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute EMA9/21/50/200, RSI14, ADX14, Supertrend(10,3), MACD, BB(20,2), ATR14."""
    if not candles:
        return {"series": [], "latest": {}}

    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    closes = [float(c["close"]) for c in candles]
    vols = [float(c.get("volume") or 0) for c in candles]

    ema9 = _ema(closes, 9)
    ema12 = _ema(closes, 12)
    ema21 = _ema(closes, 21)
    ema26 = _ema(closes, 26)
    ema50 = _ema(closes, 50)
    rsi14 = _rsi(closes, 14)
    atr14 = _atr(highs, lows, closes, 14)
    adx14 = _adx(highs, lows, closes, 14)
    st_line, st_dir = _supertrend(highs, lows, closes, 10, 3.0)

    macd_line: list[float | None] = [
        (ema12[i] - ema26[i]) if (ema12[i] is not None and ema26[i] is not None) else None
        for i in range(len(closes))
    ]
    valid_macd = [m for m in macd_line if m is not None]
    macd_sig_raw = _ema(valid_macd, 9) if len(valid_macd) >= 9 else [None] * len(valid_macd)
    macd_sig: list[float | None] = [None] * len(closes)
    vi = 0
    for i in range(len(closes)):
        if macd_line[i] is not None:
            macd_sig[i] = macd_sig_raw[vi]
            vi += 1

    # Bollinger Bands (20, 2)
    bb_mid: list[float | None] = [None] * len(closes)
    bb_up: list[float | None] = [None] * len(closes)
    bb_lo: list[float | None] = [None] * len(closes)
    for i in range(19, len(closes)):
        win = closes[i - 19 : i + 1]
        mean = sum(win) / 20.0
        var = sum((x - mean) ** 2 for x in win) / 20.0
        sd = math.sqrt(var)
        bb_mid[i] = mean
        bb_up[i] = mean + 2.0 * sd
        bb_lo[i] = mean - 2.0 * sd

    # Intraday VWAP (resets per IST date)
    vwap: list[float | None] = [None] * len(closes)
    cur_day = None
    cum_pv = 0.0
    cum_v = 0.0
    for i, c in enumerate(candles):
        day_key = str(c.get("time_ist", ""))[:10]
        if day_key != cur_day:
            cur_day = day_key
            cum_pv = 0.0
            cum_v = 0.0
        tp = (highs[i] + lows[i] + closes[i]) / 3.0
        v = vols[i]
        if v > 0:
            cum_pv += tp * v
            cum_v += v
            vwap[i] = cum_pv / cum_v
        else:
            vwap[i] = tp

    def _r(val: float | None, digits: int = 2) -> float | None:
        return round(val, digits) if val is not None else None

    series = []
    for i, c in enumerate(candles):
        series.append(
            {
                "time_ist": c["time_ist"],
                "open": round(float(c["open"]), 2),
                "high": round(highs[i], 2),
                "low": round(lows[i], 2),
                "close": round(closes[i], 2),
                "volume": int(vols[i]),
                "oi": int(c.get("oi") or 0),
                "ema9": _r(ema9[i]),
                "ema21": _r(ema21[i]),
                "ema50": _r(ema50[i]),
                "rsi14": _r(rsi14[i]),
                "adx14": _r(adx14[i]),
                "atr14": _r(atr14[i]),
                "supertrend": _r(st_line[i]),
                "supertrend_dir": st_dir[i],
                "macd": _r(macd_line[i]),
                "macd_signal": _r(macd_sig[i]),
                "bb_upper": _r(bb_up[i]),
                "bb_mid": _r(bb_mid[i]),
                "bb_lower": _r(bb_lo[i]),
                "vwap": _r(vwap[i]),
            }
        )

    last = series[-1]
    # Strategy No.1 Style Signal Readiness Check
    adx_ok = (last["adx14"] or 0) >= 20
    st_up = last["supertrend_dir"] == 1
    st_dn = last["supertrend_dir"] == -1
    rsi_val = last["rsi14"] or 50.0
    if adx_ok and st_up and rsi_val >= 55:
        bias = "BULLISH TREND (CE FAVORED)"
        bias_tone = "good"
    elif adx_ok and st_dn and rsi_val <= 45:
        bias = "BEARISH TREND (PE FAVORED)"
        bias_tone = "bad"
    elif st_up:
        bias = "MILD BULLISH / CONSOLIDATING"
        bias_tone = "info"
    elif st_dn:
        bias = "MILD BEARISH / CONSOLIDATING"
        bias_tone = "warn"
    else:
        bias = "NEUTRAL / RANGEBOUND"
        bias_tone = "muted"

    last_summary = {
        **last,
        "trend_bias": bias,
        "trend_tone": bias_tone,
    }
    return {"series": series, "latest": last_summary}
