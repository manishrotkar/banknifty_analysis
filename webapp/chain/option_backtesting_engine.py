"""Dedicated Option Strategy Backtesting & Auto-Optimizer Engine (BANKNIFTY + 11 Banking Stocks Only).

Completely isolated from Futures / Equity / Technical backtesting so option sellers have clean,
purpose-built controls:
  - Intraday (any custom Entry Time -> Exit Time, e.g. 09:40 -> 15:25 / 15:30) OR
    Positional (multi-day hold across overnight gaps until Combined SL %, Target %, or Expiry)
  - Pure Time-Based entry (zero indicators) OR Technical (Supertrend/RSI/ADX/KAMA) / PCR / IV filters
  - Custom OTM strike distance & protective hedge wing width with Naked vs Hedged Margin estimate
  - Combined Premium SL % & Target % (`0` = Disabled — never triggers instant exits!)
  - All 4 Adjustment modes (None, Leg SL + Cost-to-Cost Trail, Roll Untested -> Iron Fly, Add Butterfly Wing)
    + 1-Click 4-Adjustment Side-by-Side Comparison
  - Realistic SEBI/Slippage Cost Modes: `% of Capital` (e.g. 0.35%) OR `₹/Order + Slippage pts/leg`
  - Dedicated Option Auto-Optimizer (Entry Times × Strategies × OTM Steps × Adjustments × SL/Target × ADX/PCR/IV)
    returning Top 5 Best Scenarios ranked by 70/30 In-Sample / Out-of-Sample Walk-Forward score
  - Transparent Data Fidelity reporting (% Real Stored Option Snapshots vs Black-Scholes IV-Calibrated)

Strictly read-only on `isoquant_prediction` and `isoquant_options`; persists runs to `isoquant_backtest`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import itertools
import math
import re
from zoneinfo import ZoneInfo

import numpy as np

from chain.advanced_strategy_engine import FALLBACK_LOT_SIZES as LOT_SIZES, bs_price_and_greeks
from chain.backtesting_engine import (
    ALLOWED_SYMBOLS,
    HORIZON_LABELS,
    _calc_adx,
    _calc_kama,
    _calc_rsi,
    _calc_supertrend,
    _load_option_buckets,
    _load_raw_bars_with_warmup,
    _nearest_snapshot,
)
from chain.backtesting_store import save_backtest_run

IST = ZoneInfo("Asia/Kolkata")
_HHMM_RE = re.compile(r"^\s*(\d{1,2})\s*:\s*(\d{2})\s*$")

OPTION_STRATEGIES = {
    # --- Option Selling (Credit / Theta Strategies) ---
    "short_straddle": "[SELL] Short ATM Straddle (Sell ATM CE + ATM PE)",
    "short_strangle": "[SELL] Short OTM Strangle (Sell +OTM CE & -OTM PE)",
    "iron_condor": "[SELL] Iron Condor (Short OTM Strangle + Protective Wings)",
    "iron_butterfly": "[SELL] Iron Butterfly (Short ATM Straddle + Protective Wings)",
    "bull_put_spread": "[SELL] Bull Put Credit Spread (OTM=0 → Sell ATM PE + Buy Wing PE)",
    "bear_call_spread": "[SELL] Bear Call Credit Spread (OTM=0 → Sell ATM CE + Buy Wing CE)",
    "auto_directional_spread": "[SELL] Auto Breakout/Directional Credit Spread (ATM/OTM + Wing)",
    # --- Option Buying (Debit / Momentum + Greeks Strategies) ---
    "auto_directional_buy": "[BUY] Auto Directional Option Buy (Buy CE on UP / Buy PE on DOWN)",
    "buy_ce": "[BUY] Long Call (CE) — Bullish Option Buying (Target Delta)",
    "buy_pe": "[BUY] Long Put (PE) — Bearish Option Buying (Target Delta)",
    "auto_directional_debit_spread": "[BUY] Auto Directional Debit Spread (Bull Call UP / Bear Put DOWN)",
    "bull_call_debit_spread": "[BUY] Bull Call Debit Spread (Buy Target-Delta CE + Sell OTM CE)",
    "bear_put_debit_spread": "[BUY] Bear Put Debit Spread (Buy Target-Delta PE + Sell OTM PE)",
    "long_straddle_breakout": "[BUY] Long ATM Straddle Breakout (Buy ATM CE + PE on Low IV)",
}

BUYING_STRATEGIES = {
    "auto_directional_buy",
    "buy_ce",
    "buy_pe",
    "auto_directional_debit_spread",
    "bull_call_debit_spread",
    "bear_put_debit_spread",
    "long_straddle_breakout",
}

OPTION_ADJUSTMENTS = {
    "none": "No Adjustment (Combined SL / Target / Trail / Exit Time Only)",
    "leg_sl_cost_trail": "Individual Leg SL % + Trail Winning Leg to Cost (C2C)",
    "roll_untested_to_iron_fly": "Roll Untested Leg Inward → Convert to Iron Fly on Breach",
    "shift_wings_butterfly": "Buy Protective Wing on Tested Side (Butterfly Hedge)",
}

OPTION_ENTRY_FILTERS = {
    "none": "Pure Time-Based Only (No Indicators — Enter at Entry Time)",
    "calm_adx_rsi": "Calm Market Filter (ADX ≤ Max & RSI Near 50 & Calm Open Range)",
    "iv_filter": "High-IV Premium Filter (Sell When ATM IV % ≥ Min IV)",
    "pcr_neutral": "PCR Neutral Band Filter (Sell When PCR Between Low–High)",
    "iv_adx_pcr_combo": "Smart All-in-One Seller Filter (High IV + Calm ADX + Neutral PCR)",
    "tech_directional": "Technical Trend Trigger (Supertrend + RSI Directional)",
    "tech_adx_trend": "Technical + Strong Trend Filter (Supertrend + RSI + ADX ≥ Min ADX)",
    "tech_pcr_greeks": "Technical + PCR + Greeks Buyer Filter (Supertrend + PCR + IV ≤ Max IV)",
    "iv_rising_buy": "Rising IV Expansion + Direction (Podcast 0.60–0.70Δ Option Buyer)",
    "pcr_directional": "PCR Sentiment Trigger (High PCR → Bullish / Low PCR → Bearish)",
    "orb_breakout": "Opening Range Breakout (Above ORB High → Bullish / Below Low → Bearish)",
    "sr_breakout": "Major Support & Resistance Breakout (Cross Above R1/PDH/5D-High → UP / Below S1/PDL/5D-Low → DN)",
    "sr_bounce": "Major Support & Resistance Reversal Bounce (Bounce Off S1/5D-Low → UP / Reject R1/5D-High → DN)",
    "sd1_breakout": "Intraday ±1σ SD Breakout (Above Prev Close + 1σ → UP / Below −1σ → DN)",
    "sd2_reversion": "Intraday ±2σ/±3σ Extreme Exhaustion Reversion (Reject +2σ → DN / Bounce −2σ → UP)",
    "custom_level": "Custom Spot Level Breakout (Cross Above Level → Bullish / Below → Bearish)",
}

OPTION_CATALOG = {
    "strategies": OPTION_STRATEGIES,
    "adjustments": OPTION_ADJUSTMENTS,
    "entry_filters": OPTION_ENTRY_FILTERS,
    "horizon_labels": HORIZON_LABELS,
}


def parse_hhmm(raw: str, default_hhmm: str = "09:40") -> tuple[int, int, str]:
    """Parse `HH:MM` market time (09:15–15:30 IST)."""
    s = str(raw or default_hhmm).strip()
    m = _HHMM_RE.match(s)
    if not m:
        raise ValueError(f"Invalid time '{raw}'. Use HH:MM format like 09:40 or 15:25.")
    hh, mm = int(m.group(1)), int(m.group(2))
    mins = hh * 60 + mm
    if mins < 9 * 60 + 15 or mins > 15 * 60 + 30:
        raise ValueError(f"Time '{raw}' must be inside NSE market hours (09:15 to 15:30 IST).")
    return hh, mm, f"{hh:02d}:{mm:02d}"


def _strike_step(symbol: str, ref_px: float) -> float:
    if symbol == "BANKNIFTY":
        return 100.0
    if ref_px > 1000:
        return 20.0
    if ref_px > 300:
        return 10.0
    return 5.0


def _estimated_margin_inr(symbol: str, spot: float, strategy: str, lot_size: int, debit_pts: float | None = None) -> float:
    """Realistic NSE SPAN + Exposure margin estimate (Option Buying needs only Debit Paid!)."""
    if strategy in BUYING_STRATEGIES:
        if debit_pts is not None and debit_pts > 0:
            return max(5000.0, debit_pts * lot_size)
        return max(12000.0, spot * lot_size * 0.012)
    notional = spot * lot_size
    if strategy in ("iron_condor", "iron_butterfly"):
        return max(55000.0, notional * 0.085)
    if strategy in ("bull_put_spread", "bear_call_spread", "auto_directional_spread"):
        return max(42000.0, notional * 0.065)
    # Naked Short Straddle / Strangle
    return max(115000.0, notional * 0.165)


class _OptionSimContext:
    """Preloaded 5m futures path + aligned indicators + real OptionChainSnapshot lookups (fast!)."""

    def __init__(
        self,
        symbol: str,
        horizon: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ):
        self.symbol = symbol
        self.horizon = horizon
        # Use 5m candles so arbitrary Entry/Exit times like 09:40 -> 15:25 are exact!
        all_bars, slice_idx = _load_raw_bars_with_warmup(symbol, "5m", horizon, start_date=start_date, end_date=end_date)
        if len(all_bars) - slice_idx < 10:
            all_bars, slice_idx = _load_raw_bars_with_warmup(symbol, "15m", horizon, start_date=start_date, end_date=end_date)

        self.all_bars = all_bars
        self.slice_idx = slice_idx
        self.bars = all_bars[slice_idx:]
        self.n_all = len(all_bars)
        self.n = len(self.bars)
        self.lot_size = LOT_SIZES.get(symbol, 30 if symbol == "BANKNIFTY" else 100)
        self.step = _strike_step(symbol, self.bars[-1]["close"]) if self.bars else 100.0

        # Precompute technical indicators on full warmup series
        if self.n_all >= 5:
            high = np.array([b["high"] for b in all_bars], dtype=np.float64)
            low = np.array([b["low"] for b in all_bars], dtype=np.float64)
            close = np.array([b["close"] for b in all_bars], dtype=np.float64)
            adx, _, _ = _calc_adx(high, low, close, 14)
            rsi = _calc_rsi(close, 14)
            st_dir, _ = _calc_supertrend(high, low, close, 10, 3.0)
            kama = _calc_kama(close, 10, 2, 30)

            # Smooth 5-day INTRADAY realized volatility (strictly excludes 09:15 overnight gap bars
            # so IV NEVER artificially spikes at 09:40 and crashes at 11:20!)
            base_iv = 0.16 if symbol == "BANKNIFTY" else 0.24
            intraday_ret = np.zeros(self.n_all, dtype=np.float64)
            prev_day = all_bars[0]["timestamp"].astimezone(IST).date()
            for i in range(1, self.n_all):
                cur_d = all_bars[i]["timestamp"].astimezone(IST).date()
                if cur_d == prev_day and all_bars[i]["contract_symbol"] == all_bars[i - 1]["contract_symbol"]:
                    intraday_ret[i] = math.log(max(close[i], 1.0) / max(close[i - 1], 1.0))
                prev_day = cur_d
            rv_iv = np.full(self.n_all, base_iv, dtype=np.float64)
            ann_factor = math.sqrt(18900.0)
            win = 225  # ~3 full trading days of smooth 5m intraday returns
            for i in range(30, self.n_all):
                seg = intraday_ret[max(1, i - win + 1) : i + 1]
                nz = seg[seg != 0.0]
                if len(nz) >= 15:
                    iv_est = float(np.std(nz)) * ann_factor * 1.08
                    rv_iv[i] = max(0.11, min(0.28, iv_est))

            self.adx = adx[slice_idx:]
            self.rsi = rsi[slice_idx:]
            self.st_dir = st_dir[slice_idx:]
            self.kama = kama[slice_idx:]
            self.rv_iv = rv_iv[slice_idx:]
        else:
            self.adx = np.array([])
            self.rsi = np.array([])
            self.st_dir = np.array([])
            self.kama = np.array([])
            self.rv_iv = np.array([])

        # Load stored option snapshots across window
        self.snaps = (
            _load_option_buckets(symbol, self.bars[0]["timestamp"], self.bars[-1]["timestamp"])["snapshots"]
            if self.bars
            else []
        )

        # Group bar indices by trading day & pre-align snapshots + opening range
        self.by_day: dict = defaultdict(list)
        self.bar_ts_ist: list[datetime] = []
        self.bar_mins: list[int] = []
        self.bar_snap: list[dict | None] = []
        self.bar_iv: list[float] = []
        self.bar_pcr: list[float] = []
        self.bar_open_range_pct: list[float] = []

        day_hi = {}
        day_lo = {}
        day_op = {}
        self.real_snap_count = 0

        for idx, b in enumerate(self.bars):
            ts = b["timestamp"].astimezone(IST)
            d = ts.date()
            self.by_day[d].append(idx)
            self.bar_ts_ist.append(ts)
            self.bar_mins.append(ts.hour * 60 + ts.minute)

            if d not in day_op:
                day_op[d] = b["open"]
                day_hi[d] = b["high"]
                day_lo[d] = b["low"]
            else:
                day_hi[d] = max(day_hi[d], b["high"])
                day_lo[d] = min(day_lo[d], b["low"])
            op_r = (day_hi[d] - day_lo[d]) / max(1.0, day_op[d]) * 100.0
            self.bar_open_range_pct.append(op_r)

            snap = _nearest_snapshot(self.snaps, b["timestamp"], max_age_minutes=90)
            self.bar_snap.append(snap)
            if snap:
                self.real_snap_count += 1
                atm = round(b["close"] / self.step) * self.step
                c0 = snap["ce_by_k"].get(atm)
                iv_snap = (float(c0["implied_volatility"]) / 100.0) if (c0 and float(c0.get("implied_volatility") or 0.0) > 1.0) else float(self.rv_iv[idx])
                self.bar_iv.append(max(0.09, min(0.55, iv_snap)))
                self.bar_pcr.append(float(snap["pcr"]))
            else:
                self.bar_iv.append(float(self.rv_iv[idx]))
                self.bar_pcr.append(float("nan"))

        self.days_sorted = sorted(self.by_day.keys())
        self.real_snap_pct = round((self.real_snap_count / self.n) * 100.0, 1) if self.n else 0.0
        self._bs_cache: dict[tuple, float] = {}

        # Precompute CAUSAL Daily Major Support & Resistance (strictly from completed prior days <= D-1!)
        # Computes PDH/PDL/PDC, Classic Pivots (PP, R1, R2, S1, S2), 5-Day & 20-Day Major Swing High/Low
        all_day_ohlc: dict = {}
        for b in all_bars:
            bd = b["timestamp"].astimezone(IST).date()
            rec = all_day_ohlc.get(bd)
            if rec is None:
                all_day_ohlc[bd] = {"high": b["high"], "low": b["low"], "close": b["close"]}
            else:
                if b["high"] > rec["high"]:
                    rec["high"] = b["high"]
                if b["low"] < rec["low"]:
                    rec["low"] = b["low"]
                rec["close"] = b["close"]

        all_days = sorted(all_day_ohlc.keys())
        self.day_sr: dict = {}
        self.day_sd: dict = {}
        daily_closes = [float(all_day_ohlc[d]["close"]) for d in all_days]
        daily_rets: list[float | None] = [None]
        for j in range(1, len(daily_closes)):
            prev_c = daily_closes[j - 1]
            daily_rets.append(((daily_closes[j] - prev_c) / prev_c) if prev_c > 0 else 0.0)
        fallback_sd = 0.009 if symbol == "BANKNIFTY" else 0.014

        for idx_d, d in enumerate(all_days):
            if idx_d == 0:
                continue
            prev = all_day_ohlc[all_days[idx_d - 1]]
            pdh, pdl, pdc = prev["high"], prev["low"], prev["close"]
            pp = (pdh + pdl + pdc) / 3.0
            r1 = 2.0 * pp - pdl
            s1 = 2.0 * pp - pdh
            r2 = pp + (pdh - pdl)
            s2 = pp - (pdh - pdl)
            win5 = [all_day_ohlc[all_days[j]] for j in range(max(0, idx_d - 5), idx_d)]
            win20 = [all_day_ohlc[all_days[j]] for j in range(max(0, idx_d - 20), idx_d)]
            self.day_sr[d] = {
                "pdh": round(pdh, 2),
                "pdl": round(pdl, 2),
                "pdc": round(pdc, 2),
                "pp": round(pp, 2),
                "r1": round(r1, 2),
                "r2": round(r2, 2),
                "s1": round(s1, 2),
                "s2": round(s2, 2),
                "swing_res_5d": round(max(x["high"] for x in win5), 2),
                "swing_sup_5d": round(min(x["low"] for x in win5), 2),
                "swing_res_20d": round(max(x["high"] for x in win20), 2),
                "swing_sup_20d": round(min(x["low"] for x in win20), 2),
            }
            # Causal Dhan-style 20-session rolling daily return Standard Deviation (strictly <= D-1!)
            ret_win = [r for r in daily_rets[max(1, idx_d - 20) : idx_d] if r is not None]
            sd_20 = float(np.std(ret_win, ddof=1)) if len(ret_win) >= 5 else fallback_sd
            sd_20 = max(0.003, min(0.06, sd_20))
            sd1_pts = pdc * sd_20
            self.day_sd[d] = {
                "prev_close": round(pdc, 2),
                "sd_pct": round(sd_20 * 100.0, 3),
                "sd1_pts": round(sd1_pts, 2),
                "sd1_hi": round(pdc + sd1_pts, 2),
                "sd1_lo": round(pdc - sd1_pts, 2),
                "sd2_hi": round(pdc + 2.0 * sd1_pts, 2),
                "sd2_lo": round(pdc - 2.0 * sd1_pts, 2),
                "sd3_hi": round(pdc + 3.0 * sd1_pts, 2),
                "sd3_lo": round(pdc - 3.0 * sd1_pts, 2),
            }

    def quote(self, spot: float, strike: float, opt_type: str, iv: float, dte_days: float, snap: dict | None, use_snap: bool = True) -> float:
        if use_snap and snap:
            cell = (snap["ce_by_k"] if opt_type == "CE" else snap["pe_by_k"]).get(strike)
            if cell and float(cell.get("last_price") or 0.0) > 0.05:
                return float(cell["last_price"])
        # Memoize rounded Black-Scholes quotes for blazing-fast exhaustive 100% grid optimization!
        ck = (round(spot * 0.2) * 5, int(strike), opt_type, round(iv, 3), round(dte_days, 2))
        cached = self._bs_cache.get(ck)
        if cached is not None:
            return cached
        val = max(
            0.5,
            float(
                bs_price_and_greeks(
                    spot,
                    strike,
                    max(0.04, dte_days / 365.0),
                    max(0.09, iv),
                    opt_type,
                    r=0.065,
                )["price"]
            ),
        )
        self._bs_cache[ck] = val
        return val


def _check_entry_filter(
    ctx: _OptionSimContext,
    bar_i: int,
    *,
    entry_filter: str,
    adx_max: float,
    rsi_band: float,
    open_range_max: float,
    min_iv_pct: float,
    max_iv_pct: float = 22.0,
    min_adx_trend: float = 20.0,
    pcr_low: float = 0.75,
    pcr_high: float = 1.25,
    orb_high: float | None = None,
    orb_low: float | None = None,
    day_sr: dict | None = None,
    day_sd: dict | None = None,
    custom_level: float = 0.0,
) -> tuple[bool, int, str]:
    """Return `(allow_entry, direction [+1 bullish, -1 bearish, 0 non-directional], note)`."""
    adx_v = float(ctx.adx[bar_i]) if bar_i < len(ctx.adx) and not np.isnan(ctx.adx[bar_i]) else 20.0
    rsi_v = float(ctx.rsi[bar_i]) if bar_i < len(ctx.rsi) and not np.isnan(ctx.rsi[bar_i]) else 50.0
    st_v = int(ctx.st_dir[bar_i]) if bar_i < len(ctx.st_dir) else 0
    iv_pct = ctx.bar_iv[bar_i] * 100.0
    pcr_v = ctx.bar_pcr[bar_i]
    op_r = ctx.bar_open_range_pct[bar_i]
    spot_v = ctx.bars[bar_i]["close"]

    if entry_filter == "none":
        return True, 0, f"Time-based (IV {iv_pct:.1f}%)"

    if entry_filter == "calm_adx_rsi":
        ok_adx = adx_v <= adx_max
        ok_rsi = abs(rsi_v - 50.0) <= rsi_band
        ok_or = op_r <= open_range_max
        if ok_adx and ok_rsi and ok_or:
            return True, 0, f"Calm (ADX {adx_v:.1f}, RSI {rsi_v:.0f}, OR {op_r:.2f}%)"
        return False, 0, "Skipped volatile day"

    if entry_filter == "iv_filter":
        if iv_pct >= min_iv_pct:
            return True, 0, f"IV {iv_pct:.1f}% ≥ {min_iv_pct:.1f}%"
        return False, 0, f"IV {iv_pct:.1f}% too low"

    if entry_filter == "pcr_neutral":
        if math.isnan(pcr_v):
            if abs(rsi_v - 50.0) <= rsi_band:
                return True, 0, f"Neutral fallback (RSI {rsi_v:.0f})"
            return False, 0, "No PCR / directional"
        if pcr_low <= pcr_v <= pcr_high:
            return True, 0, f"PCR {pcr_v:.2f} neutral"
        return False, 0, f"PCR {pcr_v:.2f} skewed"

    if entry_filter == "iv_adx_pcr_combo":
        ok_iv = iv_pct >= min_iv_pct
        ok_adx = adx_v <= adx_max
        ok_pcr = (pcr_low <= pcr_v <= pcr_high) if not math.isnan(pcr_v) else (abs(rsi_v - 50.0) <= rsi_band)
        if ok_iv and ok_adx and ok_pcr:
            pcr_s = f"PCR {pcr_v:.2f}" if not math.isnan(pcr_v) else f"RSI {rsi_v:.0f}"
            return True, 0, f"IV {iv_pct:.1f}% · ADX {adx_v:.1f} · {pcr_s}"
        return False, 0, "Filtered out"

    if entry_filter == "tech_directional":
        if st_v == 1 and 50.0 <= rsi_v <= 78.0:
            return True, 1, f"Bullish ST UP + RSI {rsi_v:.0f}"
        if st_v == -1 and 22.0 <= rsi_v <= 50.0:
            return True, -1, f"Bearish ST DN + RSI {rsi_v:.0f}"
        return False, 0, "No directional signal"

    if entry_filter == "tech_adx_trend":
        if adx_v < min_adx_trend:
            return False, 0, f"ADX {adx_v:.1f} < {min_adx_trend:.0f} (choppy)"
        if iv_pct > max_iv_pct:
            return False, 0, f"IV {iv_pct:.1f}% > cap {max_iv_pct:.0f}%"
        if st_v == 1 and 52.0 <= rsi_v <= 78.0:
            return True, 1, f"Bullish Trend (ST UP, ADX {adx_v:.1f}, RSI {rsi_v:.0f}, IV {iv_pct:.1f}%)"
        if st_v == -1 and 22.0 <= rsi_v <= 48.0:
            return True, -1, f"Bearish Trend (ST DN, ADX {adx_v:.1f}, RSI {rsi_v:.0f}, IV {iv_pct:.1f}%)"
        return False, 0, "No strong trend"

    if entry_filter == "tech_pcr_greeks":
        if iv_pct > max_iv_pct:
            return False, 0, f"IV {iv_pct:.1f}% > max {max_iv_pct:.0f}%"
        if adx_v < min_adx_trend:
            return False, 0, f"ADX {adx_v:.1f} too weak"
        pcr_bull = (pcr_v >= 1.0) if not math.isnan(pcr_v) else (rsi_v >= 55.0)
        pcr_bear = (pcr_v <= 0.90) if not math.isnan(pcr_v) else (rsi_v <= 45.0)
        pcr_s = f"PCR {pcr_v:.2f}" if not math.isnan(pcr_v) else f"RSI {rsi_v:.0f}"
        if st_v == 1 and pcr_bull:
            return True, 1, f"Tri-Bull (ST UP, {pcr_s}, ADX {adx_v:.1f}, IV {iv_pct:.1f}%)"
        if st_v == -1 and pcr_bear:
            return True, -1, f"Tri-Bear (ST DN, {pcr_s}, ADX {adx_v:.1f}, IV {iv_pct:.1f}%)"
        return False, 0, "No tri-confirmation"

    if entry_filter == "iv_rising_buy":
        if iv_pct > max_iv_pct:
            return False, 0, f"IV {iv_pct:.1f}% > max {max_iv_pct:.0f}%"
        if adx_v < min_adx_trend:
            return False, 0, f"ADX {adx_v:.1f} < {min_adx_trend:.0f} (choppy)"
        lb_i = max(0, bar_i - 6)
        iv_prev = ctx.bar_iv[lb_i] * 100.0
        iv_rise = iv_pct - iv_prev
        has_snap = ctx.bar_snap[bar_i] is not None
        if has_snap:
            iv_expanding = iv_rise >= 0.40
        else:
            # Causal volatility expansion check on earlier bars without live snapshots
            rng_now = (ctx.bars[bar_i]["high"] - ctx.bars[bar_i]["low"]) / max(1.0, spot_v)
            prev_rngs = [
                (ctx.bars[j]["high"] - ctx.bars[j]["low"]) / max(1.0, ctx.bars[j]["close"])
                for j in range(max(0, bar_i - 12), bar_i)
            ]
            avg_rng = (sum(prev_rngs) / len(prev_rngs)) if prev_rngs else rng_now
            iv_expanding = (iv_rise >= 0.25) or (rng_now >= avg_rng * 1.90 and iv_rise >= 0.08)
        if not iv_expanding:
            return False, 0, f"IV not expanding ({iv_rise:+.2f}%)"
        if st_v == 1 and rsi_v >= 55.0:
            return True, 1, f"Rising IV Bullish (IV {iv_pct:.1f}%, ΔIV {iv_rise:+.2f}%, ADX {adx_v:.1f}, ST UP)"
        if st_v == -1 and rsi_v <= 45.0:
            return True, -1, f"Rising IV Bearish (IV {iv_pct:.1f}%, ΔIV {iv_rise:+.2f}%, ADX {adx_v:.1f}, ST DN)"
        return False, 0, "Rising IV without strong directional trend"

    if entry_filter == "pcr_directional":
        if not math.isnan(pcr_v):
            if pcr_v >= pcr_high:
                return True, 1, f"PCR {pcr_v:.2f} ≥ {pcr_high:.2f} (Bullish)"
            if pcr_v <= pcr_low:
                return True, -1, f"PCR {pcr_v:.2f} ≤ {pcr_low:.2f} (Bearish)"
            return False, 0, f"PCR {pcr_v:.2f} neutral"
        if st_v == 1:
            return True, 1, "Fallback ST UP"
        if st_v == -1:
            return True, -1, "Fallback ST DN"
        return False, 0, "No signal"

    if entry_filter == "orb_breakout":
        if orb_high is not None and spot_v > orb_high:
            return True, 1, f"ORB Breakout UP ({spot_v:.0f} > {orb_high:.0f}, IV {iv_pct:.1f}%)"
        if orb_low is not None and spot_v < orb_low:
            return True, -1, f"ORB Breakout DN ({spot_v:.0f} < {orb_low:.0f}, IV {iv_pct:.1f}%)"
        return False, 0, "Inside ORB"

    if entry_filter == "sr_breakout":
        if day_sr:
            maj_res = max(day_sr["pdh"], day_sr["r1"])
            maj_sup = min(day_sr["pdl"], day_sr["s1"])
            if spot_v > maj_res:
                return True, 1, f"Major Resistance Breakout ({spot_v:.0f} > R {maj_res:.0f}, 5D-H {day_sr['swing_res_5d']:.0f})"
            if spot_v < maj_sup:
                return True, -1, f"Major Support Breakdown ({spot_v:.0f} < S {maj_sup:.0f}, 5D-L {day_sr['swing_sup_5d']:.0f})"
        return False, 0, "Between Major S/R"

    if entry_filter == "sr_bounce":
        if day_sr:
            b_open = ctx.bars[bar_i]["open"]
            b_low = ctx.bars[bar_i]["low"]
            b_high = ctx.bars[bar_i]["high"]
            # Bullish bounce off Major Support (S1 / PDL / 5D Swing Low)
            for lbl, lvl in (("S1", day_sr["s1"]), ("PDL", day_sr["pdl"]), ("5D-Low", day_sr["swing_sup_5d"])):
                if b_low <= lvl * 1.0025 and spot_v > b_open and spot_v >= lvl * 0.999:
                    return True, 1, f"Major Support Bounce off {lbl} ({lvl:.0f})"
            # Bearish rejection off Major Resistance (R1 / PDH / 5D Swing High)
            for lbl, lvl in (("R1", day_sr["r1"]), ("PDH", day_sr["pdh"]), ("5D-High", day_sr["swing_res_5d"])):
                if b_high >= lvl * 0.9975 and spot_v < b_open and spot_v <= lvl * 1.001:
                    return True, -1, f"Major Resistance Reject at {lbl} ({lvl:.0f})"
        return False, 0, "Not at Major S/R"

    if entry_filter == "sd1_breakout":
        if day_sd:
            if spot_v > day_sd["sd1_hi"]:
                return True, 1, f"+1σ SD Breakout ({spot_v:.0f} > +1σ {day_sd['sd1_hi']:.0f}, 1σ={day_sd['sd_pct']:.2f}%)"
            if spot_v < day_sd["sd1_lo"]:
                return True, -1, f"−1σ SD Breakdown ({spot_v:.0f} < −1σ {day_sd['sd1_lo']:.0f}, 1σ={day_sd['sd_pct']:.2f}%)"
        return False, 0, "Inside ±1σ band"

    if entry_filter == "sd2_reversion":
        if day_sd:
            b_open = ctx.bars[bar_i]["open"]
            b_high = ctx.bars[bar_i]["high"]
            b_low = ctx.bars[bar_i]["low"]
            if b_high >= day_sd["sd2_hi"] and spot_v < b_open:
                lvl_tag = "+3σ" if b_high >= day_sd["sd3_hi"] else "+2σ"
                return True, -1, f"{lvl_tag} SD Exhaustion Reject (High {b_high:.0f} ≥ {day_sd['sd2_hi']:.0f})"
            if b_low <= day_sd["sd2_lo"] and spot_v > b_open:
                lvl_tag = "−3σ" if b_low <= day_sd["sd3_lo"] else "−2σ"
                return True, 1, f"{lvl_tag} SD Exhaustion Bounce (Low {b_low:.0f} ≤ {day_sd['sd2_lo']:.0f})"
        return False, 0, "Not at ±2σ/±3σ extreme"

    if entry_filter == "custom_level":
        if custom_level > 0:
            if spot_v > custom_level:
                return True, 1, f"Above Level {custom_level:.0f} ({spot_v:.0f})"
            if spot_v < custom_level:
                return True, -1, f"Below Level {custom_level:.0f} ({spot_v:.0f})"
        return False, 0, "At level"

    return True, 0, "Time-based"


def _select_strike_by_delta(
    spot: float,
    step: float,
    opt_type: str,
    iv: float,
    dte_days: float,
    target_delta: float,
) -> tuple[float, dict]:
    """Scan nearby strikes (ATM ± 6 steps) and pick strike whose |Delta| is closest to `target_delta`."""
    atm = round(spot / step) * step
    td = max(0.20, min(0.85, float(target_delta)))
    t_yrs = max(0.04, dte_days / 365.0)
    best_k = atm
    best_g = bs_price_and_greeks(spot, atm, t_yrs, max(0.09, iv), opt_type, r=0.065)
    best_err = abs(abs(best_g["delta"]) - td)
    for off in range(-6, 7):
        k = atm + off * step
        if k <= 0:
            continue
        g = bs_price_and_greeks(spot, k, t_yrs, max(0.09, iv), opt_type, r=0.065)
        err = abs(abs(g["delta"]) - td)
        if err < best_err:
            best_err = err
            best_k = k
            best_g = g
    return best_k, best_g


def _build_option_legs(
    ctx: _OptionSimContext,
    strategy: str,
    direction: int,
    spot0: float,
    iv0: float,
    dte0: float,
    snap0: dict | None,
    otm_steps: int,
    wing_steps: int,
    target_delta: float = 0.55,
    use_snap: bool = True,
    strike_mode: str = "steps",
    short_sd_mult: float = 1.0,
    wing_sd_mult: float = 2.0,
    sd1_pts: float = 0.0,
    hold_days: int = 1,
) -> tuple[list[dict], str, str]:
    """Return `(legs, effective_strategy, greeks_tag)`."""
    step = ctx.step
    atm = round(spot0 / step) * step
    otm = max(0, int(otm_steps))
    wing = max(1, int(wing_steps))
    sd_tag = ""

    if strike_mode == "sd" and strategy not in BUYING_STRATEGIES:
        base_1d_sd = sd1_pts if sd1_pts > 0 else (spot0 * max(0.09, iv0) / math.sqrt(252.0))
        horizon_sd = base_1d_sd * math.sqrt(max(1, int(hold_days)))
        s_mult = max(0.0, float(short_sd_mult))
        w_mult = max(s_mult + 0.5, float(wing_sd_mult))
        short_dist = max(0, int(round((s_mult * horizon_sd) / step)))
        wing_total = max(short_dist + 1, int(round((w_mult * horizon_sd) / step)))
        otm = short_dist
        wing = max(1, wing_total - short_dist) if strategy != "iron_butterfly" else max(1, int(round((w_mult * horizon_sd) / step)))
        sd_tag = f"SD Strikes ({s_mult:g}σ=±{otm}st, Wing {w_mult:g}σ=±{otm + wing if strategy != 'iron_butterfly' else wing}st)"

    def _mk(side: str, opt: str, strike_k: float) -> dict:
        p = ctx.quote(spot0, strike_k, opt, iv0, dte0, snap0, use_snap=use_snap)
        return {
            "side": side,
            "opt": opt,
            "k": strike_k,
            "entry_p": p,
            "cur_p": p,
            "active": True,
            "c2c_sl": False,
        }

    eff_strat = strategy
    if strategy == "auto_directional_spread":
        eff_strat = "bull_put_spread" if direction >= 0 else "bear_call_spread"
    elif strategy == "auto_directional_buy":
        eff_strat = "buy_ce" if direction >= 0 else "buy_pe"
    elif strategy == "auto_directional_debit_spread":
        eff_strat = "bull_call_debit_spread" if direction >= 0 else "bear_put_debit_spread"

    # --- Option Buying Strategies (Target Delta Greeks Selection!) ---
    if eff_strat == "buy_ce":
        k, g = _select_strike_by_delta(spot0, step, "CE", iv0, dte0, target_delta)
        return [_mk("BUY", "CE", k)], eff_strat, f"Δ={g['delta']:+.2f}, Θ={g['theta']:.1f}/d"

    if eff_strat == "buy_pe":
        k, g = _select_strike_by_delta(spot0, step, "PE", iv0, dte0, target_delta)
        return [_mk("BUY", "PE", k)], eff_strat, f"Δ={g['delta']:+.2f}, Θ={g['theta']:.1f}/d"

    if eff_strat == "bull_call_debit_spread":
        k_buy, g = _select_strike_by_delta(spot0, step, "CE", iv0, dte0, target_delta)
        k_sell = k_buy + wing * step
        return [_mk("BUY", "CE", k_buy), _mk("SELL", "CE", k_sell)], eff_strat, f"BuyΔ={g['delta']:+.2f}"

    if eff_strat == "bear_put_debit_spread":
        k_buy, g = _select_strike_by_delta(spot0, step, "PE", iv0, dte0, target_delta)
        k_sell = max(step, k_buy - wing * step)
        return [_mk("BUY", "PE", k_buy), _mk("SELL", "PE", k_sell)], eff_strat, f"BuyΔ={g['delta']:+.2f}"

    if eff_strat == "long_straddle_breakout":
        return [_mk("BUY", "CE", atm), _mk("BUY", "PE", atm)], eff_strat, f"ATM Straddle Buy (IV {iv0*100:.1f}%)"

    # --- Option Selling Strategies ---
    if eff_strat == "short_straddle":
        return [_mk("SELL", "CE", atm), _mk("SELL", "PE", atm)], eff_strat, sd_tag
    if eff_strat == "short_strangle":
        o = max(1, otm)
        return [_mk("SELL", "CE", atm + o * step), _mk("SELL", "PE", atm - o * step)], eff_strat, sd_tag
    if eff_strat == "iron_condor":
        o = max(1, otm)
        return [
            _mk("SELL", "CE", atm + o * step),
            _mk("BUY", "CE", atm + (o + wing) * step),
            _mk("SELL", "PE", atm - o * step),
            _mk("BUY", "PE", atm - (o + wing) * step),
        ], eff_strat, sd_tag
    if eff_strat == "iron_butterfly":
        return [
            _mk("SELL", "CE", atm),
            _mk("SELL", "PE", atm),
            _mk("BUY", "CE", atm + wing * step),
            _mk("BUY", "PE", atm - wing * step),
        ], eff_strat, sd_tag
    if eff_strat == "bull_put_spread":
        # Allow otm=0 -> SELL ATM PE + BUY wing_steps OTM PE (user's exact ATM breakout credit spread!)
        tag = f"Sell {int(atm - otm*step)}PE / Buy {int(atm - (otm+wing)*step)}PE"
        return [_mk("SELL", "PE", atm - otm * step), _mk("BUY", "PE", atm - (otm + wing) * step)], eff_strat, (f"{sd_tag} · {tag}" if sd_tag else tag)
    # bear_call_spread (allow otm=0 -> SELL ATM CE + BUY wing_steps OTM CE!)
    tag = f"Sell {int(atm + otm*step)}CE / Buy {int(atm + (otm+wing)*step)}CE"
    return [_mk("SELL", "CE", atm + otm * step), _mk("BUY", "CE", atm + (otm + wing) * step)], eff_strat, (f"{sd_tag} · {tag}" if sd_tag else tag)


def _simulate_option_trades(
    ctx: _OptionSimContext,
    *,
    mode: str = "intraday",
    strategy: str = "short_strangle",
    adjustment: str = "none",
    entry_time: str = "09:40",
    exit_time: str = "15:25",
    positional_hold_days: int = 5,
    otm_steps: int = 2,
    wing_steps: int = 2,
    strike_mode: str = "steps",
    short_sd_mult: float = 1.0,
    wing_sd_mult: float = 2.0,
    sl_pct: float = 30.0,
    target_pct: float = 50.0,
    leg_sl_pct: float = 35.0,
    breach_pct: float = 0.85,
    entry_filter: str = "none",
    adx_max: float = 22.0,
    rsi_band: float = 15.0,
    open_range_max: float = 0.70,
    min_iv_pct: float = 13.0,
    max_iv_pct: float = 22.0,
    min_adx_trend: float = 20.0,
    target_delta: float = 0.55,
    trail_sl_pct: float = 0.0,
    custom_level: float = 0.0,
    pcr_low: float = 0.75,
    pcr_high: float = 1.25,
    use_kama_exit: bool = False,
    cost_mode: str = "pct",
    round_trip_cost_pct: float = 0.35,
    brokerage_per_order_inr: float = 20.0,
    slippage_pts_per_leg: float = 2.0,
    capital_inr: float = 200000.0,
    lots: int = 1,
    record_trades: bool = True,
) -> tuple[list[dict], dict]:
    """Run causal intraday or positional option simulation on preloaded `_OptionSimContext`."""
    if ctx.n < 3:
        return [], {
            "total_trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "gross_pnl_pct": 0.0, "cost_pnl_pct": 0.0, "net_pnl_pct": 0.0,
            "net_pnl_inr": 0.0, "max_drawdown_pct": 0.0, "profit_factor": 0.0,
            "is_net_pnl_pct": 0.0, "oos_net_pnl_pct": 0.0, "avg_adjustments": 0.0,
        }

    eh, em, entry_lbl = parse_hhmm(entry_time, "09:40")
    xh, xm, exit_lbl = parse_hhmm(exit_time, "15:25")
    entry_min = eh * 60 + em
    exit_min = xh * 60 + xm
    if mode == "intraday" and exit_min <= entry_min:
        raise ValueError(f"Intraday Exit Time ({exit_lbl}) must be after Entry Time ({entry_lbl}).")

    lot_qty = ctx.lot_size * max(1, int(lots))
    cap = max(10000.0, float(capital_inr))
    hold_days = max(2, min(20, int(positional_hold_days)))
    oos_split_day_idx = int(len(ctx.days_sorted) * 0.70)

    trades: list[dict] = []
    cum_gross = 0.0
    cum_cost = 0.0
    cum_net = 0.0
    is_net = 0.0
    oos_net = 0.0
    peak_net = 0.0
    max_dd = 0.0
    peak_date = ""
    max_dd_start = ""
    max_dd_end = ""
    cur_loss_streak = 0
    max_loss_streak = 0
    wins = 0
    total_trades = 0
    win_sum = 0.0
    loss_sum = 0.0
    win_inr_sum = 0.0
    loss_inr_sum = 0.0
    best_trade_inr = 0.0
    worst_trade_inr = 0.0
    total_adj_cnt = 0

    day_ptr = 0
    total_days = len(ctx.days_sorted)

    while day_ptr < total_days:
        day = ctx.days_sorted[day_ptr]
        day_indices = ctx.by_day[day]

        # Compute Opening Range High/Low (09:15 up to entry_time) for ORB Breakout trigger
        orb_bars = [idx for idx in day_indices if ctx.bar_mins[idx] <= entry_min]
        orb_hi = max((ctx.bars[k]["high"] for k in orb_bars), default=None)
        orb_lo = min((ctx.bars[k]["low"] for k in orb_bars), default=None)

        # For breakout/directional triggers, scan intraday bars from entry_time up to 14:15 for first valid signal!
        scan_forward = entry_filter in ("orb_breakout", "sr_breakout", "sr_bounce", "sd1_breakout", "sd2_reversion", "iv_rising_buy", "custom_level", "tech_adx_trend", "tech_pcr_greeks")
        day_sr_levels = ctx.day_sr.get(day)
        day_sd_levels = ctx.day_sd.get(day)
        cand_indices = [
            idx for idx in day_indices
            if ctx.bar_mins[idx] >= entry_min and (not scan_forward or ctx.bar_mins[idx] <= min(exit_min - 10, 14 * 60 + 15))
        ]
        if not cand_indices:
            day_ptr += 1
            continue
        if not scan_forward:
            cand_indices = cand_indices[:1]

        entry_i = None
        direction = 0
        filter_note = ""
        for cand_i in cand_indices:
            allow, d_val, f_note = _check_entry_filter(
                ctx,
                cand_i,
                entry_filter=entry_filter,
                adx_max=adx_max,
                rsi_band=rsi_band,
                open_range_max=open_range_max,
                min_iv_pct=min_iv_pct,
                max_iv_pct=max_iv_pct,
                min_adx_trend=min_adx_trend,
                pcr_low=pcr_low,
                pcr_high=pcr_high,
                orb_high=orb_hi,
                orb_low=orb_lo,
                day_sr=day_sr_levels,
                day_sd=day_sd_levels,
                custom_level=custom_level,
            )
            if allow:
                entry_i = cand_i
                direction = d_val
                filter_note = f_note
                break

        if entry_i is None:
            day_ptr += 1
            continue

        # Enforce max IV cap for Long Straddle Breakout buyers too
        if strategy == "long_straddle_breakout" and (ctx.bar_iv[entry_i] * 100.0) > max_iv_pct:
            day_ptr += 1
            continue

        if strategy in ("auto_directional_spread", "auto_directional_buy", "auto_directional_debit_spread") and direction == 0:
            st_v = int(ctx.st_dir[entry_i]) if entry_i < len(ctx.st_dir) else 0
            if st_v == 0:
                day_ptr += 1
                continue
            direction = st_v

        # Determine bars to monitor for this trade (Intraday = same day till exit_time; Positional = multi-day!)
        if mode == "positional":
            end_day_ptr = min(total_days - 1, day_ptr + hold_days - 1)
            monitor_indices = []
            for dp in range(day_ptr, end_day_ptr + 1):
                d_idxs = ctx.by_day[ctx.days_sorted[dp]]
                if dp == day_ptr:
                    monitor_indices.extend([k for k in d_idxs if k > entry_i])
                elif dp == end_day_ptr:
                    monitor_indices.extend([k for k in d_idxs if ctx.bar_mins[k] <= exit_min])
                else:
                    monitor_indices.extend(d_idxs)
            next_day_ptr = end_day_ptr + 1
        else:
            monitor_indices = [k for k in day_indices if entry_i < k and ctx.bar_mins[k] <= exit_min]
            next_day_ptr = day_ptr + 1

        if not monitor_indices:
            day_ptr = next_day_ptr
            continue

        spot0 = ctx.bars[entry_i]["close"]
        iv0 = ctx.bar_iv[entry_i]
        snap0 = ctx.bar_snap[entry_i]
        # Consistent pricing rule: ONLY use live snapshots inside a trade if entry AND >=80% of monitor bars
        # have real snapshots for the SAME expiry — NEVER mix Black-Scholes entry with Snapshot exit!
        snap_cov = (
            sum(1 for bi in monitor_indices if ctx.bar_snap[bi] is not None and snap0 is not None and ctx.bar_snap[bi]["expiry_date"] == snap0["expiry_date"])
            / max(1, len(monitor_indices))
        ) if snap0 is not None else 0.0
        use_snap_for_trade = (snap0 is not None) and (snap_cov >= 0.80)
        dte0 = max(2.0, float((snap0["expiry_date"] - day).days)) if use_snap_for_trade else (float(hold_days + 4) if mode == "positional" else 7.0)

        legs, eff_strat, greeks_tag = _build_option_legs(
            ctx,
            strategy,
            direction,
            spot0,
            iv0,
            dte0,
            snap0,
            otm_steps,
            wing_steps,
            target_delta=target_delta,
            use_snap=use_snap_for_trade,
            strike_mode=strike_mode,
            short_sd_mult=short_sd_mult,
            wing_sd_mult=wing_sd_mult,
            sd1_pts=float((day_sd_levels or {}).get("sd1_pts") or 0.0),
            hold_days=(hold_days if mode == "positional" else 1),
        )
        is_buying = strategy in BUYING_STRATEGIES
        net_credit = sum((lg["entry_p"] if lg["side"] == "SELL" else -lg["entry_p"]) for lg in legs)
        # Base premium for SL/Target %: credit received for Selling, or debit paid for Buying!
        init_base_pts = max(5.0, abs(net_credit))
        realized_pts = 0.0
        peak_pnl_pct = 0.0
        adjustments_done: list[str] = []
        adj_count = 0
        exit_i = monitor_indices[-1]
        exit_reason = f"Positional Exit ({ctx.days_sorted[min(total_days - 1, next_day_ptr - 1)]} {exit_lbl})" if mode == "positional" else f"Time Exit {exit_lbl} IST"
        entry_day = day

        for m_pos, bi in enumerate(monitor_indices):
            sp = ctx.bars[bi]["close"]
            b_ts = ctx.bar_ts_ist[bi]
            days_elapsed = max(0.0, (b_ts.date() - entry_day).days)
            frac_intraday = max(0.0, min(1.0, (ctx.bar_mins[bi] - 555) / 375.0))
            dte_now = max(0.08, dte0 - days_elapsed - 0.85 * frac_intraday)
            # In BS mode, anchor intraday IV smoothly to iv0 (with slight mild vol-of-vol on positional)
            iv_now = iv0 if mode == "intraday" else (0.75 * iv0 + 0.25 * ctx.bar_iv[bi])
            snap_now = ctx.bar_snap[bi] if use_snap_for_trade else None

            # Stop positional trade early if futures contract rolls over (expiry day!)
            if mode == "positional" and ctx.bars[bi]["contract_symbol"] != ctx.bars[entry_i]["contract_symbol"]:
                exit_i = monitor_indices[max(0, m_pos - 1)]
                exit_reason = "Expiry / Contract Rollover Exit"
                break

            open_pnl_pts = 0.0
            for lg in legs:
                if not lg["active"]:
                    continue
                cp = ctx.quote(sp, lg["k"], lg["opt"], iv_now, dte_now, snap_now, use_snap=use_snap_for_trade)
                lg["cur_p"] = cp
                open_pnl_pts += (lg["entry_p"] - cp) if lg["side"] == "SELL" else (cp - lg["entry_p"])

            total_pts = realized_pts + open_pnl_pts
            move_pct = (sp - spot0) / spot0 * 100.0

            # --- Adjustments ---
            if adjustment == "leg_sl_cost_trail":
                def _close_paired_wing(opt_side: str):
                    nonlocal realized_pts
                    for w in legs:
                        if w["active"] and w["side"] == "BUY" and w["opt"] == opt_side:
                            realized_pts += (w["cur_p"] - w["entry_p"])
                            w["active"] = False

                for lg in legs:
                    if not lg["active"] or lg["side"] != "SELL":
                        continue
                    cp = lg["cur_p"]
                    if lg["c2c_sl"] and cp >= lg["entry_p"]:
                        realized_pts += (lg["entry_p"] - cp)
                        lg["active"] = False
                        _close_paired_wing(lg["opt"])
                        adj_count += 1
                        adjustments_done.append(f"C2C Trail Hit {int(lg['k'])}{lg['opt']} (+paired wing) @ {b_ts.strftime('%H:%M')}")
                    elif (not lg["c2c_sl"]) and leg_sl_pct > 0 and cp >= lg["entry_p"] * (1.0 + leg_sl_pct / 100.0):
                        realized_pts += (lg["entry_p"] - cp)
                        lg["active"] = False
                        _close_paired_wing(lg["opt"])
                        adj_count += 1
                        adjustments_done.append(f"Leg SL (+{leg_sl_pct:g}%) {int(lg['k'])}{lg['opt']} (+paired wing) @ {b_ts.strftime('%H:%M')}")
                        # Move remaining active sold leg(s) to Cost-to-Cost trailing SL!
                        for other in legs:
                            if other["active"] and other["side"] == "SELL":
                                other["c2c_sl"] = True
                # If all sold legs got closed by Leg SL / C2C, close any remaining legs cleanly
                if not any(lg["active"] and lg["side"] == "SELL" for lg in legs):
                    exit_i = bi
                    exit_reason = "All Sold Legs Closed (Leg SL / C2C)"
                    break

            elif adjustment == "roll_untested_to_iron_fly" and adj_count == 0 and breach_pct > 0 and abs(move_pct) >= breach_pct:
                untested_opt = "PE" if move_pct > 0 else "CE"
                for lg in legs:
                    if lg["active"] and lg["side"] == "SELL" and lg["opt"] == untested_opt:
                        cp = lg["cur_p"]
                        realized_pts += (lg["entry_p"] - cp)
                        lg["active"] = False
                        new_k = round(sp / ctx.step) * ctx.step
                        new_p = ctx.quote(sp, new_k, untested_opt, iv_now, dte_now, snap_now, use_snap=use_snap_for_trade)
                        legs.append({"side": "SELL", "opt": untested_opt, "k": new_k, "entry_p": new_p, "cur_p": new_p, "active": True, "c2c_sl": False})
                        adj_count += 1
                        adjustments_done.append(f"Rolled {untested_opt} {int(lg['k'])}→{int(new_k)} (Iron Fly) @ {b_ts.strftime('%H:%M')}")
                        break

            elif adjustment == "shift_wings_butterfly" and adj_count == 0 and breach_pct > 0 and abs(move_pct) >= breach_pct:
                # ONLY hedge a side where we ACTUALLY hold an active losing SELL leg (never buy unhedged directional calls/puts!)
                tested_opt = "CE" if move_pct > 0 else "PE"
                has_tested_short = any(lg["active"] and lg["side"] == "SELL" and lg["opt"] == tested_opt for lg in legs)
                if has_tested_short:
                    # If an existing far BUY wing is already open on that side, close it first before shifting tighter
                    for w in legs:
                        if w["active"] and w["side"] == "BUY" and w["opt"] == tested_opt:
                            realized_pts += (w["cur_p"] - w["entry_p"])
                            w["active"] = False
                    new_k = round((sp + (ctx.step if tested_opt == "CE" else -ctx.step)) / ctx.step) * ctx.step
                    new_p = ctx.quote(sp, new_k, tested_opt, iv_now, dte_now, snap_now, use_snap=use_snap_for_trade)
                    legs.append({"side": "BUY", "opt": tested_opt, "k": new_k, "entry_p": new_p, "cur_p": new_p, "active": True, "c2c_sl": False})
                    adj_count += 1
                    adjustments_done.append(f"Shifted/Bought {int(new_k)}{tested_opt} Wing Hedge @ {b_ts.strftime('%H:%M')}")

            # Optional KAMA directional exit (works for BOTH Buying CE/PE/Debit Spreads AND Selling Credit Spreads!)
            if use_kama_exit and bi < len(ctx.kama) and not np.isnan(ctx.kama[bi]):
                kv = float(ctx.kama[bi])
                if eff_strat in ("bull_put_spread", "buy_ce", "bull_call_debit_spread") and sp < kv:
                    exit_i = bi
                    exit_reason = f"KAMA Exit (Spot {sp:.0f} < KAMA {kv:.0f})"
                    break
                if eff_strat in ("bear_call_spread", "buy_pe", "bear_put_debit_spread") and sp > kv:
                    exit_i = bi
                    exit_reason = f"KAMA Exit (Spot {sp:.0f} > KAMA {kv:.0f})"
                    break

            # Combined Premium SL %, Target %, and Trailing SL % (`0` = DISABLED!)
            pnl_on_base_pct = (total_pts / init_base_pts) * 100.0
            if pnl_on_base_pct > peak_pnl_pct:
                peak_pnl_pct = pnl_on_base_pct
            if sl_pct > 0 and pnl_on_base_pct <= -abs(sl_pct):
                exit_i = bi
                exit_reason = f"{'Premium' if is_buying else 'Combined'} SL Hit ({pnl_on_base_pct:.1f}%)"
                break
            if target_pct > 0 and pnl_on_base_pct >= abs(target_pct):
                exit_i = bi
                exit_reason = f"{'Premium' if is_buying else 'Combined'} Target Hit (+{pnl_on_base_pct:.1f}%)"
                break
            if trail_sl_pct > 0 and peak_pnl_pct >= trail_sl_pct and (peak_pnl_pct - pnl_on_base_pct) >= trail_sl_pct:
                exit_i = bi
                exit_reason = f"Trailing SL Hit (Peak +{peak_pnl_pct:.1f}% → {pnl_on_base_pct:+.1f}%)"
                break

        # Final settle
        final_open_pts = 0.0
        for lg in legs:
            if lg["active"]:
                cp = lg["cur_p"]
                final_open_pts += (lg["entry_p"] - cp) if lg["side"] == "SELL" else (cp - lg["entry_p"])
        gross_pts = realized_pts + final_open_pts
        gross_inr = gross_pts * lot_qty

        # Realistic Cost Calculation: `% of Capital` OR `₹ Brokerage + Slippage pts/leg`
        if cost_mode == "inr_slippage":
            total_orders = len(legs) * 2
            brokerage_and_taxes = total_orders * float(brokerage_per_order_inr) * 1.25  # +25% for STT/NSE/GST/SEBI
            slippage_inr = len(legs) * 2.0 * float(slippage_pts_per_leg) * lot_qty
            cost_inr = brokerage_and_taxes + slippage_inr
            cost_pct = (cost_inr / cap) * 100.0
        else:
            cost_pct = float(round_trip_cost_pct) * (1.0 + 0.30 * adj_count)
            cost_inr = cap * (cost_pct / 100.0)

        gross_pct = (gross_inr / cap) * 100.0
        net_pct = gross_pct - cost_pct
        net_inr = gross_inr - cost_inr

        cum_gross += gross_pct
        cum_cost += cost_pct
        cum_net += net_pct
        if day_ptr < oos_split_day_idx:
            is_net += net_pct
        else:
            oos_net += net_pct
        cur_exit_date = ctx.bar_ts_ist[exit_i].strftime("%Y-%m-%d")
        if cum_net > peak_net:
            peak_net = cum_net
            peak_date = cur_exit_date
        dd_now = peak_net - cum_net
        if dd_now > max_dd:
            max_dd = dd_now
            max_dd_start = peak_date or cur_exit_date
            max_dd_end = cur_exit_date
        total_trades += 1
        total_adj_cnt += adj_count
        if net_inr > best_trade_inr or total_trades == 1:
            best_trade_inr = net_inr
        if net_inr < worst_trade_inr or total_trades == 1:
            worst_trade_inr = net_inr
        if net_pct > 0:
            wins += 1
            win_sum += net_pct
            win_inr_sum += net_inr
            cur_loss_streak = 0
        else:
            loss_sum += abs(net_pct)
            loss_inr_sum += net_inr
            cur_loss_streak += 1
            if cur_loss_streak > max_loss_streak:
                max_loss_streak = cur_loss_streak

        if record_trades:
            t_in = ctx.bar_ts_ist[entry_i]
            t_out = ctx.bar_ts_ist[exit_i]
            atm = round(spot0 / ctx.step) * ctx.step
            leg_str = " / ".join(f"{lg['side']} {int(lg['k'])}{lg['opt']}" for lg in legs[:2])
            if len(legs) > 2:
                leg_str = f"ATM {int(atm)} ({len(legs)} legs)"
            base_lbl = "Debit" if is_buying else "Credit"
            g_part = f" · {greeks_tag}" if greeks_tag else ""
            trades.append(
                {
                    "symbol": ctx.symbol,
                    "strategy": eff_strat,
                    "direction": f"{leg_str} · {mode.title()}",
                    "entry_time": t_in.strftime("%Y-%m-%d %H:%M IST"),
                    "exit_time": t_out.strftime("%Y-%m-%d %H:%M IST"),
                    "entry_price": round(spot0, 2),
                    "exit_price": round(ctx.bars[exit_i]["close"], 2),
                    "gross_pct": round(gross_pct, 4),
                    "cost_pct": round(cost_pct, 4),
                    "net_pct": round(net_pct, 4),
                    "cum_net_pct": round(cum_net, 4),
                    "net_inr": round(net_inr, 2),
                    "adjustments": " | ".join(adjustments_done) if adjustments_done else "None",
                    "notes": f"{filter_note}{g_part} · {base_lbl} {init_base_pts:.1f}pts, Gross {gross_pts:+.1f}pts · {exit_reason}",
                }
            )

        # Advance day pointer (for positional, move to next day after actual exit date!)
        if mode == "positional":
            exit_d = ctx.bar_ts_ist[exit_i].date()
            day_ptr = next((p for p in range(day_ptr + 1, total_days) if ctx.days_sorted[p] > exit_d), total_days)
        else:
            day_ptr = next_day_ptr

    pf = round(win_sum / loss_sum, 2) if loss_sum > 1e-6 else (9.99 if win_sum > 0 else 0.0)
    losses_cnt = total_trades - wins
    tdays = max(1, len(ctx.days_sorted))
    # Annualized CAGR estimate from trading days (252 trading days/yr), safe against <= -99%
    if tdays >= 15 and cum_net > -95.0:
        est_cagr = round(((1.0 + cum_net / 100.0) ** (252.0 / tdays) - 1.0) * 100.0, 1)
    else:
        est_cagr = round(cum_net * (252.0 / max(15, tdays)), 1)
    summary = {
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses_cnt,
        "win_rate_pct": round(wins / total_trades * 100.0, 1) if total_trades else 0.0,
        "gross_pnl_pct": round(cum_gross, 3),
        "cost_pnl_pct": round(cum_cost, 3),
        "net_pnl_pct": round(cum_net, 3),
        "est_cagr_pct": est_cagr,
        "net_pnl_inr": round(cap * (cum_net / 100.0), 2),
        "max_drawdown_pct": round(max_dd, 3),
        "max_drawdown_inr": round(cap * (max_dd / 100.0), 2),
        "max_dd_start": max_dd_start,
        "max_dd_end": max_dd_end,
        "max_losing_streak": max_loss_streak,
        "avg_win_inr": round(win_inr_sum / wins, 0) if wins else 0.0,
        "avg_loss_inr": round(loss_inr_sum / losses_cnt, 0) if losses_cnt else 0.0,
        "best_trade_inr": round(best_trade_inr, 0) if total_trades else 0.0,
        "worst_trade_inr": round(worst_trade_inr, 0) if total_trades else 0.0,
        "profit_factor": pf,
        "is_net_pnl_pct": round(is_net, 3),
        "oos_net_pnl_pct": round(oos_net, 3),
        "avg_adjustments": round(total_adj_cnt / total_trades, 2) if total_trades else 0.0,
    }
    return trades, summary


def run_option_backtest(
    *,
    symbol: str = "BANKNIFTY",
    mode: str = "intraday",
    strategy: str = "short_strangle",
    adjustment: str = "none",
    horizon: str = "3m",
    entry_time: str = "09:40",
    exit_time: str = "15:25",
    positional_hold_days: int = 5,
    otm_steps: int = 2,
    wing_steps: int = 2,
    strike_mode: str = "steps",
    short_sd_mult: float = 1.0,
    wing_sd_mult: float = 2.0,
    sl_pct: float = 30.0,
    target_pct: float = 50.0,
    leg_sl_pct: float = 35.0,
    breach_pct: float = 0.85,
    entry_filter: str = "none",
    adx_max: float = 22.0,
    rsi_band: float = 15.0,
    open_range_max: float = 0.70,
    min_iv_pct: float = 13.0,
    max_iv_pct: float = 22.0,
    min_adx_trend: float = 20.0,
    target_delta: float = 0.55,
    trail_sl_pct: float = 0.0,
    custom_level: float = 0.0,
    pcr_low: float = 0.75,
    pcr_high: float = 1.25,
    use_kama_exit: bool = False,
    cost_mode: str = "pct",
    round_trip_cost_pct: float = 0.35,
    brokerage_per_order_inr: float = 20.0,
    slippage_pts_per_leg: float = 2.0,
    capital_inr: float = 200000.0,
    lots: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    save: bool = True,
    sqlite_path=None,
) -> dict:
    """Execute a dedicated Option Strategy backtest, build daily/weekly/monthly breakdowns, and save."""
    sym_upper = str(symbol or "BANKNIFTY").upper().strip()
    if sym_upper not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol (BANKNIFTY + 11 banking stocks only): {sym_upper}")
    if strategy not in OPTION_STRATEGIES:
        raise ValueError(f"Unsupported option strategy: {strategy}")
    if adjustment not in OPTION_ADJUSTMENTS:
        raise ValueError(f"Unsupported adjustment: {adjustment}")
    if entry_filter not in OPTION_ENTRY_FILTERS:
        entry_filter = "none"
    mode_c = "positional" if str(mode).lower() == "positional" else "intraday"

    ctx = _OptionSimContext(sym_upper, horizon, start_date=start_date, end_date=end_date)
    trades, metrics = _simulate_option_trades(
        ctx,
        mode=mode_c,
        strategy=strategy,
        adjustment=adjustment,
        entry_time=entry_time,
        exit_time=exit_time,
        positional_hold_days=positional_hold_days,
        otm_steps=otm_steps,
        wing_steps=wing_steps,
        strike_mode=strike_mode,
        short_sd_mult=short_sd_mult,
        wing_sd_mult=wing_sd_mult,
        sl_pct=sl_pct,
        target_pct=target_pct,
        leg_sl_pct=leg_sl_pct,
        breach_pct=breach_pct,
        entry_filter=entry_filter,
        adx_max=adx_max,
        rsi_band=rsi_band,
        open_range_max=open_range_max,
        min_iv_pct=min_iv_pct,
        max_iv_pct=max_iv_pct,
        min_adx_trend=min_adx_trend,
        target_delta=target_delta,
        trail_sl_pct=trail_sl_pct,
        custom_level=custom_level,
        pcr_low=pcr_low,
        pcr_high=pcr_high,
        use_kama_exit=use_kama_exit,
        cost_mode=cost_mode,
        round_trip_cost_pct=round_trip_cost_pct,
        brokerage_per_order_inr=brokerage_per_order_inr,
        slippage_pts_per_leg=slippage_pts_per_leg,
        capital_inr=capital_inr,
        lots=lots,
        record_trades=True,
    )

    cap = max(10000.0, float(capital_inr))
    ref_spot = ctx.bars[-1]["close"] if ctx.bars else 63000.0
    est_margin = round(_estimated_margin_inr(sym_upper, ref_spot, strategy, ctx.lot_size) * max(1, int(lots)), 0)
    naked_margin = round(_estimated_margin_inr(sym_upper, ref_spot, "short_strangle", ctx.lot_size) * max(1, int(lots)), 0)

    # Equity curve & Daily / Weekly / Monthly breakdown
    equity_curve = []
    by_day = defaultdict(lambda: {"period": "", "trades": 0, "wins": 0, "gross_pct": 0.0, "cost_pct": 0.0, "net_pct": 0.0, "net_inr": 0.0})
    by_week = defaultdict(lambda: {"period": "", "trades": 0, "wins": 0, "gross_pct": 0.0, "cost_pct": 0.0, "net_pct": 0.0, "net_inr": 0.0})
    by_month = defaultdict(lambda: {"period": "", "trades": 0, "wins": 0, "gross_pct": 0.0, "cost_pct": 0.0, "net_pct": 0.0, "net_inr": 0.0})
    cg = 0.0
    cn = 0.0
    pk = 0.0
    for t in trades:
        cg += t["gross_pct"]
        cn += t["net_pct"]
        if cn > pk:
            pk = cn
        dd_pt = -(pk - cn)
        equity_curve.append({
            "time": t["exit_time"],
            "cum_gross_pct": round(cg, 3),
            "cum_net_pct": round(cn, 3),
            "cum_net_inr": round(cap * (cn / 100.0), 2),
            "drawdown_pct": round(dd_pt, 3),
            "drawdown_inr": round(cap * (dd_pt / 100.0), 0),
        })
        dk = t["exit_time"][:10]
        try:
            d_obj = datetime.fromisoformat(dk).date()
            iy, iw, _ = d_obj.isocalendar()
            wk = f"{iy}-W{iw:02d}"
            mk = dk[:7]
        except ValueError:
            wk, mk = dk, dk[:7]
        for bmap, key in ((by_day, dk), (by_week, wk), (by_month, mk)):
            s = bmap[key]
            s["period"] = key
            s["trades"] += 1
            if t["net_pct"] > 0:
                s["wins"] += 1
            s["gross_pct"] += t["gross_pct"]
            s["cost_pct"] += t["cost_pct"]
            s["net_pct"] += t["net_pct"]
            s["net_inr"] += t["net_inr"]

    def _fin(bmap):
        out = []
        run = 0.0
        for k in sorted(bmap.keys()):
            s = bmap[k]
            run += s["net_pct"]
            out.append({
                "period": s["period"],
                "trades": s["trades"],
                "win_rate_pct": round(s["wins"] / s["trades"] * 100.0, 1) if s["trades"] else None,
                "gross_pct": round(s["gross_pct"], 3),
                "cost_pct": round(s["cost_pct"], 3),
                "net_pct": round(s["net_pct"], 3),
                "cum_net_pct": round(run, 3),
                "net_inr": round(s["net_inr"], 2),
            })
        return out

    h_label = HORIZON_LABELS.get(horizon, horizon)
    _, _, e_lbl = parse_hhmm(entry_time, "09:40")
    _, _, x_lbl = parse_hhmm(exit_time, "15:25")
    params = {
        "category": "option_suite",
        "strategy": strategy,
        "symbol": sym_upper,
        "mode": mode_c,
        "timeframe": f"{e_lbl}-{x_lbl}" if mode_c == "intraday" else f"Pos({positional_hold_days}d)",
        "horizon": horizon,
        "horizon_label": h_label,
        "entry_time": e_lbl,
        "exit_time": x_lbl,
        "positional_hold_days": positional_hold_days,
        "otm_steps": otm_steps,
        "wing_steps": wing_steps,
        "strike_mode": strike_mode,
        "short_sd_mult": short_sd_mult,
        "wing_sd_mult": wing_sd_mult,
        "adjustment": adjustment,
        "sl_pct": sl_pct,
        "target_pct": target_pct,
        "leg_sl_pct": leg_sl_pct,
        "breach_pct": breach_pct,
        "entry_filter": entry_filter,
        "adx_max": adx_max,
        "rsi_band": rsi_band,
        "open_range_max": open_range_max,
        "min_iv_pct": min_iv_pct,
        "max_iv_pct": max_iv_pct,
        "min_adx_trend": min_adx_trend,
        "target_delta": target_delta,
        "trail_sl_pct": trail_sl_pct,
        "custom_level": custom_level,
        "pcr_low": pcr_low,
        "pcr_high": pcr_high,
        "use_kama_exit": use_kama_exit,
        "cost_mode": cost_mode,
        "round_trip_cost_pct": round_trip_cost_pct,
        "brokerage_per_order_inr": brokerage_per_order_inr,
        "slippage_pts_per_leg": slippage_pts_per_leg,
        "capital_inr": cap,
        "lots": lots,
    }
    run_name = f"OPT · {sym_upper} {strategy} ({mode_c} {e_lbl}→{x_lbl}, {adjustment}, filter:{entry_filter}, {h_label})"
    result = {
        "status": "ok",
        "run_name": run_name,
        "params": params,
        "metrics": metrics,
        "margin_info": {
            "lot_size": ctx.lot_size,
            "lots": lots,
            "estimated_margin_inr": est_margin,
            "naked_margin_inr": naked_margin,
            "margin_saved_pct": round(max(0.0, (1.0 - est_margin / max(1.0, naked_margin)) * 100.0), 1),
            "roi_on_margin_pct": round((metrics["net_pnl_inr"] / max(1.0, est_margin)) * 100.0, 2),
        },
        "data_fidelity": {
            "real_snapshot_pct": ctx.real_snap_pct,
            "bs_modeled_pct": round(100.0 - ctx.real_snap_pct, 1),
            "bars_evaluated": ctx.n,
            "trading_days": len(ctx.days_sorted),
        },
        "equity_curve": equity_curve,
        "period_breakdown": {"daily": _fin(by_day), "weekly": _fin(by_week), "monthly": _fin(by_month)},
        "trades": trades,
    }

    if save:
        run_id, backend = save_backtest_run(result, sqlite_path=sqlite_path)
        result["run_id"] = run_id
        result["storage_backend"] = backend
    return result


def compare_option_adjustments(**kwargs) -> dict:
    """Run the EXACT same option setup across all 4 Adjustment methods side-by-side!"""
    sym_upper = str(kwargs.get("symbol") or "BANKNIFTY").upper().strip()
    if sym_upper not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym_upper}")
    horizon = str(kwargs.get("horizon") or "3m")
    ctx = _OptionSimContext(sym_upper, horizon, start_date=kwargs.get("start_date"), end_date=kwargs.get("end_date"))

    sim_kwargs = {k: v for k, v in kwargs.items() if k not in ("symbol", "horizon", "adjustment", "start_date", "end_date", "save", "sqlite_path")}
    rows = []
    for adj_key, adj_label in OPTION_ADJUSTMENTS.items():
        _, summary = _simulate_option_trades(ctx, adjustment=adj_key, record_trades=False, **sim_kwargs)
        rows.append({
            "adjustment": adj_key,
            "label": adj_label,
            **summary,
        })
    rows.sort(key=lambda r: (r["net_pnl_pct"], r["profit_factor"]), reverse=True)
    return {
        "status": "ok",
        "symbol": sym_upper,
        "horizon": horizon,
        "data_fidelity": {"real_snapshot_pct": ctx.real_snap_pct, "trading_days": len(ctx.days_sorted)},
        "comparison": rows,
    }


def optimize_option_strategies(
    *,
    symbol: str = "BANKNIFTY",
    mode: str = "intraday",
    horizon: str = "3m",
    strategies: list[str] | None = None,
    entry_times: list[str] | None = None,
    exit_time: str = "15:25",
    positional_hold_days: int = 5,
    adjustments: list[str] | None = None,
    entry_filters: list[str] | None = None,
    otm_steps_list: list[int] | None = None,
    wing_steps: int = 2,
    strike_mode: str = "steps",
    short_sd_mult: float = 1.0,
    wing_sd_mult: float = 2.0,
    sl_list: list[float] | None = None,
    target_list: list[float] | None = None,
    leg_sl_pct: float = 35.0,
    breach_pct: float = 0.85,
    adx_max_list: list[float] | None = None,
    min_iv_list: list[float] | None = None,
    max_iv_list: list[float] | None = None,
    target_delta_list: list[float] | None = None,
    trail_sl_pct: float = 0.0,
    min_adx_trend: float = 20.0,
    custom_level: float = 0.0,
    use_kama_exit: bool = False,
    pcr_band_list: list[tuple[float, float]] | None = None,
    cost_mode: str = "pct",
    round_trip_cost_pct: float = 0.35,
    brokerage_per_order_inr: float = 20.0,
    slippage_pts_per_leg: float = 2.0,
    capital_inr: float = 200000.0,
    lots: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    top_k: int = 5,
    min_trades: int = 3,
    max_evaluations: int = 0,
) -> dict:
    """Grid-search Entry Times × Strategies × Adjustments × OTM Steps × SL/Target × Tech/PCR/IV Filters -> Top 5!"""
    sym_upper = str(symbol or "BANKNIFTY").upper().strip()
    if sym_upper not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym_upper}")
    mode_c = "positional" if str(mode).lower() == "positional" else "intraday"
    _, _, exit_lbl = parse_hhmm(exit_time, "15:25")

    strat_list = [s for s in (strategies or ["short_straddle", "short_strangle", "iron_condor", "iron_butterfly"]) if s in OPTION_STRATEGIES] or ["short_strangle"]
    adj_list = [a for a in (adjustments or list(OPTION_ADJUSTMENTS.keys())) if a in OPTION_ADJUSTMENTS] or ["none"]
    filt_list = [f for f in (entry_filters or ["none", "calm_adx_rsi", "iv_filter", "pcr_neutral"]) if f in OPTION_ENTRY_FILTERS] or ["none"]
    time_list = []
    for t in (entry_times or ["09:20", "09:40", "10:15"]):
        _, _, tl = parse_hhmm(t, "09:40")
        if tl not in time_list:
            time_list.append(tl)
    otms = [max(0, int(x)) for x in (otm_steps_list or [1, 2, 3])]
    sls = [max(0.0, float(x)) for x in (sl_list or [25.0, 35.0, 50.0])]
    tgs = [max(0.0, float(x)) for x in (target_list or [40.0, 60.0, 0.0])]
    adx_vals = [float(x) for x in (adx_max_list or [20.0, 26.0])]
    iv_vals = [float(x) for x in (min_iv_list or [12.0, 16.0])]
    max_iv_vals = [float(x) for x in (max_iv_list or [18.0, 24.0])]
    delta_vals = [float(x) for x in (target_delta_list or [0.50, 0.65])]
    pcr_vals = pcr_band_list or [(0.75, 1.25), (0.85, 1.15)]

    # Build clean non-redundant grid (only expand relevant parameters for each strategy/filter!)
    grid = []
    for st, et, adj, flt, otm, sl, tg in itertools.product(strat_list, time_list, adj_list, filt_list, otms, sls, tgs):
        is_buy = st in BUYING_STRATEGIES
        # Buying strategies don't use Seller Adjustments or OTM steps (they use Target Delta!)
        if is_buy and adj != adj_list[0]:
            continue
        if (is_buy or strike_mode == "sd" or st in ("short_straddle", "iron_butterfly")) and otm != otms[0]:
            continue
        d_iter = delta_vals if (is_buy and st != "long_straddle_breakout") else [0.55]
        eff_adj = "none" if is_buy else adj
        for td in d_iter:
            if flt in ("calm_adx_rsi", "iv_adx_pcr_combo"):
                for ax in adx_vals:
                    for ivm in (iv_vals if flt == "iv_adx_pcr_combo" else [13.0]):
                        grid.append((st, et, eff_adj, flt, otm, sl, tg, ax, ivm, 22.0, td, 0.75, 1.25))
            elif flt == "iv_filter":
                for ivm in iv_vals:
                    grid.append((st, et, eff_adj, flt, otm, sl, tg, 22.0, ivm, 22.0, td, 0.75, 1.25))
            elif flt in ("tech_adx_trend", "tech_pcr_greeks", "iv_rising_buy"):
                for miv in max_iv_vals:
                    grid.append((st, et, eff_adj, flt, otm, sl, tg, 22.0, 13.0, miv, td, 0.75, 1.25))
            elif flt in ("pcr_neutral", "pcr_directional"):
                for pl, ph in pcr_vals:
                    grid.append((st, et, eff_adj, flt, otm, sl, tg, 22.0, 13.0, 22.0, td, pl, ph))
            else:
                grid.append((st, et, eff_adj, flt, otm, sl, tg, 22.0, 13.0, max_iv_vals[0], td, 0.75, 1.25))

    total_space = len(grid)
    # `max_evaluations = 0` means FULL 100% exhaustive evaluation (with safety ceiling 5000 for extreme 25k+ grids!)
    eff_cap = 5000 if int(max_evaluations or 0) <= 0 else min(5000, int(max_evaluations))
    if len(grid) > eff_cap:
        idxs = np.linspace(0, len(grid) - 1, eff_cap).round().astype(int)
        grid = [grid[i] for i in sorted(set(idxs.tolist()))]

    ctx = _OptionSimContext(sym_upper, horizon, start_date=start_date, end_date=end_date)
    results = []
    evaluated = 0

    for st, et, adj, flt, otm, sl, tg, ax, ivm, miv, td, pl, ph in grid:
        evaluated += 1
        _, summary = _simulate_option_trades(
            ctx,
            mode=mode_c,
            strategy=st,
            adjustment=adj,
            entry_time=et,
            exit_time=exit_lbl,
            positional_hold_days=positional_hold_days,
            otm_steps=otm,
            wing_steps=wing_steps,
            strike_mode=strike_mode,
            short_sd_mult=short_sd_mult,
            wing_sd_mult=wing_sd_mult,
            sl_pct=sl,
            target_pct=tg,
            leg_sl_pct=leg_sl_pct,
            breach_pct=breach_pct,
            entry_filter=flt,
            adx_max=ax,
            min_iv_pct=ivm,
            max_iv_pct=miv,
            min_adx_trend=min_adx_trend,
            target_delta=td,
            trail_sl_pct=trail_sl_pct,
            custom_level=custom_level,
            use_kama_exit=use_kama_exit,
            pcr_low=pl,
            pcr_high=ph,
            cost_mode=cost_mode,
            round_trip_cost_pct=round_trip_cost_pct,
            brokerage_per_order_inr=brokerage_per_order_inr,
            slippage_pts_per_leg=slippage_pts_per_leg,
            capital_inr=capital_inr,
            lots=lots,
            record_trades=False,
        )
        if summary["total_trades"] == 0:
            continue
        score = 0.55 * summary["net_pnl_pct"] + 0.45 * summary["oos_net_pnl_pct"] - 0.40 * summary["max_drawdown_pct"]
        filt_desc = (
            "Time-Only" if flt == "none" else
            f"ADX≤{ax:g}" if flt == "calm_adx_rsi" else
            f"IV≥{ivm:g}%" if flt == "iv_filter" else
            f"PCR({pl:g}-{ph:g})" if flt in ("pcr_neutral", "pcr_directional") else
            f"IV≥{ivm:g}%+ADX≤{ax:g}" if flt == "iv_adx_pcr_combo" else
            f"Trend+ADX≥{min_adx_trend:g}+IV≤{miv:g}%" if flt == "tech_adx_trend" else
            f"Tech+PCR+IV≤{miv:g}%" if flt == "tech_pcr_greeks" else
            f"Rising-IV+Trend(IV≤{miv:g}%)" if flt == "iv_rising_buy" else
            "ORB Breakout" if flt == "orb_breakout" else
            "Major S/R Breakout" if flt == "sr_breakout" else
            "Major S/R Bounce" if flt == "sr_bounce" else
            "±1σ SD Breakout" if flt == "sd1_breakout" else
            "±2σ/3σ SD Reversion" if flt == "sd2_reversion" else
            f"Level {custom_level:g}" if flt == "custom_level" else
            "ST+RSI Trend"
        )
        sl_s = f"SL={sl:g}%" if sl > 0 else "No-SL"
        tg_s = f"TG={tg:g}%" if tg > 0 else "No-TG"
        is_buy = st in BUYING_STRATEGIES
        otm_s = (
            f"Δ={td:.2f}" if (is_buy and st != "long_straddle_breakout") else
            f"{short_sd_mult:g}σ/{wing_sd_mult:g}σ" if strike_mode == "sd" else
            "ATM" if (st in ("short_straddle", "iron_butterfly", "long_straddle_breakout") or otm == 0) else
            f"±{otm}OTM"
        )
        results.append({
            "strategy": st,
            "entry_time": et,
            "exit_time": exit_lbl,
            "adjustment": adj,
            "entry_filter": flt,
            "params_label": f"{st} ({otm_s}) · {et}→{exit_lbl} · {adj} · {filt_desc} · {sl_s}/{tg_s}",
            **summary,
            "score": round(score, 3),
            "apply_payload": {
                "symbol": sym_upper,
                "mode": mode_c,
                "strategy": st,
                "adjustment": adj,
                "horizon": horizon,
                "entry_time": et,
                "exit_time": exit_lbl,
                "positional_hold_days": positional_hold_days,
                "otm_steps": otm,
                "wing_steps": wing_steps,
                "strike_mode": strike_mode,
                "short_sd_mult": short_sd_mult,
                "wing_sd_mult": wing_sd_mult,
                "sl_pct": sl,
                "target_pct": tg,
                "leg_sl_pct": leg_sl_pct,
                "breach_pct": breach_pct,
                "entry_filter": flt,
                "adx_max": ax,
                "min_iv_pct": ivm,
                "max_iv_pct": miv,
                "min_adx_trend": min_adx_trend,
                "target_delta": td,
                "trail_sl_pct": trail_sl_pct,
                "custom_level": custom_level,
                "use_kama_exit": use_kama_exit,
                "pcr_low": pl,
                "pcr_high": ph,
                "cost_mode": cost_mode,
                "round_trip_cost_pct": round_trip_cost_pct,
                "brokerage_per_order_inr": brokerage_per_order_inr,
                "slippage_pts_per_leg": slippage_pts_per_leg,
                "capital_inr": capital_inr,
                "lots": lots,
            },
        })

    eligible = [r for r in results if r["total_trades"] >= max(1, int(min_trades))] or results
    eligible.sort(key=lambda r: (r["score"], r["net_pnl_pct"], r["profit_factor"]), reverse=True)
    top_rows = eligible[: max(1, min(20, int(top_k)))]
    for idx, r in enumerate(top_rows, start=1):
        r["rank"] = idx

    return {
        "status": "ok",
        "symbol": sym_upper,
        "mode": mode_c,
        "horizon": horizon,
        "horizon_label": HORIZON_LABELS.get(horizon, horizon),
        "total_combinations_space": total_space,
        "evaluated_combinations": evaluated,
        "valid_results_count": len(results),
        "data_fidelity": {"real_snapshot_pct": ctx.real_snap_pct, "trading_days": len(ctx.days_sorted)},
        "top_results": top_rows,
    }


def compute_daily_sd_profile(
    symbol: str = "BANKNIFTY",
    *,
    live_ltp: float | None = None,
    atm_iv_pct: float | None = None,
    dte_days: float | None = None,
    window: int = 20,
) -> dict:
    """Compute Dhan-style 20-Session Rolling Daily Return SD (±1σ, ±2σ, ±3σ) + IV-Implied SD + Real Coverage Proof."""
    sym_upper = str(symbol or "BANKNIFTY").upper().strip()
    if sym_upper not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym_upper}")

    bars, _ = _load_raw_bars_with_warmup(sym_upper, "1d", "6m")
    if len(bars) < 3:
        return {"symbol": sym_upper, "available": False}

    today_ist = datetime.now(IST).date()
    last_bar_date = bars[-1]["timestamp"].astimezone(IST).date()
    if last_bar_date == today_ist and len(bars) >= 3:
        anchor_bar = bars[-2]
        ret_bars = bars[:-1]
        spot = float(live_ltp) if (live_ltp is not None and float(live_ltp) > 0) else float(bars[-1]["close"])
        session_mode = "LIVE TODAY"
        today_hi = float(bars[-1]["high"])
        today_lo = float(bars[-1]["low"])
    else:
        anchor_bar = bars[-1]
        ret_bars = bars
        spot = float(live_ltp) if (live_ltp is not None and float(live_ltp) > 0) else float(bars[-1]["close"])
        session_mode = "NEXT SESSION BANDS"
        today_hi = float(bars[-1]["high"])
        today_lo = float(bars[-1]["low"])

    anchor_close = float(anchor_bar["close"])
    anchor_date = anchor_bar["timestamp"].astimezone(IST).strftime("%Y-%m-%d")

    closes = [float(b["close"]) for b in ret_bars]
    rets = [((closes[i] - closes[i - 1]) / closes[i - 1]) for i in range(1, len(closes)) if closes[i - 1] > 0]
    w = max(5, int(window))
    recent_rets = rets[-w:] if len(rets) >= 5 else rets
    fallback_sd = 0.009 if sym_upper == "BANKNIFTY" else 0.014
    sd_20d = float(np.std(recent_rets, ddof=1)) if len(recent_rets) >= 5 else fallback_sd
    sd_20d = max(0.003, min(0.08, sd_20d))
    sd1_pts = anchor_close * sd_20d

    z_score = (spot - anchor_close) / max(1e-6, sd1_pts)
    abs_z = abs(z_score)
    if abs_z < 1.0:
        zone, zone_tone = "INSIDE ±1σ (Normal)", "neutral"
    elif abs_z < 2.0:
        zone = "ABOVE +1σ (Breakout)" if z_score > 0 else "BELOW −1σ (Breakdown)"
        zone_tone = "bull" if z_score > 0 else "bear"
    elif abs_z < 3.0:
        zone = "STRETCHED +2σ (Overbought)" if z_score > 0 else "STRETCHED −2σ (Oversold)"
        zone_tone = "warn"
    else:
        zone = "FAT-TAIL +3σ SHOCK" if z_score > 0 else "FAT-TAIL −3σ SHOCK"
        zone_tone = "warn"

    # Real Historical Proof across completed 6m sessions (Close-inside vs Intraday-High-Low-inside!)
    eval_n = 0
    c_in_1 = c_in_2 = c_in_3 = intra_in_1 = breach_3 = 0
    for i in range(w + 1, len(bars)):
        prev_c = float(bars[i - 1]["close"])
        if prev_c <= 0:
            continue
        hist_r = [
            (float(bars[j]["close"]) - float(bars[j - 1]["close"])) / float(bars[j - 1]["close"])
            for j in range(i - w, i)
            if float(bars[j - 1]["close"]) > 0
        ]
        if len(hist_r) < 5:
            continue
        s_val = float(np.std(hist_r, ddof=1))
        if s_val <= 1e-6:
            continue
        eval_n += 1
        c_ret = abs((float(bars[i]["close"]) - prev_c) / prev_c)
        hi_ret = (float(bars[i]["high"]) - prev_c) / prev_c
        lo_ret = (float(bars[i]["low"]) - prev_c) / prev_c
        if c_ret <= s_val:
            c_in_1 += 1
        if c_ret <= 2.0 * s_val:
            c_in_2 += 1
        if c_ret <= 3.0 * s_val:
            c_in_3 += 1
        else:
            breach_3 += 1
        if hi_ret <= s_val and lo_ret >= -s_val:
            intra_in_1 += 1

    # IV-Implied 1-Day SD (Spot * IV / sqrt(252)) & Expiry SD (Spot * IV * sqrt(DTE / 365))
    iv_1d_pts = None
    iv_exp_pts = None
    eff_iv = float(atm_iv_pct) if (atm_iv_pct is not None and float(atm_iv_pct) > 1.0) else None
    eff_dte = float(dte_days) if (dte_days is not None and float(dte_days) > 0) else 7.0
    if eff_iv is not None:
        iv_dec = eff_iv / 100.0
        iv_1d_pts = round(spot * iv_dec / math.sqrt(252.0), 2)
        iv_exp_pts = round(spot * iv_dec * math.sqrt(max(1.0, eff_dte) / 365.0), 2)

    return {
        "symbol": sym_upper,
        "available": True,
        "session_mode": session_mode,
        "anchor_date": anchor_date,
        "anchor_close": round(anchor_close, 2),
        "live_spot": round(spot, 2),
        "today_high": round(today_hi, 2),
        "today_low": round(today_lo, 2),
        "sd_window": w,
        "sd_20d_pct": round(sd_20d * 100.0, 2),
        "sd1_pts": round(sd1_pts, 2),
        "sd2_pts": round(2.0 * sd1_pts, 2),
        "sd3_pts": round(3.0 * sd1_pts, 2),
        "sd1_low": round(anchor_close - sd1_pts, 2),
        "sd1_high": round(anchor_close + sd1_pts, 2),
        "sd2_low": round(anchor_close - 2.0 * sd1_pts, 2),
        "sd2_high": round(anchor_close + 2.0 * sd1_pts, 2),
        "sd3_low": round(anchor_close - 3.0 * sd1_pts, 2),
        "sd3_high": round(anchor_close + 3.0 * sd1_pts, 2),
        "z_score": round(z_score, 2),
        "zone": zone,
        "zone_tone": zone_tone,
        "atm_iv_pct": round(eff_iv, 2) if eff_iv is not None else None,
        "iv_1d_pts": iv_1d_pts,
        "iv_1d_low": round(spot - iv_1d_pts, 2) if iv_1d_pts is not None else None,
        "iv_1d_high": round(spot + iv_1d_pts, 2) if iv_1d_pts is not None else None,
        "iv_dte_days": round(eff_dte, 1) if iv_exp_pts is not None else None,
        "iv_exp_pts": iv_exp_pts,
        "iv_exp_low": round(spot - iv_exp_pts, 2) if iv_exp_pts is not None else None,
        "iv_exp_high": round(spot + iv_exp_pts, 2) if iv_exp_pts is not None else None,
        "history_proof": {
            "sessions_evaluated": eval_n,
            "close_in_1s_pct": round(c_in_1 / eval_n * 100.0, 1) if eval_n else None,
            "close_in_2s_pct": round(c_in_2 / eval_n * 100.0, 1) if eval_n else None,
            "close_in_3s_pct": round(c_in_3 / eval_n * 100.0, 1) if eval_n else None,
            "intraday_in_1s_pct": round(intra_in_1 / eval_n * 100.0, 1) if eval_n else None,
            "intraday_breach_1s_pct": round((1.0 - intra_in_1 / eval_n) * 100.0, 1) if eval_n else None,
            "breach_3s_count": breach_3,
        },
    }


def compute_all_symbols_daily_sd(rows_by_symbol: dict | None = None, dte_days: float | None = None) -> dict:
    """Compute Daily Intraday ±1σ / ±2σ / ±3σ bands for BANKNIFTY + all 11 banking stocks."""
    rmap = rows_by_symbol or {}
    out_rows = []
    bn_profile = None
    for sym in ALLOWED_SYMBOLS:
        info = rmap.get(sym) or {}
        try:
            prof = compute_daily_sd_profile(
                sym,
                live_ltp=info.get("spot") or info.get("ltp"),
                atm_iv_pct=info.get("atm_iv_pct"),
                dte_days=dte_days,
            )
            if prof.get("available"):
                out_rows.append(prof)
                if sym == "BANKNIFTY":
                    bn_profile = prof
        except Exception:
            continue
    return {"banknifty": bn_profile, "rows": out_rows}


def compute_symbol_correlation_matrix(window_long: int = 60, window_short: int = 20) -> dict:
    """Compute 12×12 Pearson Return Correlation Matrix + Strongest Moving Pairs + BANKNIFTY Beta Leaders."""
    ordered_syms = ["BANKNIFTY"] + [s for s in ALLOWED_SYMBOLS if s != "BANKNIFTY"]
    ret_by_sym: dict[str, dict] = {}

    for sym in ordered_syms:
        try:
            bars, _ = _load_raw_bars_with_warmup(sym, "1d", "6m")
        except Exception:
            continue
        if len(bars) < 6:
            continue
        # Deduplicate by IST trading date keeping last bar
        by_d = {}
        for b in bars:
            by_d[b["timestamp"].astimezone(IST).date()] = float(b["close"])
        ds = sorted(by_d.keys())
        rmap = {}
        for i in range(1, len(ds)):
            prev_c = by_d[ds[i - 1]]
            if prev_c > 0:
                rmap[ds[i]] = (by_d[ds[i]] - prev_c) / prev_c
        if len(rmap) >= 5:
            ret_by_sym[sym] = rmap

    syms = [s for s in ordered_syms if s in ret_by_sym]
    if len(syms) < 2:
        return {"available": False, "symbols": syms, "matrix_60d": {}, "matrix_20d": {}, "strongest_pairs": [], "banknifty_leaders": []}

    def _pair_corr(sa: str, sb: str, max_n: int) -> tuple[float | None, int]:
        ra, rb = ret_by_sym[sa], ret_by_sym[sb]
        common = sorted(set(ra.keys()) & set(rb.keys()))
        if max_n > 0:
            common = common[-max_n:]
        if len(common) < 5:
            return None, len(common)
        xa = np.array([ra[d] for d in common], dtype=np.float64)
        xb = np.array([rb[d] for d in common], dtype=np.float64)
        if np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
            return 0.0, len(common)
        val = float(np.corrcoef(xa, xb)[0, 1])
        if math.isnan(val):
            return 0.0, len(common)
        return round(max(-1.0, min(1.0, val)), 2), len(common)

    def _strength(r: float) -> tuple[str, str]:
        ar = abs(r)
        if r < -0.35:
            return "Inverse", "neg"
        if ar >= 0.75:
            return "Very Strong", "vstrong"
        if ar >= 0.55:
            return "Strong", "strong"
        if ar >= 0.35:
            return "Moderate", "mod"
        return "Weak / Independent", "weak"

    mat_long: dict[str, dict[str, float | None]] = {s: {} for s in syms}
    mat_short: dict[str, dict[str, float | None]] = {s: {} for s in syms}
    pairs = []
    max_sessions = 0

    for i, sa in enumerate(syms):
        for j, sb in enumerate(syms):
            if i == j:
                mat_long[sa][sb] = 1.0
                mat_short[sa][sb] = 1.0
                continue
            if j < i:
                mat_long[sa][sb] = mat_long[sb][sa]
                mat_short[sa][sb] = mat_short[sb][sa]
                continue
            r_l, n_l = _pair_corr(sa, sb, window_long)
            r_s, _ = _pair_corr(sa, sb, window_short)
            mat_long[sa][sb] = r_l
            mat_short[sa][sb] = r_s
            max_sessions = max(max_sessions, n_l)
            if r_l is not None:
                lbl, tone = _strength(r_l)
                pairs.append({
                    "sym_a": sa,
                    "sym_b": sb,
                    "corr_60d": r_l,
                    "corr_20d": r_s,
                    "sessions": n_l,
                    "strength": lbl,
                    "tone": tone,
                    "pair_type": "Index–Stock" if ("BANKNIFTY" in (sa, sb)) else "Stock–Stock",
                })

    pairs.sort(key=lambda x: abs(x["corr_60d"]), reverse=True)

    # BANKNIFTY Correlation & Beta Leaders (how tightly + how strongly each bank moves with BANKNIFTY!)
    bn_leaders = []
    if "BANKNIFTY" in ret_by_sym:
        rbn = ret_by_sym["BANKNIFTY"]
        for sym in syms:
            if sym == "BANKNIFTY":
                continue
            r_l = mat_long["BANKNIFTY"].get(sym)
            r_s = mat_short["BANKNIFTY"].get(sym)
            common = sorted(set(rbn.keys()) & set(ret_by_sym[sym].keys()))[-window_long:]
            beta = None
            if len(common) >= 5:
                xb = np.array([rbn[d] for d in common], dtype=np.float64)
                xs = np.array([ret_by_sym[sym][d] for d in common], dtype=np.float64)
                var_b = float(np.var(xb))
                if var_b > 1e-12:
                    beta = round(float(np.cov(xs, xb, ddof=0)[0, 1] / var_b), 2)
            lbl, tone = _strength(r_l or 0.0)
            bn_leaders.append({
                "symbol": sym,
                "corr_60d": r_l,
                "corr_20d": r_s,
                "beta": beta,
                "strength": lbl,
                "tone": tone,
            })
        bn_leaders.sort(key=lambda x: (x["corr_60d"] if x["corr_60d"] is not None else -9.0), reverse=True)

    return {
        "available": True,
        "window_long": min(window_long, max_sessions) if max_sessions else window_long,
        "window_short": min(window_short, max_sessions) if max_sessions else window_short,
        "symbols": syms,
        "matrix_60d": mat_long,
        "matrix_20d": mat_short,
        "strongest_pairs": pairs[:12],
        "banknifty_leaders": bn_leaders,
    }


def get_live_major_sr_levels(symbol: str = "BANKNIFTY") -> dict:
    """Compute live Major Support & Resistance levels (Daily Pivots, 5D/20D Swings, Option OI Walls & ±1/2/3 SD)."""
    sym_upper = str(symbol or "BANKNIFTY").upper().strip()
    if sym_upper not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol: {sym_upper}")

    bars, _ = _load_raw_bars_with_warmup(sym_upper, "1d", "3m")
    if not bars:
        return {"status": "ok", "symbol": sym_upper, "available": False}

    last_bar = bars[-1]
    spot = round(float(last_bar["close"]), 2)
    prev = bars[-2] if len(bars) >= 2 else last_bar
    pdh, pdl, pdc = float(prev["high"]), float(prev["low"]), float(prev["close"])
    pp = (pdh + pdl + pdc) / 3.0
    r1 = 2.0 * pp - pdl
    s1 = 2.0 * pp - pdh
    r2 = pp + (pdh - pdl)
    s2 = pp - (pdh - pdl)
    win5 = bars[-6:-1] if len(bars) >= 6 else bars
    win20 = bars[-21:-1] if len(bars) >= 21 else bars
    res_5d = max(float(b["high"]) for b in win5)
    sup_5d = min(float(b["low"]) for b in win5)
    res_20d = max(float(b["high"]) for b in win20)
    sup_20d = min(float(b["low"]) for b in win20)

    # Also read latest Option Chain OI Support/Resistance Walls, ATM IV & DTE from `isoquant_options`!
    oi_res = None
    oi_sup = None
    pcr_val = None
    atm_iv = None
    dte_near = None
    try:
        from options_store.models import OptionChainSnapshot
        latest_obs = (
            OptionChainSnapshot.objects.using("options")
            .filter(underlying_symbol=sym_upper)
            .order_by("-observed_at")
            .values("observed_at", "expiry_date")
            .first()
        )
        if latest_obs:
            # Prefer nearest unexpired expiry if available
            exps = list(
                OptionChainSnapshot.objects.using("options")
                .filter(underlying_symbol=sym_upper, observed_at=latest_obs["observed_at"])
                .values_list("expiry_date", flat=True)
                .distinct()
            )
            near_exp = min(exps) if exps else latest_obs["expiry_date"]
            if near_exp:
                dte_near = max(1.0, float((near_exp - datetime.now(IST).date()).days))
            rows = list(
                OptionChainSnapshot.objects.using("options")
                .filter(underlying_symbol=sym_upper, observed_at=latest_obs["observed_at"], expiry_date=near_exp)
                .values("strike_price", "option_type", "open_interest", "implied_volatility")
            )
            ce_rows = [r for r in rows if r["option_type"] == "CE"]
            pe_rows = [r for r in rows if r["option_type"] == "PE"]
            if ce_rows:
                oi_res = float(max(ce_rows, key=lambda r: float(r["open_interest"] or 0.0))["strike_price"])
                step = _strike_step(sym_upper, spot)
                atm_k = round(spot / step) * step
                atm_row = min(ce_rows, key=lambda r: abs(float(r["strike_price"]) - atm_k))
                iv_raw = float(atm_row.get("implied_volatility") or 0.0)
                if iv_raw > 1.0:
                    atm_iv = iv_raw
            if pe_rows:
                oi_sup = float(max(pe_rows, key=lambda r: float(r["open_interest"] or 0.0))["strike_price"])
            ce_tot = sum(float(r["open_interest"] or 0.0) for r in ce_rows)
            pe_tot = sum(float(r["open_interest"] or 0.0) for r in pe_rows)
            if ce_tot > 0:
                pcr_val = round(pe_tot / ce_tot, 2)
    except Exception:
        pass

    sd_levels = compute_daily_sd_profile(sym_upper, live_ltp=spot, atm_iv_pct=atm_iv, dte_days=dte_near)

    return {
        "status": "ok",
        "symbol": sym_upper,
        "available": True,
        "spot": spot,
        "as_of": last_bar["timestamp"].astimezone(IST).strftime("%Y-%m-%d"),
        "major_resistances": [
            {"label": "20D Major High", "price": round(res_20d, 2)},
            {"label": "R2 (Classic)", "price": round(r2, 2)},
            {"label": "5D Swing High", "price": round(res_5d, 2)},
            {"label": "R1 (Classic)", "price": round(r1, 2)},
            {"label": "Prev Day High (PDH)", "price": round(pdh, 2)},
            *([{"label": "Call OI Wall (Options)", "price": round(oi_res, 2)}] if oi_res else []),
        ],
        "pivot": round(pp, 2),
        "major_supports": [
            {"label": "Prev Day Low (PDL)", "price": round(pdl, 2)},
            {"label": "S1 (Classic)", "price": round(s1, 2)},
            {"label": "5D Swing Low", "price": round(sup_5d, 2)},
            {"label": "S2 (Classic)", "price": round(s2, 2)},
            {"label": "20D Major Low", "price": round(sup_20d, 2)},
            *([{"label": "Put OI Wall (Options)", "price": round(oi_sup, 2)}] if oi_sup else []),
        ],
        "pcr": pcr_val,
        "sd_levels": sd_levels,
    }
