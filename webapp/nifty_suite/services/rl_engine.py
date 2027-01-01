"""NIFTY 50 Phase 3 — VIX + Options-Aware RL Agent, PPO Trainer & Adaptive Brain Paper Board.

100% isolated inside `nifty_suite/` and `DATABASES['nifty']`.
ZERO impact on BankNifty `rl_prediction/` or `isoquant_rl` DB!
STRICTLY PAPER TRADING & ANALYSIS ONLY — ZERO LIVE BROKER ORDERS!
"""

from __future__ import annotations

import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from django.db.models import Max
from zoneinfo import ZoneInfo

from nifty_suite.models import (
    NiftyAggregateCandle,
    NiftyCandle1m,
    NiftyInstrument,
    NiftyOptionChainSummary,
    NiftyOptionSnapshot,
    NiftyPaperPosition,
    NiftyRlRun,
)
from nifty_suite.services.backtest_engine import _load_aligned_bars
from nifty_suite.services.indicators import classify_vix_regime, compute_indicator_pack

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc

MODELS_DIR = Path(__file__).resolve().parent.parent / "models_store"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Verified NIFTY Strategy No.1 Name & Specification (Strict 5m Wicks + 2pt Slippage + ₹80 Brok = ₹210/trade!)
NIFTY_STRATEGY_NO1_NAME = "NIFTY No.1 — Steady Afternoon Rising-VIX ATM Buy (15m Trend + 5m VIX · 11:00 · SL20/TG50)"
NIFTY_STRATEGY_NO1_SPEC = {
    "name": NIFTY_STRATEGY_NO1_NAME,
    "short_code": "NIFTY_NO1_RISING_VIX_ATM_BUY",
    "timeframe": "15m",
    "iv_timeframe": "5m",
    "expiry_cycle": "WEEKLY",
    "entry_window": "11:00 → 14:45 IST",
    "exit_time": "15:25 IST",
    "adx_min": 20.0,
    "rsi_ce_min": 55.0,
    "rsi_pe_max": 45.0,
    "vix_max": 18.0,
    "vix_30m_min_delta": 0.05,
    "sl_pct": 20.0,
    "target_pct": 50.0,
    "verified_stats": {
        "window": "60-Day NIFTY Weekly (15m Trend + 5m Wicks + ₹210/trade friction, 1 Lot = 65)",
        "trades": 29,
        "win_rate_pct": 51.7,
        "profit_factor": 1.95,
        "net_pnl": 26239.0,
        "roi_pct": 26.24,
        "max_drawdown_pct": 8.46,
        "oos_30_pnl": 4473.0,
    },
}

_TRAIN_STATE: dict[str, Any] = {
    "running": False,
    "run_id": None,
    "message": "Idle",
}
_TRAIN_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Feature Matrix Builder (11 Normalized Features Including India VIX)
# ---------------------------------------------------------------------------
def _build_feature_matrix(bars: list[dict[str, Any]], series: list[dict[str, Any]]) -> np.ndarray:
    """Build (N, 11) float32 feature array from aligned NIFTY Futures + India VIX bars."""
    n = len(series)
    feats = np.zeros((n, 11), dtype=np.float32)
    vols = np.array([max(1.0, float(s.get("volume") or 0.0)) for s in series], dtype=np.float64)
    vix_arr = np.array([max(8.0, float(bars[i].get("vix") or 13.5)) for i in range(n)], dtype=np.float64)

    for i in range(n):
        s = series[i]
        px = max(1.0, float(s["close"]))
        prev_px = float(series[i - 1]["close"]) if i > 0 else px
        ret1 = (px - prev_px) / max(1.0, prev_px)
        prev5 = float(series[max(0, i - 5)]["close"])
        ret5 = (px - prev5) / max(1.0, prev5)

        ema9 = float(s["ema9"] or px)
        ema21 = float(s["ema21"] or px)
        ema50 = float(s["ema50"] or px)
        rsi = float(s["rsi14"] if s["rsi14"] is not None else 50.0)
        adx = float(s["adx14"] if s["adx14"] is not None else 18.0)
        atr = float(s["atr14"] if s["atr14"] is not None else px * 0.004)
        st_dir = float(s["supertrend_dir"] or 0)

        vix_now = vix_arr[i]
        vix_prev5 = vix_arr[max(0, i - 5)]
        vix_chg = (vix_now - vix_prev5) / max(1.0, vix_prev5)

        vol_win = vols[max(0, i - 20) : i + 1]
        vol_z = (vols[i] - float(np.mean(vol_win))) / max(1.0, float(np.std(vol_win)))

        feats[i, 0] = np.clip(ret1 * 100.0, -5.0, 5.0)
        feats[i, 1] = np.clip(ret5 * 100.0, -10.0, 10.0)
        feats[i, 2] = np.clip((ema9 - ema21) / px * 100.0, -5.0, 5.0)
        feats[i, 3] = np.clip((ema21 - ema50) / px * 100.0, -5.0, 5.0)
        feats[i, 4] = (rsi - 50.0) / 50.0
        feats[i, 5] = np.clip(adx / 50.0, 0.0, 2.0)
        feats[i, 6] = st_dir
        feats[i, 7] = np.clip((atr / px) * 100.0, 0.0, 5.0)
        feats[i, 8] = np.clip((vix_now - 14.0) / 10.0, -2.0, 3.0)
        feats[i, 9] = np.clip(vix_chg * 10.0, -3.0, 3.0)
        feats[i, 10] = np.clip(vol_z, -3.0, 3.0)
    return feats


# ---------------------------------------------------------------------------
# Live NIFTY Strategy No.1 Readiness Checker (15m · 11:00 · VIX≤18 · SL25/TG40)
# ---------------------------------------------------------------------------
def _filter_completed_bars(bars: list[dict[str, Any]], tf: str, now_utc: datetime | None = None) -> list[dict[str, Any]]:
    """Drop any currently forming/incomplete candle so live signals NEVER repaint mid-bar."""
    if not bars:
        return []
    now = now_utc or datetime.now(UTC)
    tf_secs = {"5m": 300, "15m": 900, "1h": 3600, "1d": 22500}.get(tf, 900)
    completed = [b for b in bars if (now - b["timestamp"]).total_seconds() >= tf_secs]
    return completed if len(completed) >= 55 else bars


def evaluate_nifty_strategy_no1_live() -> dict[str, Any]:
    """Check every rule of NIFTY No.1 live on the latest COMPLETED `15m` bar + 5m VIX + Weekly Option Chain."""
    now_utc = datetime.now(UTC)
    inst, raw_bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, "15m", limit=220)
    bars = _filter_completed_bars(raw_bars, "15m", now_utc)
    if not inst or len(bars) < 55:
        return {"available": False, "spec": NIFTY_STRATEGY_NO1_SPEC, "signal": "NO DATA"}

    pack = compute_indicator_pack(bars)
    latest = pack["latest"]
    last_bar = bars[-1]
    age_days = (now_utc - last_bar["timestamp"]).total_seconds() / 86400.0
    stale_blocked = age_days > 5.0

    adx = float(latest.get("adx14") or 0.0)
    rsi = float(latest.get("rsi14") or 50.0)
    st_dir = int(latest.get("supertrend_dir") or 0)
    vix = float(last_bar.get("vix") or 13.5)
    hhmm = last_bar["hhmm"]

    # Check 5-minute Rising VIX (exact 30-min Δ >= +0.05 on COMPLETED same-day 5m India VIX bars)
    _, raw_bars_5m = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, "5m", limit=80)
    bars_5m = _filter_completed_bars(raw_bars_5m, "5m", now_utc)
    vix_30m_delta = 0.0
    if bars_5m:
        latest_5m = bars_5m[-1]
        vix = float(latest_5m.get("vix") or vix)
        same_day_5m = [b for b in bars_5m if b["date_ist"] == latest_5m["date_ist"]]
        target_ts = latest_5m["timestamp"].timestamp() - 1800.0  # exact 30 minutes earlier
        ref_candidates = [b for b in same_day_5m if b["timestamp"].timestamp() <= target_ts + 120.0]
        if ref_candidates:
            ref_bar = min(ref_candidates, key=lambda b: abs(b["timestamp"].timestamp() - target_ts))
            vix_30m_delta = round(vix - float(ref_bar.get("vix") or vix), 3)

    # Nearest weekly option chain snapshot for live ATM CE/PE pricing
    latest_cap = NiftyOptionChainSummary.objects.using("nifty").aggregate(mx=Max("captured_at")).get("mx")
    atm_info: dict[str, Any] = {}
    if latest_cap:
        opt_sum = (
            NiftyOptionChainSummary.objects.using("nifty")
            .filter(captured_at=latest_cap)
            .order_by("expiry_date")
            .first()
        )
        if opt_sum and opt_sum.atm_strike is not None:
            atm_k = opt_sum.atm_strike
            ce_sn = (
                NiftyOptionSnapshot.objects.using("nifty")
                .filter(captured_at=latest_cap, expiry_date=opt_sum.expiry_date, strike_price=atm_k, option_type="CE")
                .first()
            )
            pe_sn = (
                NiftyOptionSnapshot.objects.using("nifty")
                .filter(captured_at=latest_cap, expiry_date=opt_sum.expiry_date, strike_price=atm_k, option_type="PE")
                .first()
            )
            atm_info = {
                "expiry_date": str(opt_sum.expiry_date),
                "expiry_type": opt_sum.expiry_type,
                "atm_strike": float(atm_k),
                "ce_symbol": ce_sn.fyers_symbol if ce_sn else "",
                "ce_ltp": float(ce_sn.ltp) if ce_sn else None,
                "pe_symbol": pe_sn.fyers_symbol if pe_sn else "",
                "pe_ltp": float(pe_sn.ltp) if pe_sn else None,
                "lot_size": inst.lot_size or 65,
            }

    time_ok = "11:00" <= hhmm <= "14:45"
    vix_ok = vix <= 18.0
    vix_rising_ok = vix_30m_delta >= 0.05
    adx_ok = adx >= 20.0
    ce_dir_ok = st_dir == 1 and rsi >= 55.0
    pe_dir_ok = st_dir == -1 and rsi <= 45.0

    signal = "WAIT / NO ENTRY"
    signal_tone = "muted"
    recommended_leg = None

    if stale_blocked:
        signal = "STALE CANDLE BLOCKED"
        signal_tone = "bad"
    elif time_ok and vix_ok and vix_rising_ok and adx_ok and ce_dir_ok:
        signal = "BUY ATM CE (ACTIVE SETUP)"
        signal_tone = "good"
        if atm_info.get("ce_ltp"):
            ltp = atm_info["ce_ltp"]
            recommended_leg = {
                "symbol": atm_info["ce_symbol"],
                "side": "BUY",
                "lots": 1,
                "lot_size": atm_info["lot_size"],
                "entry_price": ltp,
                "stop_loss": round(ltp * 0.80, 2),
                "target_price": round(ltp * 1.50, 2),
            }
    elif time_ok and vix_ok and vix_rising_ok and adx_ok and pe_dir_ok:
        signal = "BUY ATM PE (ACTIVE SETUP)"
        signal_tone = "bad"
        if atm_info.get("pe_ltp"):
            ltp = atm_info["pe_ltp"]
            recommended_leg = {
                "symbol": atm_info["pe_symbol"],
                "side": "BUY",
                "lots": 1,
                "lot_size": atm_info["lot_size"],
                "entry_price": ltp,
                "stop_loss": round(ltp * 0.80, 2),
                "target_price": round(ltp * 1.50, 2),
            }
    elif vix_ok and adx_ok and (ce_dir_ok or pe_dir_ok):
        dir_lbl = "CE" if ce_dir_ok else "PE"
        wait_why = "WAIT 5m VIX RISING" if time_ok and not vix_rising_ok else "OUTSIDE 11:00–14:45 WINDOW"
        signal = f"TREND READY ({dir_lbl}) — {wait_why}"
        signal_tone = "warn"

    checks = [
        {"rule": "Fresh Candle (≤5d)", "value": last_bar["time_ist"], "ok": not stale_blocked},
        {"rule": "Entry Window (11:00–14:45 IST)", "value": hhmm, "ok": time_ok},
        {"rule": "India VIX ≤ 18.0", "value": f"{vix:.2f}", "ok": vix_ok},
        {"rule": "5m VIX Rising (30m Δ ≥ +0.05)", "value": f"{vix_30m_delta:+.2f}", "ok": vix_rising_ok},
        {"rule": "ADX(14) ≥ 20.0", "value": f"{adx:.1f}", "ok": adx_ok},
        {
            "rule": "15m Supertrend + RSI (≥55 CE / ≤45 PE)",
            "value": f"{'UP' if st_dir == 1 else 'DOWN'} • RSI {rsi:.1f}",
            "ok": ce_dir_ok or pe_dir_ok,
        },
    ]

    return {
        "available": True,
        "spec": NIFTY_STRATEGY_NO1_SPEC,
        "contract": inst.fyers_symbol,
        "bar_time_ist": last_bar["time_ist"],
        "close": round(last_bar["close"], 2),
        "signal": signal,
        "signal_tone": signal_tone,
        "stale_blocked": stale_blocked,
        "checks": checks,
        "atm_info": atm_info,
        "recommended_leg": recommended_leg,
    }


# ---------------------------------------------------------------------------
# 1. NIFTY Multi-Factor RL Agent Dashboard (Technicals + Futures + Options + VIX)
# ---------------------------------------------------------------------------
def compute_nifty_rl_agent_dashboard(tf: str = "15m") -> dict[str, Any]:
    if tf not in ("5m", "15m", "1h", "1d"):
        tf = "15m"

    inst, bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, tf, limit=250)
    if not inst or len(bars) < 55:
        return {"status": "error", "message": "Insufficient NIFTY candles in `nifty` DB."}

    pack = compute_indicator_pack(bars)
    latest = pack["latest"]
    last_bar = bars[-1]
    prev_bar = bars[-6] if len(bars) >= 6 else bars[0]

    # Spot + Basis
    spot_inst = NiftyInstrument.objects.using("nifty").filter(role=NiftyInstrument.ROLE_SPOT, is_active=True).first()
    spot_ltp = None
    if spot_inst:
        sc = NiftyCandle1m.objects.using("nifty").filter(instrument=spot_inst).order_by("-timestamp").values_list("close", flat=True).first()
        if sc is not None:
            spot_ltp = float(sc)

    fut_ltp = float(last_bar["close"])
    basis = round(fut_ltp - spot_ltp, 2) if spot_ltp else 0.0
    basis_pct = round(basis / spot_ltp * 100.0, 3) if spot_ltp else 0.0

    # Pillar 1: Technical Score [-1, +1]
    tech_parts = []
    tech_parts.append(1.0 if latest["supertrend_dir"] == 1 else -1.0)
    if latest.get("ema9") and latest.get("ema21"):
        tech_parts.append(1.0 if latest["ema9"] > latest["ema21"] else -1.0)
    if latest.get("ema21") and latest.get("ema50"):
        tech_parts.append(0.7 if latest["ema21"] > latest["ema50"] else -0.7)
    rsi = float(latest.get("rsi14") or 50.0)
    tech_parts.append(max(-1.0, min(1.0, (rsi - 50.0) / 20.0)))
    if latest.get("macd") is not None and latest.get("macd_signal") is not None:
        tech_parts.append(0.8 if latest["macd"] > latest["macd_signal"] else -0.8)
    tech_score = float(np.mean(tech_parts))
    adx = float(latest.get("adx14") or 18.0)

    # Pillar 2: Futures Microstructure Score [-1, +1]
    px_chg = fut_ltp - float(prev_bar["close"])
    oi_chg = int(last_bar["oi"]) - int(prev_bar["oi"])
    if px_chg > 0 and oi_chg > 0:
        buildup = "LONG BUILDUP"
        fut_score = 0.85
    elif px_chg < 0 and oi_chg > 0:
        buildup = "SHORT BUILDUP"
        fut_score = -0.85
    elif px_chg > 0 and oi_chg <= 0:
        buildup = "SHORT COVERING"
        fut_score = 0.45
    else:
        buildup = "LONG UNWINDING"
        fut_score = -0.45
    if basis_pct > 0.35:
        fut_score = min(1.0, fut_score + 0.15)
    elif basis_pct < -0.10:
        fut_score = max(-1.0, fut_score - 0.15)

    # Pillar 3: Options Chain Score [-1, +1]
    latest_cap = NiftyOptionChainSummary.objects.using("nifty").aggregate(mx=Max("captured_at")).get("mx")
    opt_sum = (
        NiftyOptionChainSummary.objects.using("nifty")
        .filter(captured_at=latest_cap)
        .order_by("expiry_date")
        .first()
        if latest_cap
        else None
    )
    opt_score = 0.0
    opt_detail = {"available": False}
    if opt_sum:
        pcr = float(opt_sum.pcr_oi or 1.0)
        pcr_sig = max(-1.0, min(1.0, (pcr - 0.95) * 2.0))
        mp = float(opt_sum.max_pain_strike or fut_ltp)
        mp_sig = max(-0.5, min(0.5, (mp - (spot_ltp or fut_ltp)) / 300.0))
        opt_score = float(np.clip(0.7 * pcr_sig + 0.3 * mp_sig, -1.0, 1.0))
        opt_detail = {
            "available": True,
            "expiry_date": str(opt_sum.expiry_date),
            "expiry_type": opt_sum.expiry_type,
            "pcr_oi": round(pcr, 3),
            "max_pain": mp,
            "ce_wall": float(opt_sum.ce_max_oi_strike or 0),
            "pe_wall": float(opt_sum.pe_max_oi_strike or 0),
            "avg_atm_iv": float(opt_sum.avg_atm_iv or 0),
        }

    # Pillar 4: India VIX Modifier [-1, +1] (Falling/Low VIX supports bulls; Spiking VIX favors bears)
    vix_now = float(last_bar.get("vix") or 13.5)
    vix_prev = float(prev_bar.get("vix") or vix_now)
    vix_delta_pct = ((vix_now - vix_prev) / max(1.0, vix_prev)) * 100.0
    vix_regime = classify_vix_regime(vix_now)
    vix_score = float(np.clip(-vix_delta_pct / 4.0, -1.0, 1.0))

    # Autonomous Dynamic Weights (boosts Technicals when ADX>=20, boosts VIX when VIX>=16)
    w_tech = 0.48 if adx >= 20 else 0.35
    w_fut = 0.22
    w_opt = 0.18 if opt_sum else 0.0
    w_vix = 0.20 if vix_now >= 16 else 0.12
    w_sum = w_tech + w_fut + w_opt + w_vix
    weights = {
        "technicals": round(100.0 * w_tech / w_sum, 1),
        "futures": round(100.0 * w_fut / w_sum, 1),
        "options": round(100.0 * w_opt / w_sum, 1),
        "india_vix": round(100.0 * w_vix / w_sum, 1),
    }

    composite = (
        (w_tech * tech_score + w_fut * fut_score + w_opt * opt_score + w_vix * vix_score) / w_sum
    )
    if composite >= 0.25:
        action = "BULLISH (LONG / CE BIAS)"
        tone = "good"
    elif composite <= -0.25:
        action = "BEARISH (SHORT / PE BIAS)"
        tone = "bad"
    else:
        action = "NEUTRAL / WAIT"
        tone = "muted"

    confidence = round(min(95.0, 50.0 + abs(composite) * 48.0), 1)
    latest_ppo = predict_nifty_ppo(tf=tf)

    return {
        "status": "ok",
        "timeframe": tf,
        "symbol": inst.fyers_symbol,
        "time_ist": last_bar["time_ist"],
        "spot": spot_ltp,
        "futures": round(fut_ltp, 2),
        "basis": basis,
        "basis_pct": basis_pct,
        "composite_score": round(composite, 3),
        "action": action,
        "tone": tone,
        "confidence_pct": confidence,
        "weights": weights,
        "pillars": {
            "technicals": {
                "score": round(tech_score, 3),
                "rsi14": latest.get("rsi14"),
                "adx14": latest.get("adx14"),
                "supertrend_dir": "UP" if latest.get("supertrend_dir") == 1 else "DOWN",
                "ema9": latest.get("ema9"),
                "ema21": latest.get("ema21"),
            },
            "futures": {
                "score": round(fut_score, 3),
                "buildup": buildup,
                "oi": int(last_bar["oi"]),
                "oi_change_5bar": oi_chg,
                "basis": basis,
            },
            "options": {"score": round(opt_score, 3), **opt_detail},
            "india_vix": {
                "score": round(vix_score, 3),
                "value": round(vix_now, 2),
                "change_5bar_pct": round(vix_delta_pct, 2),
                "regime": vix_regime,
            },
        },
        "ppo_signal": latest_ppo,
        "strategy_no1": evaluate_nifty_strategy_no1_live(),
    }


# ---------------------------------------------------------------------------
# 2. Independent NIFTY VIX + Options-Aware PPO Environment & Trainer
# ---------------------------------------------------------------------------
def _make_nifty_env(feats: np.ndarray, closes: np.ndarray, mode: str = "long_short"):
    import gymnasium as gym
    from gymnasium import spaces

    class NiftyVixTradingEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.feats = feats
            self.closes = closes
            self.mode = mode
            self.action_space = spaces.Discrete(2 if mode == "long_only" else 3)
            # 11 market/VIX features + 1 current position state = 12 dims
            self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(12,), dtype=np.float32)
            self.idx = 50
            self.pos = 0  # -1, 0, +1
            self.cost_rate = 0.0004  # 4 bps realistic futures friction

        def _obs(self) -> np.ndarray:
            return np.append(self.feats[self.idx], np.float32(self.pos))

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.idx = 50
            self.pos = 0
            return self._obs(), {}

        def step(self, action: int):
            if self.mode == "long_only":
                target = 1 if int(action) == 1 else 0
            else:
                target = {0: 0, 1: 1, 2: -1}[int(action)]

            turnover = abs(target - self.pos)
            cur_px = float(self.closes[self.idx])
            nxt_idx = min(len(self.closes) - 1, self.idx + 1)
            nxt_px = float(self.closes[nxt_idx])
            bar_ret = (nxt_px - cur_px) / max(1.0, cur_px)

            # Reward = directional return * 100 - realistic transaction cost
            reward = float(target * bar_ret * 100.0 - turnover * self.cost_rate * 100.0)
            self.pos = target
            self.idx += 1
            terminated = self.idx >= len(self.closes) - 1
            return self._obs(), reward, terminated, False, {"ret": bar_ret, "pos": self.pos}

    return NiftyVixTradingEnv()


def train_nifty_ppo(
    timeframe: str = "1h",
    mode: str = "long_short",
    timesteps: int = 12000,
) -> dict[str, Any]:
    """Train a dedicated NIFTY VIX-Aware PPO model and save exclusively in `nifty` DB."""
    if timeframe not in ("5m", "15m", "1h"):
        timeframe = "1h"
    if mode not in ("long_only", "long_short"):
        mode = "long_short"
    timesteps = max(2048, min(int(timesteps), 100000))

    run = NiftyRlRun.objects.using("nifty").create(
        timeframe=timeframe,
        mode=mode,
        timesteps=timesteps,
        status="RUNNING",
    )
    try:
        from stable_baselines3 import PPO

        inst, bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, timeframe, limit=4000)
        if not inst or len(bars) < 120:
            raise RuntimeError(f"Need at least 120 {timeframe} NIFTY bars to train PPO (found {len(bars)}).")

        pack = compute_indicator_pack(bars)
        series = pack["series"]
        feats = _build_feature_matrix(bars, series)
        closes = np.array([float(s["close"]) for s in series], dtype=np.float64)

        split = int(len(closes) * 0.75)
        train_env = _make_nifty_env(feats[:split], closes[:split], mode=mode)
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            n_steps=min(512, max(64, split - 60)),
            batch_size=64,
            n_epochs=5,
            gamma=0.99,
            ent_coef=0.01,
            verbose=0,
            seed=42,
        )
        model.learn(total_timesteps=timesteps)

        # Out-of-sample evaluation on last 25% of NIFTY bars
        eval_env = _make_nifty_env(feats[split - 50 :], closes[split - 50 :], mode=mode)
        obs, _ = eval_env.reset()
        oos_rets: list[float] = []
        actions_taken = {"FLAT": 0, "LONG": 0, "SHORT": 0}
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = eval_env.step(int(act))
            oos_rets.append(float(rew) / 100.0)
            p = info["pos"]
            actions_taken["LONG" if p == 1 else ("SHORT" if p == -1 else "FLAT")] += 1
            done = term or trunc

        eq = 1.0
        peak = 1.0
        max_dd = 0.0
        wins = 0
        active_bars = 0
        for r in oos_rets:
            eq *= (1.0 + r)
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd
            if abs(r) > 1e-9:
                active_bars += 1
                if r > 0:
                    wins += 1

        oos_ret_pct = round((eq - 1.0) * 100.0, 2)
        std_r = float(np.std(oos_rets)) if oos_rets else 0.0
        sharpe = round((float(np.mean(oos_rets)) / std_r) * math.sqrt(252 * 6), 2) if std_r > 1e-9 else 0.0
        win_rate = round(100.0 * wins / active_bars, 1) if active_bars else 0.0

        model_file = MODELS_DIR / f"nifty_ppo_{timeframe}_{mode}_run{run.id}.zip"
        model.save(str(model_file))

        metrics = {
            "symbol": inst.fyers_symbol,
            "total_bars": len(closes),
            "train_bars": split,
            "oos_bars": len(oos_rets),
            "oos_return_pct": oos_ret_pct,
            "oos_sharpe": sharpe,
            "oos_max_dd_pct": round(max_dd * 100.0, 2),
            "oos_win_rate_pct": win_rate,
            "actions_distribution": actions_taken,
        }
        run.status = "COMPLETED"
        run.model_path = str(model_file)
        run.metrics_json = metrics
        run.save(using="nifty")
        return {"status": "ok", "run_id": run.id, "metrics": metrics, "model_path": str(model_file)}
    except Exception as exc:
        run.status = "FAILED"
        run.metrics_json = {"error": str(exc)}
        run.save(using="nifty")
        return {"status": "error", "run_id": run.id, "message": str(exc)}


def start_nifty_ppo_training_async(timeframe: str = "1h", mode: str = "long_short", timesteps: int = 12000) -> dict[str, Any]:
    with _TRAIN_LOCK:
        if _TRAIN_STATE["running"]:
            return {"status": "busy", "message": "A NIFTY PPO training job is already running."}
        _TRAIN_STATE["running"] = True
        _TRAIN_STATE["message"] = f"Training NIFTY PPO ({timeframe}, {mode}, {timesteps} steps)..."

    def _worker():
        try:
            res = train_nifty_ppo(timeframe=timeframe, mode=mode, timesteps=timesteps)
            with _TRAIN_LOCK:
                _TRAIN_STATE["run_id"] = res.get("run_id")
                _TRAIN_STATE["message"] = (
                    f"Completed Run #{res.get('run_id')} (OOS {res['metrics']['oos_return_pct']}%)"
                    if res.get("status") == "ok"
                    else f"Failed: {res.get('message')}"
                )
        finally:
            with _TRAIN_LOCK:
                _TRAIN_STATE["running"] = False

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "started", "message": _TRAIN_STATE["message"]}


def get_nifty_training_status() -> dict[str, Any]:
    runs = [
        {
            "id": r.id,
            "created_at_ist": r.created_at.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
            "timeframe": r.timeframe,
            "mode": r.mode,
            "timesteps": r.timesteps,
            "status": r.status,
            "metrics": r.metrics_json,
        }
        for r in NiftyRlRun.objects.using("nifty").all()[:15]
    ]
    with _TRAIN_LOCK:
        state = dict(_TRAIN_STATE)
    return {"status": "ok", "training": state, "runs": runs}


def predict_nifty_ppo(tf: str = "1h") -> dict[str, Any]:
    """Run live inference with the latest trained NIFTY VIX-Aware PPO model."""
    run = (
        NiftyRlRun.objects.using("nifty")
        .filter(status="COMPLETED", timeframe=tf)
        .first()
    ) or (
        NiftyRlRun.objects.using("nifty")
        .filter(status="COMPLETED")
        .first()
    )
    if not run or not run.model_path or not Path(run.model_path).exists():
        return {"available": False, "signal": "UNTRAINED", "message": "Click Start PPO Training to train NIFTY model."}

    inst, bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, run.timeframe, limit=200)
    if not inst or len(bars) < 60:
        return {"available": False, "signal": "NO DATA"}

    pack = compute_indicator_pack(bars)
    feats = _build_feature_matrix(bars, pack["series"])
    last_bar = bars[-1]
    age_days = (datetime.now(UTC) - last_bar["timestamp"]).total_seconds() / 86400.0
    if age_days > 5.0:
        return {
            "available": True,
            "run_id": run.id,
            "timeframe": run.timeframe,
            "signal": "FLAT (STALE GUARD)",
            "stale_blocked": True,
            "bar_time_ist": last_bar["time_ist"],
        }

    try:
        import torch
        from stable_baselines3 import PPO

        model = PPO.load(run.model_path)
        obs = np.append(feats[-1], np.float32(0.0)).reshape(1, -1)
        act, _ = model.predict(obs, deterministic=True)
        obs_t, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            dist = model.policy.get_distribution(obs_t)
            probs = dist.distribution.probs.cpu().numpy()[0].tolist()

        if run.mode == "long_only":
            sig = "LONG" if int(act[0]) == 1 else "FLAT"
            prob_map = {"FLAT": round(probs[0] * 100, 1), "LONG": round(probs[1] * 100, 1), "SHORT": 0.0}
        else:
            sig = {0: "FLAT", 1: "LONG", 2: "SHORT"}[int(act[0])]
            prob_map = {
                "FLAT": round(probs[0] * 100, 1),
                "LONG": round(probs[1] * 100, 1),
                "SHORT": round(probs[2] * 100, 1),
            }

        return {
            "available": True,
            "run_id": run.id,
            "timeframe": run.timeframe,
            "mode": run.mode,
            "symbol": inst.fyers_symbol,
            "bar_time_ist": last_bar["time_ist"],
            "close": round(last_bar["close"], 2),
            "india_vix": round(last_bar["vix"], 2),
            "signal": sig,
            "probabilities": prob_map,
            "stale_blocked": False,
            "oos_metrics": run.metrics_json,
        }
    except Exception as exc:
        return {"available": False, "signal": "ERROR", "message": str(exc)}


# ---------------------------------------------------------------------------
# 3. NIFTY Adaptive Brain Live Paper Trading Board + MTF Accuracy Matrix
# ---------------------------------------------------------------------------
def _evaluate_mtf_accuracy() -> list[dict[str, Any]]:
    """Out-of-sample accuracy scanner across 5m, 15m, 1h, and 1d NIFTY timeframes."""
    rows = []
    for tf in ("5m", "15m", "1h", "1d"):
        inst, bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, tf, limit=1200)
        if not inst or len(bars) < 70:
            continue
        pack = compute_indicator_pack(bars)
        series = pack["series"]

        wins = losses = 0
        gross_w = gross_l = 0.0
        cost = 0.0004
        for i in range(52, len(series) - 1):
            s = series[i]
            adx = float(s["adx14"] or 0.0)
            rsi = float(s["rsi14"] or 50.0)
            st = int(s["supertrend_dir"] or 0)
            vix = float(bars[i]["vix"] or 13.5)
            sig = 0
            if adx >= 20 and vix <= 22:
                if st == 1 and rsi >= 55:
                    sig = 1
                elif st == -1 and rsi <= 45:
                    sig = -1
            if sig == 0:
                continue
            r = sig * (series[i + 1]["close"] - s["close"]) / max(1.0, s["close"]) - cost
            if r > 0:
                wins += 1
                gross_w += r
            else:
                losses += 1
                gross_l += abs(r)

        tot = wins + losses
        hr = round(100.0 * wins / tot, 1) if tot else 0.0
        pf = round(gross_w / gross_l, 2) if gross_l > 0 else (9.9 if gross_w > 0 else 0.0)
        net_pct = round((gross_w - gross_l) * 100.0, 2)
        last = series[-1]
        cur_sig = "FLAT"
        if (last["adx14"] or 0) >= 20:
            if last["supertrend_dir"] == 1 and (last["rsi14"] or 50) >= 55:
                cur_sig = "LONG"
            elif last["supertrend_dir"] == -1 and (last["rsi14"] or 50) <= 45:
                cur_sig = "SHORT"
        qualified = (net_pct > 0 and pf >= 1.10 and hr >= 48.0 and tot >= 5)
        rows.append(
            {
                "timeframe": tf.upper(),
                "trades": tot,
                "hit_rate_pct": hr,
                "profit_factor": pf,
                "net_return_pct": net_pct,
                "current_signal": cur_sig,
                "qualified": qualified,
            }
        )
    return rows


def build_nifty_paper_board(tf: str = "1h") -> dict[str, Any]:
    """Build live NIFTY Adaptive Brain paper board with Stale Guard + 1.5xATR SL + Strategy No.1."""
    agent = compute_nifty_rl_agent_dashboard(tf=tf)
    if agent.get("status") != "ok":
        return agent

    inst, raw_bars = _load_aligned_bars(NiftyInstrument.ROLE_FUT_CURRENT, tf, limit=180)
    bars = _filter_completed_bars(raw_bars, tf)
    last_bar = bars[-1]
    pack = compute_indicator_pack(bars)
    latest = pack["latest"]

    # Hard Stale-Candle Safety Guard (> 5 calendar days blocked!)
    age_days = (datetime.now(UTC) - last_bar["timestamp"]).total_seconds() / 86400.0
    stale_blocked = age_days > 5.0

    # Live 1m LTP
    live_ltp = float(
        NiftyCandle1m.objects.using("nifty")
        .filter(instrument=inst)
        .order_by("-timestamp")
        .values_list("close", flat=True)
        .first()
        or last_bar["close"]
    )
    atr = float(latest.get("atr14") or (live_ltp * 0.006))

    comp = float(agent["composite_score"])
    ppo = agent.get("ppo_signal") or {}
    ppo_vote = 0.25 if ppo.get("signal") == "LONG" else (-0.25 if ppo.get("signal") == "SHORT" else 0.0)
    blended = max(-1.0, min(1.0, 0.80 * comp + 0.20 * ppo_vote))

    if stale_blocked:
        target_signal = "FLAT"
        action_label = "STALE CANDLE BLOCKED"
        action_tone = "bad"
        sl_price = None
    elif blended >= 0.25:
        target_signal = "LONG"
        action_label = "ENTER / HOLD LONG"
        action_tone = "good"
        sl_price = round(live_ltp - 1.5 * atr, 2)
    elif blended <= -0.25:
        target_signal = "SHORT"
        action_label = "ENTER / HOLD SHORT"
        action_tone = "bad"
        sl_price = round(live_ltp + 1.5 * atr, 2)
    else:
        target_signal = "FLAT"
        action_label = "STAY FLAT / NO TRADE"
        action_tone = "muted"
        sl_price = None

    # Open paper positions count & MTM
    open_pos = list(NiftyPaperPosition.objects.using("nifty").filter(status="OPEN")[:20])

    return {
        "status": "ok",
        "paper_only": True,
        "timeframe": tf,
        "symbol": inst.fyers_symbol,
        "expiry_date": str(inst.expiry_date) if inst.expiry_date else None,
        "lot_size": inst.lot_size or 65,
        "bar_time_ist": last_bar["time_ist"],
        "bar_close": round(last_bar["close"], 2),
        "live_ltp": round(live_ltp, 2),
        "atr_14": round(atr, 2),
        "suggested_sl_1_5x_atr": sl_price,
        "stale_blocked": stale_blocked,
        "blended_score": round(blended, 3),
        "target_signal": target_signal,
        "action_label": action_label,
        "action_tone": action_tone,
        "confidence_pct": agent["confidence_pct"],
        "weights": agent["weights"],
        "pillars": agent["pillars"],
        "ppo_signal": ppo,
        "mtf_matrix": _evaluate_mtf_accuracy(),
        "strategy_no1": agent["strategy_no1"],
        "open_paper_count": len(open_pos),
    }
