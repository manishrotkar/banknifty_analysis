"""Autonomous Self-Learning Probabilistic Meta-Agent (`v2_adaptive_learner`).

Learns day-by-day and bar-by-bar from real evaluated outcomes (`RLPredictionOutcome`)
across ALL data sources (PPO specialists, Options PCR/OI, Futures buildup,
Technicals with learned sign/weight, Volatility/Hour, and NSE FII/Delivery)
without hardcoding lagging technical-indicator regimes.

Mathematical components:
  1. Timestamp-Level Batch Online Bayesian Logistic Regression (Laplace/Newton
     diagonal precision updates with per-bar forgetting factor lambda=0.985 and
     correlated-asset 1/sqrt(B) batch scaling so 12 correlated banking stocks
     never overfit a single market shock).
  2. MacKay Predictive Variance Shrinkage + Lower Confidence Bound (LCB) Entry Gate:
     High parameter uncertainty automatically shrinks probabilities toward 50% and
     penalizes noisy entries, staying FLAT unless conservative LCB Expected Value
     still beats NSE 0.14% round-trip costs + safety buffer.
  3. Bayesian Beta-Binomial Posteriors per (symbol, direction) and per
     (session hour, direction), automatically throttling losing symbols or noisy
     session hours until real edge recovers.
  4. Multi-Timeframe (`5m`, `15m`, `1h`, `1d`) Per-Scrip Causal Accuracy Matrix:
     Evaluates every BANKNIFTY + component scrip across all 4 refreshed timeframes
     (strictly causal walk-forward after 0.07%/side NSE costs) so the trader and
     agent know which timeframe is most accurate for each scrip.

State is persisted in an isolated SQLite database (`~/.local/share/isoquant/v2_adaptive_brain.sqlite3`)
so zero existing PostgreSQL schemas (`rl_prediction/models.py`) are modified.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
import json
import math
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import numpy as np

from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS
from rl_prediction.data.historical_dataset import iter_historical_datasets
from rl_prediction.data.options_aware_v2_dataset import (
    _build_next_contract_lookup,
    _compute_futures_positioning_matrix,
)
from rl_prediction.models import RLPrediction
from rl_prediction.options_aware.indicators import compute_technical_and_candle_features

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_BRAIN_DB = Path.home() / ".local/share/isoquant/v2_adaptive_brain.sqlite3"
MTF_TIMEFRAMES = ("5m", "15m", "1h", "1d")

# Multi-data feature schema (16 standardized features across all data families)
ADAPTIVE_FEATURES = (
    # Group 1: PPO Specialist Beliefs
    ("ppo_long_prob", "PPO Specialists", "PPO Long Probability"),
    ("ppo_short_prob", "PPO Specialists", "PPO Short Probability"),
    ("ppo_net_edge", "PPO Specialists", "PPO Long − Short Edge"),
    # Group 2: Options Chain Intelligence
    ("pcr_oi_pct", "Options Flow", "Options PCR OI Percentile"),
    ("opt_available", "Options Flow", "Live Options Data Present"),
    # Group 3: Futures Positioning & Buildup
    ("fut_long_buildup", "Futures Positioning", "Futures Long Buildup"),
    ("fut_short_buildup", "Futures Positioning", "Futures Short Buildup"),
    ("fut_long_unwinding", "Futures Positioning", "Futures Long Unwinding"),
    ("fut_short_covering", "Futures Positioning", "Futures Short Covering"),
    # Group 4: Technicals (LEARNED sign & weight — adapts between trend & mean-reversion!)
    ("rsi_centered", "Technicals (Learned)", "RSI(14) Centered"),
    ("supertrend_dir", "Technicals (Learned)", "Supertrend(10,3) Dir"),
    ("ema9_dist", "Technicals (Learned)", "Close vs EMA9 %"),
    ("ema_trend_dist", "Technicals (Learned)", "EMA9 vs EMA21 %"),
    ("ema_50_dist", "Technicals (Learned)", "Close vs EMA50 %"),
    # Group 5: Volatility & Macro Context
    ("atr_norm", "Volatility & Macro", "1h ATR %"),
    ("macro_fii_deliv", "Volatility & Macro", "NSE FII + Stock Delivery Bias"),
)
FEATURE_NAMES = tuple(f[0] for f in ADAPTIVE_FEATURES)
N_FEATURES = len(FEATURE_NAMES)

# Online Bayesian learning hyperparameters (timestamp-level forgetting!)
BAR_FORGET_LAMBDA = 0.985  # ~46 trading hours (~6.5 NSE sessions) half-life
WEIGHT_DECAY = 0.992       # Gentle L2 shrinkage per timestamp toward 0 prior
PRIOR_PRECISION = 8.0      # Strong Gaussian prior prevents overfitting correlated bars
LEARNING_RATE = 0.25       # Online Newton-damped step size
SYM_BETA_DECAY = 0.97      # Gentle forgetting on Beta(alpha, beta) symbol posteriors
HR_BETA_DECAY = 0.96       # Gentle forgetting on Beta(alpha, beta) session-hour posteriors
PRIOR_ALPHA = 4.0          # Uninformative Beta(4, 4) prior -> 50% baseline before data
PRIOR_BETA = 4.0

# Cost-aware EV, LCB uncertainty penalty, & hysteresis thresholds (NSE 0.07%/side = 0.14% RT)
COST_PER_SIDE_PCT = 0.07
ROUND_TRIP_COST_PCT = 0.14
LCB_UNCERTAINTY_K = 0.20   # Conservative uncertainty penalty on new entries
ENTRY_MIN_EV_PCT = 0.025   # Require >= +0.025% conservative net EV AFTER 0.14% RT cost
EXIT_NEG_EV_PCT = -0.02    # Hysteresis: hold open trade until expected bar EV < -0.02%
MIN_PROB_FOR_ENTRY = 0.525 # Minimum calibrated posterior probability (52.5%+)
MIN_SYMBOL_POSTERIOR = 0.36  # Throttle symbol/direction if decayed Bayesian win rate < 36%


def _sigmoid(z: float) -> float:
    zc = max(-20.0, min(20.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


def _clip(v: float, lo: float = -3.0, hi: float = 3.0) -> float:
    return max(lo, min(hi, float(v)))


def extract_adaptive_feature_vector(
    *,
    indicators: dict,
    specialists: dict,
    macro_bias: float = 0.0,
) -> np.ndarray:
    """Convert live or logged indicators + specialists + NSE macro into standardized 16-d vector."""
    ind = indicators or {}
    sp = specialists or {}

    lp = float(sp.get("long_prob") or 0.0) / 100.0
    sp_p = float(sp.get("short_prob") or 0.0) / 100.0
    pcr_raw = ind.get("pcr_oi_percentile")
    pcr = ((float(pcr_raw) if pcr_raw is not None else 50.0) - 50.0) / 50.0
    opt_av = 1.0 if ind.get("option_data_available") else 0.0

    bu = str(ind.get("fut_buildup") or "Neutral")
    bu_lb = 1.0 if bu == "Long Buildup" else 0.0
    bu_sb = 1.0 if bu == "Short Buildup" else 0.0
    bu_lu = 1.0 if bu == "Long Unwinding" else 0.0
    bu_sc = 1.0 if bu == "Short Covering" else 0.0

    rsi_raw = ind.get("rsi_14")
    rsi_c = _clip(((float(rsi_raw) if rsi_raw is not None else 50.0) - 50.0) / 25.0, -2.0, 2.0)
    st_val = float(ind.get("supertrend_dir") or 0.0)
    st_d = 1.0 if st_val > 0 else (-1.0 if st_val < 0 else 0.0)
    ema9 = _clip(float(ind.get("ema9_dist_pct") or 0.0) / 0.8, -2.5, 2.5)
    ema_t = _clip(float(ind.get("ema_trend_dist_pct") or 0.0) / 0.8, -2.5, 2.5)
    ema50 = _clip(float(ind.get("ema_50_dist_pct") or 0.0) / 1.5, -2.5, 2.5)
    atr_n = _clip((float(ind.get("atr_pct") or 0.5) - 0.5) / 0.4, -2.0, 2.5)
    macro = _clip(float(macro_bias or 0.0), -1.5, 1.5)

    return np.asarray(
        [
            (lp - 0.5) * 2.0,
            (sp_p - 0.5) * 2.0,
            lp - sp_p,
            _clip(pcr, -1.5, 1.5),
            opt_av,
            bu_lb,
            bu_sb,
            bu_lu,
            bu_sc,
            rsi_c,
            st_d,
            ema9,
            ema_t,
            ema50,
            atr_n,
            macro,
        ],
        dtype=np.float64,
    )


class OnlineBayesianBrain:
    """Self-learning probabilistic model combining Batch-Bayesian Logistic + Beta-Binomial Posteriors."""

    def __init__(self):
        self.weights = np.zeros(N_FEATURES, dtype=np.float64)
        self.bias = 0.0
        self.precision = np.full(N_FEATURES, PRIOR_PRECISION, dtype=np.float64)
        self.bias_precision = PRIOR_PRECISION
        self.samples_seen = 0
        self.batches_seen = 0

        # Rolling exponentially-weighted return magnitudes (for EV & Kelly sizing)
        self.ewma_up_ret = 0.42
        self.ewma_dn_ret = 0.42

        # Rolling exponentially-weighted correlation trackers (for live IC transparency)
        self.ewma_x = np.zeros(N_FEATURES, dtype=np.float64)
        self.ewma_x2 = np.full(N_FEATURES, 0.25, dtype=np.float64)
        self.ewma_y = 0.0
        self.ewma_y2 = 0.25
        self.ewma_xy = np.zeros(N_FEATURES, dtype=np.float64)

        # Beta(alpha, beta) posteriors per (symbol:side) & per (hour_ist:side)
        self.sym_dir_beta: dict[str, list[float]] = {}
        self.hour_beta: dict[str, list[float]] = {}
        self.last_trained_at: str | None = None
        self.last_observed_at: str | None = None

    def _get_beta(self, table: dict[str, list[float]], key: str) -> tuple[float, float]:
        pair = table.get(key)
        if not pair:
            return PRIOR_ALPHA, PRIOR_BETA
        return float(pair[0]), float(pair[1])

    def _update_beta(
        self,
        table: dict[str, list[float]],
        key: str,
        win_weight: float,
        loss_weight: float,
        decay: float,
    ) -> None:
        a, b = self._get_beta(table, key)
        a = PRIOR_ALPHA + (a - PRIOR_ALPHA) * decay + float(win_weight)
        b = PRIOR_BETA + (b - PRIOR_BETA) * decay + float(loss_weight)
        table[key] = [round(a, 4), round(b, 4)]

    def predict_proba(self, x: np.ndarray, symbol: str = "", hour_ist: str = "") -> dict:
        """Return calibrated P(long), P(short), LCB EV, symbol/hour posteriors, and Kelly edge."""
        x_vec = np.asarray(x, dtype=np.float64)
        mu = float(np.dot(self.weights, x_vec) + self.bias)

        # Bayesian predictive variance shrinkage (MacKay probit-logistic approximation)
        pred_var = float(np.sum((x_vec * x_vec) / np.maximum(0.5, self.precision))) + 1.0 / max(
            0.5, self.bias_precision
        )
        sd = math.sqrt(pred_var)
        kappa = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * pred_var)
        p_up_model = _sigmoid(mu * kappa)

        # Symbol-specific directional Beta posteriors
        a_l, b_l = self._get_beta(self.sym_dir_beta, f"{symbol}:LONG")
        a_s, b_s = self._get_beta(self.sym_dir_beta, f"{symbol}:SHORT")
        sym_long_post = a_l / (a_l + b_l)
        sym_short_post = a_s / (a_s + b_s)

        # Session-hour directional Beta posteriors (learns e.g. 11:15 strength vs 15:15 overnight risk)
        hl_a, hl_b = self._get_beta(self.hour_beta, f"{hour_ist}:LONG")
        hs_a, hs_b = self._get_beta(self.hour_beta, f"{hour_ist}:SHORT")
        hr_long_post = hl_a / (hl_a + hl_b)
        hr_short_post = hs_a / (hs_a + hs_b)

        def _log_odds(p_val: float) -> float:
            pc = max(0.15, min(0.85, float(p_val)))
            return math.log(pc / (1.0 - pc))

        z_long = mu * kappa + 0.30 * _log_odds(sym_long_post) + 0.35 * _log_odds(hr_long_post)
        z_short = (-mu) * kappa + 0.30 * _log_odds(sym_short_post) + 0.35 * _log_odds(hr_short_post)

        p_long = _sigmoid(z_long)
        p_short = _sigmoid(z_short)

        # Conservative Lower Confidence Bound (LCB) probabilities for new entries
        p_long_lcb = _sigmoid(z_long - LCB_UNCERTAINTY_K * sd)
        p_short_lcb = _sigmoid(z_short - LCB_UNCERTAINTY_K * sd)

        avg_up = max(0.18, self.ewma_up_ret)
        avg_dn = max(0.18, self.ewma_dn_ret)

        ev_long_hold = p_long * avg_up - (1.0 - p_long) * avg_dn
        ev_short_hold = p_short * avg_dn - (1.0 - p_short) * avg_up
        ev_long_net_entry = p_long_lcb * avg_up - (1.0 - p_long_lcb) * avg_dn - ROUND_TRIP_COST_PCT
        ev_short_net_entry = p_short_lcb * avg_dn - (1.0 - p_short_lcb) * avg_up - ROUND_TRIP_COST_PCT

        # Quarter-Kelly sizing guide
        b_long = avg_up / max(0.05, avg_dn)
        b_short = avg_dn / max(0.05, avg_up)
        kelly_long = max(0.0, (p_long_lcb * b_long - (1.0 - p_long_lcb)) / b_long) * 0.25
        kelly_short = max(0.0, (p_short_lcb * b_short - (1.0 - p_short_lcb)) / b_short) * 0.25

        # Feature contributions for live explainability
        contribs = self.weights * x_vec
        top_idx = np.argsort(np.abs(contribs))[::-1][:3]
        top_drivers = [
            f"{ADAPTIVE_FEATURES[i][2]} ({contribs[i]:+.2f})"
            for i in top_idx
            if abs(contribs[i]) >= 0.02
        ]

        return {
            "p_up_raw": round(p_up_model * 100.0, 2),
            "p_long": round(p_long * 100.0, 2),
            "p_short": round(p_short * 100.0, 2),
            "p_long_lcb": round(p_long_lcb * 100.0, 2),
            "p_short_lcb": round(p_short_lcb * 100.0, 2),
            "sym_long_post_pct": round(sym_long_post * 100.0, 1),
            "sym_short_post_pct": round(sym_short_post * 100.0, 1),
            "hour_long_post_pct": round(hr_long_post * 100.0, 1),
            "hour_short_post_pct": round(hr_short_post * 100.0, 1),
            "ev_long_gross_pct": round(ev_long_hold, 4),
            "ev_short_gross_pct": round(ev_short_hold, 4),
            "ev_long_net_entry_pct": round(ev_long_net_entry, 4),
            "ev_short_net_entry_pct": round(ev_short_net_entry, 4),
            "kelly_long": round(kelly_long, 3),
            "kelly_short": round(kelly_short, 3),
            "uncertainty_sd": round(sd, 3),
            "top_drivers": top_drivers,
        }

    def update_batch(
        self,
        items: list[dict],
        *,
        hour_ist: str = "",
        observed_at_iso: str | None = None,
    ) -> None:
        """Timestamp-level batch Bayesian update across correlated BANKNIFTY stocks.

        Each item dict has keys: `x`, `actual_return_pct`, `symbol`, `taken_direction`.
        Forgetting decay is applied ONCE per timestamp and gradients are scaled by
        `1 / sqrt(B)` so 12 correlated banking stocks never overfit a single shock.
        """
        valid = [it for it in items if abs(float(it.get("actual_return_pct") or 0.0)) >= 1e-6]
        B = len(valid)
        if B == 0:
            return

        # 1. Timestamp-level precision forgetting toward Bayesian prior
        self.precision = PRIOR_PRECISION + (self.precision - PRIOR_PRECISION) * BAR_FORGET_LAMBDA
        self.bias_precision = PRIOR_PRECISION + (self.bias_precision - PRIOR_PRECISION) * BAR_FORGET_LAMBDA
        self.weights *= WEIGHT_DECAY

        scale = 1.0 / math.sqrt(B)
        grad_w = np.zeros(N_FEATURES, dtype=np.float64)
        grad_b = 0.0
        hess_w = np.zeros(N_FEATURES, dtype=np.float64)
        hess_b = 0.0

        up_count = 0
        for it in valid:
            x_vec = np.asarray(it["x"], dtype=np.float64)
            ret = float(it["actual_return_pct"])
            sym = str(it.get("symbol") or "")
            taken = str(it.get("taken_direction") or "FLAT").upper()

            y = 1.0 if ret > 0.0 else 0.0
            if ret > 0.0:
                up_count += 1
            mag_w = max(0.5, min(2.0, abs(ret) / 0.35))
            prob = _sigmoid(float(np.dot(self.weights, x_vec) + self.bias))
            err = (y - prob) * mag_w * scale
            hess = max(0.05, prob * (1.0 - prob)) * mag_w * scale

            grad_w += err * x_vec
            grad_b += err
            hess_w += hess * (x_vec * x_vec)
            hess_b += hess

            # Update EWMA win/loss return magnitudes
            alpha_r = 0.03
            if ret > 0.0:
                self.ewma_up_ret = (1.0 - alpha_r) * self.ewma_up_ret + alpha_r * min(2.0, abs(ret))
            else:
                self.ewma_dn_ret = (1.0 - alpha_r) * self.ewma_dn_ret + alpha_r * min(2.0, abs(ret))

            # Rolling feature IC trackers (slow decay 0.015 -> captures multi-day correlation!)
            a_ic = 0.015
            self.ewma_x = (1.0 - a_ic) * self.ewma_x + a_ic * x_vec
            self.ewma_x2 = (1.0 - a_ic) * self.ewma_x2 + a_ic * (x_vec * x_vec)
            self.ewma_y = (1.0 - a_ic) * self.ewma_y + a_ic * ret
            self.ewma_y2 = (1.0 - a_ic) * self.ewma_y2 + a_ic * (ret * ret)
            self.ewma_xy = (1.0 - a_ic) * self.ewma_xy + a_ic * (x_vec * ret)

            # Update symbol directional Bayesian Beta posteriors
            if sym:
                for side, is_win in (("LONG", ret > 0.0), ("SHORT", ret < 0.0)):
                    wt = 0.65 if taken == side else 0.25
                    self._update_beta(
                        self.sym_dir_beta,
                        f"{sym}:{side}",
                        win_weight=wt if is_win else 0.0,
                        loss_weight=0.0 if is_win else wt,
                        decay=SYM_BETA_DECAY,
                    )

            self.samples_seen += 1

        # 2. Apply single Newton/Laplace step for this timestamp
        self.precision += hess_w
        self.bias_precision += hess_b
        self.weights += LEARNING_RATE * (grad_w - 0.10 * self.weights) / np.sqrt(self.precision)
        self.bias += LEARNING_RATE * (grad_b - 0.10 * self.bias) / math.sqrt(self.bias_precision)
        self.weights = np.clip(self.weights, -2.0, 2.0)
        self.bias = float(max(-1.2, min(1.2, self.bias)))

        # 3. Update hour directional Bayesian Beta posteriors ONCE per timestamp by market breadth
        if hour_ist:
            up_frac = up_count / B
            self._update_beta(
                self.hour_beta,
                f"{hour_ist}:LONG",
                win_weight=up_frac,
                loss_weight=1.0 - up_frac,
                decay=HR_BETA_DECAY,
            )
            self._update_beta(
                self.hour_beta,
                f"{hour_ist}:SHORT",
                win_weight=1.0 - up_frac,
                loss_weight=up_frac,
                decay=HR_BETA_DECAY,
            )

        self.batches_seen += 1
        if observed_at_iso:
            self.last_observed_at = observed_at_iso

    def update(
        self,
        *,
        x: np.ndarray,
        actual_return_pct: float,
        symbol: str = "",
        hour_ist: str = "",
        taken_direction: str = "FLAT",
        observed_at_iso: str | None = None,
    ) -> None:
        """Convenience single-sample update delegating to `update_batch`."""
        self.update_batch(
            [
                {
                    "x": x,
                    "actual_return_pct": actual_return_pct,
                    "symbol": symbol,
                    "taken_direction": taken_direction,
                }
            ],
            hour_ist=hour_ist,
            observed_at_iso=observed_at_iso,
        )

    def decide_direction(
        self,
        *,
        prob_info: dict,
        prev_position: str,
        atr_pct: float,
    ) -> dict:
        """Choose FLAT / LONG / SHORT using LCB Cost-Aware EV + Minimum-Hold Hysteresis."""
        prev = str(prev_position or "FLAT").upper()
        p_l = prob_info["p_long"] / 100.0
        p_s = prob_info["p_short"] / 100.0
        ev_l_hold = prob_info["ev_long_gross_pct"]
        ev_s_hold = prob_info["ev_short_gross_pct"]
        ev_l_entry = prob_info["ev_long_net_entry_pct"]
        ev_s_entry = prob_info["ev_short_net_entry_pct"]
        sym_l_ok = (prob_info["sym_long_post_pct"] / 100.0) >= MIN_SYMBOL_POSTERIOR
        sym_s_ok = (prob_info["sym_short_post_pct"] / 100.0) >= MIN_SYMBOL_POSTERIOR

        drivers = ", ".join(prob_info.get("top_drivers") or []) or "balanced prior"

        # Case 1: Holding LONG -> hysteresis keeps trade open unless bar EV drops below -0.02%
        if prev == "LONG":
            if ev_l_hold >= EXIT_NEG_EV_PCT:
                return {
                    "direction": "LONG",
                    "confidence_pct": prob_info["p_long"],
                    "expected_ev_pct": round(ev_l_hold, 4),
                    "kelly_pct": round(prob_info["kelly_long"] * 100.0, 1),
                    "reason": f"Adaptive HOLD LONG (P={prob_info['p_long']:.1f}%, bar EV={ev_l_hold:+.3f}%; {drivers}).",
                }
            if sym_s_ok and p_s >= (MIN_PROB_FOR_ENTRY + 0.04) and ev_s_entry >= (ENTRY_MIN_EV_PCT + 0.05):
                return {
                    "direction": "SHORT",
                    "confidence_pct": prob_info["p_short"],
                    "expected_ev_pct": round(ev_s_entry, 4),
                    "kelly_pct": round(prob_info["kelly_short"] * 100.0, 1),
                    "reason": f"Adaptive REVERSE LONG→SHORT (P={prob_info['p_short']:.1f}%, LCB EV={ev_s_entry:+.3f}%; {drivers}).",
                }
            return {
                "direction": "FLAT",
                "confidence_pct": round(100.0 - prob_info["p_long"], 1),
                "expected_ev_pct": round(ev_l_hold, 4),
                "kelly_pct": 0.0,
                "reason": f"Adaptive EXIT LONG (bar EV turned {ev_l_hold:+.3f}% < {EXIT_NEG_EV_PCT:+.2f}%; {drivers}).",
            }

        # Case 2: Holding SHORT -> hysteresis keeps trade open unless bar EV drops below -0.02%
        if prev == "SHORT":
            if ev_s_hold >= EXIT_NEG_EV_PCT:
                return {
                    "direction": "SHORT",
                    "confidence_pct": prob_info["p_short"],
                    "expected_ev_pct": round(ev_s_hold, 4),
                    "kelly_pct": round(prob_info["kelly_short"] * 100.0, 1),
                    "reason": f"Adaptive HOLD SHORT (P={prob_info['p_short']:.1f}%, bar EV={ev_s_hold:+.3f}%; {drivers}).",
                }
            if sym_l_ok and p_l >= (MIN_PROB_FOR_ENTRY + 0.04) and ev_l_entry >= (ENTRY_MIN_EV_PCT + 0.05):
                return {
                    "direction": "LONG",
                    "confidence_pct": prob_info["p_long"],
                    "expected_ev_pct": round(ev_l_entry, 4),
                    "kelly_pct": round(prob_info["kelly_long"] * 100.0, 1),
                    "reason": f"Adaptive REVERSE SHORT→LONG (P={prob_info['p_long']:.1f}%, LCB EV={ev_l_entry:+.3f}%; {drivers}).",
                }
            return {
                "direction": "FLAT",
                "confidence_pct": round(100.0 - prob_info["p_short"], 1),
                "expected_ev_pct": round(ev_s_hold, 4),
                "kelly_pct": 0.0,
                "reason": f"Adaptive EXIT SHORT (bar EV turned {ev_s_hold:+.3f}% < {EXIT_NEG_EV_PCT:+.2f}%; {drivers}).",
            }

        # Case 3: Currently FLAT -> enter ONLY if conservative LCB EV beats NSE costs + buffer!
        if atr_pct < 0.22:
            return {
                "direction": "FLAT",
                "confidence_pct": round(max(prob_info["p_long"], prob_info["p_short"]), 1),
                "expected_ev_pct": round(max(ev_l_entry, ev_s_entry), 4),
                "kelly_pct": 0.0,
                "reason": f"Adaptive FLAT (ATR {atr_pct:.2f}% too tight to beat 0.14% NSE cost).",
            }

        best_side = "LONG" if ev_l_entry >= ev_s_entry else "SHORT"
        if best_side == "LONG" and sym_l_ok and p_l >= MIN_PROB_FOR_ENTRY and ev_l_entry >= ENTRY_MIN_EV_PCT:
            return {
                "direction": "LONG",
                "confidence_pct": prob_info["p_long"],
                "expected_ev_pct": round(ev_l_entry, 4),
                "kelly_pct": round(prob_info["kelly_long"] * 100.0, 1),
                "reason": f"Adaptive ENTER LONG (P={prob_info['p_long']:.1f}%, LCB EV={ev_l_entry:+.3f}%, Kelly={prob_info['kelly_long']*100:.1f}%; {drivers}).",
            }
        if best_side == "SHORT" and sym_s_ok and p_s >= MIN_PROB_FOR_ENTRY and ev_s_entry >= ENTRY_MIN_EV_PCT:
            return {
                "direction": "SHORT",
                "confidence_pct": prob_info["p_short"],
                "expected_ev_pct": round(ev_s_entry, 4),
                "kelly_pct": round(prob_info["kelly_short"] * 100.0, 1),
                "reason": f"Adaptive ENTER SHORT (P={prob_info['p_short']:.1f}%, LCB EV={ev_s_entry:+.3f}%, Kelly={prob_info['kelly_short']*100:.1f}%; {drivers}).",
            }

        best_ev = max(ev_l_entry, ev_s_entry)
        throttle_note = ""
        if best_side == "LONG" and not sym_l_ok:
            throttle_note = f" [LONG throttled: Bayesian win rate {prob_info['sym_long_post_pct']:.0f}%]"
        elif best_side == "SHORT" and not sym_s_ok:
            throttle_note = f" [SHORT throttled: Bayesian win rate {prob_info['sym_short_post_pct']:.0f}%]"
        return {
            "direction": "FLAT",
            "confidence_pct": round(100.0 - max(prob_info["p_long"], prob_info["p_short"]) + 50.0, 1),
            "expected_ev_pct": round(best_ev, 4),
            "kelly_pct": 0.0,
            "reason": f"Adaptive FLAT (best LCB EV {best_ev:+.3f}% < +{ENTRY_MIN_EV_PCT:.3f}% hurdle{throttle_note}; {drivers}).",
        }

    def get_feature_report(self) -> list[dict]:
        """Return learned weight, direction, and rolling IC for every feature."""
        var_y = max(1e-6, self.ewma_y2 - self.ewma_y * self.ewma_y)
        out = []
        abs_sum = float(np.sum(np.abs(self.weights))) or 1.0
        for i, (fname, group, label) in enumerate(ADAPTIVE_FEATURES):
            var_x = max(1e-6, self.ewma_x2[i] - self.ewma_x[i] * self.ewma_x[i])
            cov = self.ewma_xy[i] - self.ewma_x[i] * self.ewma_y
            ic = max(-1.0, min(1.0, cov / math.sqrt(var_x * var_y)))
            w = float(self.weights[i])
            out.append(
                {
                    "name": fname,
                    "group": group,
                    "label": label,
                    "weight": round(w, 4),
                    "importance_pct": round(abs(w) / abs_sum * 100.0, 1),
                    "rolling_ic": round(ic, 4),
                    "learned_role": "Bullish +" if w > 0.015 else ("Bearish / Mean-Rev −" if w < -0.015 else "Neutral"),
                }
            )
        out.sort(key=lambda r: -abs(r["weight"]))
        return out

    def get_group_weights(self) -> dict[str, float]:
        totals = defaultdict(float)
        abs_sum = float(np.sum(np.abs(self.weights))) or 1.0
        for i, (_, group, _) in enumerate(ADAPTIVE_FEATURES):
            totals[group] += abs(float(self.weights[i])) / abs_sum * 100.0
        return {k: round(v, 1) for k, v in sorted(totals.items(), key=lambda kv: -kv[1])}

    def to_dict(self) -> dict:
        return {
            "weights": [round(float(w), 6) for w in self.weights],
            "bias": round(float(self.bias), 6),
            "precision": [round(float(p), 6) for p in self.precision],
            "bias_precision": round(float(self.bias_precision), 6),
            "samples_seen": int(self.samples_seen),
            "batches_seen": int(self.batches_seen),
            "ewma_up_ret": round(float(self.ewma_up_ret), 6),
            "ewma_dn_ret": round(float(self.ewma_dn_ret), 6),
            "ewma_x": [round(float(v), 6) for v in self.ewma_x],
            "ewma_x2": [round(float(v), 6) for v in self.ewma_x2],
            "ewma_y": round(float(self.ewma_y), 6),
            "ewma_y2": round(float(self.ewma_y2), 6),
            "ewma_xy": [round(float(v), 6) for v in self.ewma_xy],
            "sym_dir_beta": self.sym_dir_beta,
            "hour_beta": self.hour_beta,
            "last_trained_at": self.last_trained_at,
            "last_observed_at": self.last_observed_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OnlineBayesianBrain":
        obj = cls()
        if not data:
            return obj
        if len(data.get("weights") or []) == N_FEATURES:
            obj.weights = np.asarray(data["weights"], dtype=np.float64)
            obj.precision = np.asarray(data.get("precision") or [PRIOR_PRECISION] * N_FEATURES, dtype=np.float64)
            obj.ewma_x = np.asarray(data.get("ewma_x") or [0.0] * N_FEATURES, dtype=np.float64)
            obj.ewma_x2 = np.asarray(data.get("ewma_x2") or [0.25] * N_FEATURES, dtype=np.float64)
            obj.ewma_xy = np.asarray(data.get("ewma_xy") or [0.0] * N_FEATURES, dtype=np.float64)
        obj.bias = float(data.get("bias", 0.0))
        obj.bias_precision = float(data.get("bias_precision", PRIOR_PRECISION))
        obj.samples_seen = int(data.get("samples_seen", 0))
        obj.batches_seen = int(data.get("batches_seen", 0))
        obj.ewma_up_ret = float(data.get("ewma_up_ret", 0.42))
        obj.ewma_dn_ret = float(data.get("ewma_dn_ret", 0.42))
        obj.ewma_y = float(data.get("ewma_y", 0.0))
        obj.ewma_y2 = float(data.get("ewma_y2", 0.25))
        obj.sym_dir_beta = dict(data.get("sym_dir_beta") or {})
        obj.hour_beta = dict(data.get("hour_beta") or {})
        obj.last_trained_at = data.get("last_trained_at")
        obj.last_observed_at = data.get("last_observed_at")
        return obj


# ---------------------------------------------------------------------------
# SQLite Persistence & Autonomous Learning Loop
# ---------------------------------------------------------------------------


def _connect_brain(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_BRAIN_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS adaptive_brain_state (
            timeframe TEXT PRIMARY KEY,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS adaptive_learning_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trained_at TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            samples_total INTEGER NOT NULL,
            walkforward_trades INTEGER NOT NULL,
            walkforward_hit_rate_pct REAL,
            walkforward_net_pct REAL NOT NULL,
            baseline_net_pct REAL NOT NULL,
            group_weights_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mtf_accuracy_cache (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def load_adaptive_brain(timeframe: str = "1h", db_path: Path | str | None = None) -> OnlineBayesianBrain:
    path = Path(db_path) if db_path is not None else DEFAULT_BRAIN_DB
    if not path.exists():
        return OnlineBayesianBrain()
    with _connect_brain(path) as conn:
        row = conn.execute(
            "SELECT state_json FROM adaptive_brain_state WHERE timeframe = ?", (timeframe,)
        ).fetchone()
        if row is None:
            return OnlineBayesianBrain()
        return OnlineBayesianBrain.from_dict(json.loads(row["state_json"]))


def save_adaptive_brain(
    brain: OnlineBayesianBrain,
    *,
    timeframe: str = "1h",
    wf_summary: dict | None = None,
    db_path: Path | str | None = None,
) -> None:
    now_iso = datetime.now(IST).isoformat()
    brain.last_trained_at = now_iso
    with _connect_brain(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO adaptive_brain_state (timeframe, state_json, updated_at)
            VALUES (?, ?, ?)
            """,
            (timeframe, json.dumps(brain.to_dict()), now_iso),
        )
        if wf_summary is not None:
            conn.execute(
                """
                INSERT INTO adaptive_learning_log (
                    trained_at, timeframe, samples_total, walkforward_trades,
                    walkforward_hit_rate_pct, walkforward_net_pct, baseline_net_pct, group_weights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    timeframe,
                    int(brain.samples_seen),
                    int(wf_summary.get("adaptive_active_bars", 0)),
                    wf_summary.get("adaptive_hit_rate_pct"),
                    float(wf_summary.get("adaptive_net_pct", 0.0)),
                    float(wf_summary.get("baseline_net_pct", 0.0)),
                    json.dumps(brain.get_group_weights()),
                ),
            )
        conn.commit()


def run_causal_walkforward_and_train(
    *,
    timeframe: str = "1h",
    save: bool = True,
    db_path: Path | str | None = None,
) -> dict:
    """Strictly causal (zero look-ahead!) walk-forward replay over all evaluated RLPredictionOutcome rows."""
    preds = list(
        RLPrediction.objects.using("rl")
        .filter(mode="paper_regime", timeframe=timeframe, outcome__isnull=False)
        .select_related("outcome")
        .order_by("observed_at", "instrument")
    )

    brain = OnlineBayesianBrain()
    by_ts: dict[datetime, list] = defaultdict(list)
    for p in preds:
        by_ts[p.observed_at].append(p)

    sim_prev_pos: dict[str, str] = defaultdict(lambda: "FLAT")
    adapt_gross = adapt_cost = adapt_net = 0.0
    adapt_active = adapt_hits = adapt_entries = 0

    base_gross = base_cost = base_net = 0.0
    base_active = base_hits = 0

    pos_map = {"LONG": 1, "SHORT": -1, "FLAT": 0}
    ts_list = sorted(by_ts.keys())
    warmup_batches = 10  # ~1.5 trading days warmup before risking capital

    for t_idx, ts in enumerate(ts_list):
        batch = by_ts[ts]
        hr_str = ts.astimezone(IST).strftime("%H:%M")

        # 1. Strictly causal prediction BEFORE seeing any outcome at timestamp ts
        batch_updates = []
        for p in batch:
            o = p.outcome
            fv = p.feature_values or {}
            ind = fv.get("indicators") or {}
            sp = fv.get("specialists") or {}
            x_vec = extract_adaptive_feature_vector(indicators=ind, specialists=sp)
            prev_p = sim_prev_pos[p.instrument]

            if t_idx < warmup_batches:
                dec_dir = "FLAT"
            else:
                prob_info = brain.predict_proba(x_vec, symbol=p.instrument, hour_ist=hr_str)
                dec = brain.decide_direction(
                    prob_info=prob_info,
                    prev_position=prev_p,
                    atr_pct=float(ind.get("atr_pct") or 0.5),
                )
                dec_dir = dec["direction"]
                if hr_str == "15:15" and p.instrument != "BANKNIFTY" and dec_dir == "SHORT":
                    dec_dir = "FLAT"

            ret = float(o.actual_return_pct)
            cur_i = pos_map[dec_dir]
            prev_i = pos_map[prev_p]
            turn = abs(cur_i - prev_i)
            g_ret = cur_i * ret
            c_pct = turn * COST_PER_SIDE_PCT
            n_ret = g_ret - c_pct

            adapt_gross += g_ret
            adapt_cost += c_pct
            adapt_net += n_ret
            if turn > 0 and cur_i != 0:
                adapt_entries += 1
            if cur_i != 0:
                adapt_active += 1
                if (cur_i == 1 and ret > 0) or (cur_i == -1 and ret < 0):
                    adapt_hits += 1

            sim_prev_pos[p.instrument] = dec_dir
            batch_updates.append(
                {
                    "x": x_vec,
                    "actual_return_pct": ret,
                    "symbol": p.instrument,
                    "taken_direction": dec_dir,
                }
            )

            # Baseline (old hardcoded technical router) exact numbers
            om = o.metadata or {}
            base_gross += float(om.get("gross_trade_return_pct", 0.0))
            base_cost += float(o.penalty or 0.0)
            base_net += float(o.reward or 0.0)
            if p.direction in ("LONG", "SHORT"):
                base_active += 1
                if om.get("hit"):
                    base_hits += 1

        # 2. Batch Bayesian update ONCE per timestamp using real outcomes from ts
        brain.update_batch(batch_updates, hour_ist=hr_str, observed_at_iso=ts.isoformat())

    summary = {
        "status": "ok",
        "timeframe": timeframe,
        "total_bars_replayed": len(preds),
        "timestamps_replayed": len(ts_list),
        "samples_learned": brain.samples_seen,
        "baseline_active_bars": base_active,
        "baseline_hit_rate_pct": round(base_hits / base_active * 100.0, 1) if base_active else None,
        "baseline_gross_pct": round(base_gross, 4),
        "baseline_cost_pct": round(base_cost, 4),
        "baseline_net_pct": round(base_net, 4),
        "adaptive_active_bars": adapt_active,
        "adaptive_entries": adapt_entries,
        "adaptive_hit_rate_pct": round(adapt_hits / adapt_active * 100.0, 1) if adapt_active else None,
        "adaptive_gross_pct": round(adapt_gross, 4),
        "adaptive_cost_pct": round(adapt_cost, 4),
        "adaptive_net_pct": round(adapt_net, 4),
        "improvement_net_pct": round(adapt_net - base_net, 4),
        "group_weights_pct": brain.get_group_weights(),
        "top_features": brain.get_feature_report()[:8],
    }

    if save:
        save_adaptive_brain(brain, timeframe=timeframe, wf_summary=summary, db_path=db_path)

    return summary


# ---------------------------------------------------------------------------
# Multi-Timeframe (5m / 15m / 1h / 1d) Per-Scrip Causal Accuracy Leaderboard
# ---------------------------------------------------------------------------


def _parse_expiry_date(val) -> date | None:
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


def _eval_single_symbol_timeframe_causal(symbol: str, timeframe: str, max_bars: int) -> dict | None:
    """Strictly causal online Bayesian walk-forward for ONE (symbol, timeframe) over real futures candles."""
    min_c = 25 if timeframe == "1d" else 60
    fut_datasets = list(iter_historical_datasets(symbols=[symbol], timeframes=[timeframe], min_candles=min_c))
    if not fut_datasets:
        return None
    # Use the active / nearest unexpired contract with sufficient history
    today = datetime.now(IST).date()
    unexpired = [d for d in fut_datasets if (_parse_expiry_date(d.expiry_date) or date.min) >= today]
    cur_ds = (
        min(unexpired, key=lambda d: _parse_expiry_date(d.expiry_date) or date.max)
        if unexpired
        else max(fut_datasets, key=lambda d: (d.timestamps[-1], str(d.expiry_date)))
    )

    candles = np.asarray(cur_ds.candles[-max_bars:], dtype=np.float64)
    timestamps = list(cur_ds.timestamps[-max_bars:])
    n = len(candles)
    if n < 22:
        return None

    next_map = _build_next_contract_lookup(fut_datasets, cur_ds)
    next_rows = [next_map.get(ts, (0.0, 0.0, 0.0)) for ts in timestamps]
    fut_pos = _compute_futures_positioning_matrix(candles, next_rows)
    tech_mat = compute_technical_and_candle_features(candles, fut_pos[:, 1])

    closes = candles[:, 3]
    highs = candles[:, 1]
    lows = candles[:, 2]
    # Fast EMA9 & ATR14
    alpha9 = 2.0 / 10.0
    ema9 = np.empty(n, dtype=np.float64)
    ema9[0] = closes[0]
    for i in range(1, n):
        ema9[i] = alpha9 * closes[i] + (1.0 - alpha9) * ema9[i - 1]
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(0.0, highs[0] - lows[0])
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))

    # Compact 10-feature causal online Bayesian logistic model (futures positioning + learned technicals + vol)
    # tech_mat columns: 0:rsi_14, 3:ema_trend_dist_pct, 4:ema_50_dist_pct, 5:supertrend_dir, ...
    # fut_pos columns: 7:long_buildup, 8:short_buildup, 9:short_covering, 10:long_unwinding
    nf = 10
    w = np.zeros(nf, dtype=np.float64)
    b = 0.0
    prec = np.full(nf, 6.0, dtype=np.float64)
    b_prec = 6.0

    up_r, dn_r = 0.35, 0.35
    warmup = max(14, min(35, n // 4))
    prev_pos = 0
    gross = cost = net = 0.0
    active = hits = entries = 0
    win_sum = loss_sum = 0.0
    bar_moves = []
    latest_prob_up = 0.5
    latest_dir = "FLAT"

    for i in range(n - 1):
        c_px = float(closes[i])
        nxt_px = float(closes[i + 1])
        if c_px <= 0:
            continue
        ret = (nxt_px - c_px) / c_px * 100.0
        bar_moves.append(abs(ret))

        atr_val = float(np.mean(tr[max(0, i - 13) : i + 1]))
        atr_pct = (atr_val / c_px * 100.0) if c_px > 0 else 0.0
        ema9_d = ((c_px - ema9[i]) / ema9[i] * 100.0) if ema9[i] > 0 else 0.0

        x = np.asarray(
            [
                float(fut_pos[i, 7]),
                float(fut_pos[i, 8]),
                float(fut_pos[i, 9]),
                float(fut_pos[i, 10]),
                _clip(float(tech_mat[i, 0]) * 2.0, -2.0, 2.0),  # rsi_14 scaled [-1,1]
                1.0 if float(tech_mat[i, 5]) > 0 else -1.0,     # supertrend_dir
                _clip(ema9_d / 0.8, -2.5, 2.5),
                _clip(float(tech_mat[i, 3]) / 0.8, -2.5, 2.5),  # ema_trend_dist_pct
                _clip(float(tech_mat[i, 4]) / 1.5, -2.5, 2.5),  # ema_50_dist_pct
                _clip((atr_pct - 0.4) / 0.4, -2.0, 2.5),
            ],
            dtype=np.float64,
        )

        # Predict strictly BEFORE seeing ret
        mu = float(np.dot(w, x) + b)
        var = float(np.sum((x * x) / np.maximum(0.5, prec))) + 1.0 / max(0.5, b_prec)
        sd = math.sqrt(var)
        kappa = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * var)
        p_up = _sigmoid(mu * kappa)
        p_dn = 1.0 - p_up
        p_up_lcb = _sigmoid(mu * kappa - 0.20 * sd)
        p_dn_lcb = _sigmoid((-mu) * kappa - 0.20 * sd)

        ev_l_hold = p_up * up_r - (1.0 - p_up) * dn_r
        ev_s_hold = p_dn * dn_r - (1.0 - p_dn) * up_r
        ev_l_ent = p_up_lcb * up_r - (1.0 - p_up_lcb) * dn_r - ROUND_TRIP_COST_PCT
        ev_s_ent = p_dn_lcb * dn_r - (1.0 - p_dn_lcb) * up_r - ROUND_TRIP_COST_PCT

        if i < warmup:
            cur_pos = 0
        elif prev_pos == 1:
            cur_pos = 1 if ev_l_hold >= -0.02 else (-1 if ev_s_ent >= 0.05 else 0)
        elif prev_pos == -1:
            cur_pos = -1 if ev_s_hold >= -0.02 else (1 if ev_l_ent >= 0.05 else 0)
        else:
            if ev_l_ent >= ev_s_ent and ev_l_ent >= 0.02:
                cur_pos = 1
            elif ev_s_ent > ev_l_ent and ev_s_ent >= 0.02:
                cur_pos = -1
            else:
                cur_pos = 0

        if i >= warmup:
            turn = abs(cur_pos - prev_pos)
            g = cur_pos * ret
            c = turn * COST_PER_SIDE_PCT
            n_r = g - c
            gross += g
            cost += c
            net += n_r
            if turn > 0 and cur_pos != 0:
                entries += 1
            if cur_pos != 0:
                active += 1
                if (cur_pos == 1 and ret > 0) or (cur_pos == -1 and ret < 0):
                    hits += 1
                if n_r > 0:
                    win_sum += n_r
                else:
                    loss_sum += abs(n_r)
        prev_pos = cur_pos

        if i == n - 2:
            latest_prob_up = p_up
            latest_dir = "LONG" if cur_pos == 1 else ("SHORT" if cur_pos == -1 else "FLAT")

        # Update online Bayesian weights with real next-bar return
        if abs(ret) >= 1e-6:
            y = 1.0 if ret > 0.0 else 0.0
            mag = max(0.5, min(2.0, abs(ret) / max(0.15, (up_r + dn_r) / 2.0)))
            prob = _sigmoid(mu)
            err = (y - prob) * mag
            hh = max(0.05, prob * (1.0 - prob)) * mag
            prec = 6.0 + (prec - 6.0) * 0.99 + hh * (x * x)
            b_prec = 6.0 + (b_prec - 6.0) * 0.99 + hh
            w = np.clip(w * 0.996 + 0.18 * (err * x - 0.08 * w) / np.sqrt(prec), -2.0, 2.0)
            b = float(max(-1.2, min(1.2, b + 0.18 * (err - 0.08 * b) / math.sqrt(b_prec))))
            if ret > 0:
                up_r = 0.96 * up_r + 0.04 * min(3.5, abs(ret))
            else:
                dn_r = 0.96 * dn_r + 0.04 * min(3.5, abs(ret))

    avg_abs_move = float(np.mean(bar_moves)) if bar_moves else 0.0
    signal_to_cost = avg_abs_move / ROUND_TRIP_COST_PCT
    hit_rate = round(hits / active * 100.0, 1) if active else None
    pf = round(win_sum / loss_sum, 2) if loss_sum > 1e-6 else (9.99 if win_sum > 0 else 0.0)
    # Composite score: favors positive net return after NSE costs + hit rate + tradable move-to-cost ratio
    m2c_bonus = min(2.0, signal_to_cost * 0.25) if signal_to_cost >= 1.0 else -3.0
    sample_penalty = -2.0 if entries < 5 else 0.0
    score = round(net + (0.08 * ((hit_rate or 50.0) - 50.0)) + m2c_bonus + sample_penalty, 3)

    return {
        "timeframe": timeframe,
        "contract_symbol": cur_ds.contract_symbol,
        "bars_evaluated": max(0, (n - 1) - warmup),
        "active_bars": active,
        "entries": entries,
        "hit_rate_pct": hit_rate,
        "gross_pct": round(gross, 3),
        "cost_pct": round(cost, 3),
        "net_pct": round(net, 3),
        "profit_factor": pf,
        "avg_bar_move_pct": round(avg_abs_move, 3),
        "move_to_cost_ratio": round(signal_to_cost, 2),
        "latest_prob_up_pct": round(latest_prob_up * 100.0, 1),
        "latest_dir": latest_dir,
        "score": score,
    }


def compute_multi_timeframe_accuracy_matrix(
    *,
    symbols: list[str] | None = None,
    save: bool = True,
    db_path: Path | str | None = None,
) -> dict:
    """Evaluate ALL 12 BANKNIFTY + component stocks across `5m`, `15m`, `1h`, `1d` causally."""
    target_symbols = list(symbols) if symbols else list(SUPPORTED_SYMBOLS)
    window_by_tf = {"5m": 320, "15m": 240, "1h": 180, "1d": 95}

    rows = []
    tf_agg = {
        tf: {"timeframe": tf, "symbols_evaluated": 0, "positive_symbols": 0, "avg_net_pct": 0.0, "avg_hit_rate_pct": 0.0, "avg_move_to_cost": 0.0, "_nets": [], "_hrs": [], "_m2c": []}
        for tf in MTF_TIMEFRAMES
    }

    for sym in target_symbols:
        per_tf = {}
        best_tf = None
        best_score = -1e9
        for tf in MTF_TIMEFRAMES:
            res = _eval_single_symbol_timeframe_causal(sym, tf, max_bars=window_by_tf[tf])
            if res is None:
                continue
            per_tf[tf] = res
            slot = tf_agg[tf]
            slot["symbols_evaluated"] += 1
            if res["net_pct"] > 0:
                slot["positive_symbols"] += 1
            slot["_nets"].append(res["net_pct"])
            if res["hit_rate_pct"] is not None:
                slot["_hrs"].append(res["hit_rate_pct"])
            slot["_m2c"].append(res["move_to_cost_ratio"])
            if res["score"] > best_score:
                best_score = res["score"]
                best_tf = tf

        rows.append(
            {
                "symbol": sym,
                "best_timeframe": best_tf or "1h",
                "best_net_pct": per_tf[best_tf]["net_pct"] if best_tf in per_tf else 0.0,
                "best_hit_rate_pct": per_tf[best_tf]["hit_rate_pct"] if best_tf in per_tf else None,
                "timeframes": per_tf,
            }
        )

    tf_summary = []
    for tf in MTF_TIMEFRAMES:
        s = tf_agg[tf]
        tf_summary.append(
            {
                "timeframe": tf,
                "symbols_evaluated": s["symbols_evaluated"],
                "positive_symbols": s["positive_symbols"],
                "avg_net_pct": round(float(np.mean(s["_nets"])), 3) if s["_nets"] else 0.0,
                "avg_hit_rate_pct": round(float(np.mean(s["_hrs"])), 1) if s["_hrs"] else None,
                "avg_move_to_cost": round(float(np.mean(s["_m2c"])), 2) if s["_m2c"] else 0.0,
                "best_for_count": sum(1 for r in rows if r["best_timeframe"] == tf),
            }
        )

    overall_winner = (
        max(
            tf_summary,
            key=lambda x: (
                x["best_for_count"],
                x["positive_symbols"],
                1 if x["avg_move_to_cost"] >= 1.0 else 0,
                x["avg_net_pct"],
            ),
        )["timeframe"]
        if tf_summary
        else "1h"
    )
    payload = {
        "status": "ok",
        "updated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "cost_assumption": "0.07%/side (0.14% round-trip NSE futures)",
        "overall_best_timeframe": overall_winner,
        "timeframe_summary": tf_summary,
        "rows": rows,
    }

    if save:
        with _connect_brain(db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO mtf_accuracy_cache (id, payload_json, updated_at) VALUES (1, ?, ?)",
                (json.dumps(payload), datetime.now(IST).isoformat()),
            )
            conn.commit()

    return payload


def load_cached_mtf_accuracy(db_path: Path | str | None = None) -> dict | None:
    path = Path(db_path) if db_path is not None else DEFAULT_BRAIN_DB
    if not path.exists():
        return None
    with _connect_brain(path) as conn:
        row = conn.execute("SELECT payload_json FROM mtf_accuracy_cache WHERE id = 1").fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])


def get_adaptive_brain_diagnostics(timeframe: str = "1h", db_path: Path | str | None = None) -> dict:
    """Return full transparency report of the adaptive brain + cached MTF leaderboard."""
    brain = load_adaptive_brain(timeframe=timeframe, db_path=db_path)
    latest_wf = None
    path = Path(db_path) if db_path is not None else DEFAULT_BRAIN_DB
    if path.exists():
        with _connect_brain(path) as conn:
            row = conn.execute(
                "SELECT * FROM adaptive_learning_log WHERE timeframe = ? ORDER BY id DESC LIMIT 1",
                (timeframe,),
            ).fetchone()
            if row:
                latest_wf = dict(row)

    sym_health = {}
    for k, pair in brain.sym_dir_beta.items():
        if ":" not in k:
            continue
        sym, side = k.split(":", 1)
        post = round(pair[0] / (pair[0] + pair[1]) * 100.0, 1)
        sym_health.setdefault(sym, {})[side.lower()] = post

    hour_health = {}
    for k, pair in brain.hour_beta.items():
        if ":" not in k:
            continue
        hr, side = k.rsplit(":", 1)
        post = round(pair[0] / (pair[0] + pair[1]) * 100.0, 1)
        hour_health.setdefault(hr, {})[side.lower()] = post

    return {
        "samples_seen": brain.samples_seen,
        "batches_seen": brain.batches_seen,
        "last_trained_at": brain.last_trained_at,
        "ewma_up_ret_pct": round(brain.ewma_up_ret, 3),
        "ewma_dn_ret_pct": round(brain.ewma_dn_ret, 3),
        "group_weights_pct": brain.get_group_weights(),
        "features": brain.get_feature_report(),
        "symbol_posteriors": sym_health,
        "hour_posteriors": dict(sorted(hour_health.items())),
        "latest_walkforward": latest_wf,
        "mtf_accuracy": load_cached_mtf_accuracy(db_path=db_path),
    }
