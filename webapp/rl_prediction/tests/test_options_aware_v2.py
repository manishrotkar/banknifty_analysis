import unittest
from datetime import date, datetime, timedelta, timezone as dt_timezone
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np

from rl_prediction.data.options_aware_dataset import OPTION_FEATURE_NAMES
from rl_prediction.data.options_aware_v2_dataset import (
    OptionsAwareV2Dataset,
    V2_FEATURE_NAMES,
    _compute_futures_positioning_matrix,
    _compute_pcr_reversal_features,
    _compute_sr_wall_features,
    build_options_aware_v2_datasets,
    option_bucket_timestamp,
)
from rl_prediction.options_aware.environment import OptionsAwareTradingEnv
from rl_prediction.options_aware.indicators import (
    compute_technical_and_candle_features,
)
import tempfile
from pathlib import Path

from rl_prediction.options_aware.v2_paper_trader import (
    apply_nse_math_and_session_guards,
    apply_session_carry_rule,
    build_portfolio_obs_vector,
    classify_market_regime,
    determine_next_action,
    is_overnight_allowed,
    route_regime_signal,
)
from rl_prediction.options_aware.v2_predictor import select_latest_v2_run
from rl_prediction.options_aware.v2_trainer import _apply_feature_set_mask, train_options_aware_v2_pooled
from rl_prediction.options_aware.v2_environment import (
    OptionsAwareV2TradingEnv,
    evaluate_v2_datasets,
)
from rl_prediction.options_aware.v2_feature_processor import (
    OptionsAwareV2FeatureProcessor,
)


IST = ZoneInfo("Asia/Kolkata")


class HigherTimeframeBucketTests(unittest.TestCase):

    def test_15m_1h_and_1d_left_labeled_ist_buckets(self):
        ts_0920 = datetime(2026, 10, 27, 9, 20, tzinfo=IST).astimezone(dt_timezone.utc)
        self.assertEqual(
            option_bucket_timestamp(ts_0920, "15m").astimezone(IST),
            datetime(2026, 10, 27, 9, 15, tzinfo=IST),
        )
        self.assertEqual(
            option_bucket_timestamp(ts_0920, "1h").astimezone(IST),
            datetime(2026, 10, 27, 9, 15, tzinfo=IST),
        )
        self.assertEqual(
            option_bucket_timestamp(ts_0920, "1d").astimezone(IST),
            datetime(2026, 10, 27, 9, 15, tzinfo=IST),
        )

        # 15:35 IST maps to final 15:30 15m bucket and 15:15 1h partial bucket
        ts_1535 = datetime(2026, 10, 27, 15, 35, tzinfo=IST).astimezone(dt_timezone.utc)
        self.assertEqual(
            option_bucket_timestamp(ts_1535, "15m").astimezone(IST),
            datetime(2026, 10, 27, 15, 30, tzinfo=IST),
        )
        self.assertEqual(
            option_bucket_timestamp(ts_1535, "1h").astimezone(IST),
            datetime(2026, 10, 27, 15, 15, tzinfo=IST),
        )
        self.assertEqual(
            option_bucket_timestamp(ts_1535, "1d").astimezone(IST),
            datetime(2026, 10, 27, 9, 15, tzinfo=IST),
        )


class IndicatorAndCandlePatternTests(unittest.TestCase):

    def test_rsi_80_20_and_supertrend_signals(self):
        closes = np.linspace(100.0, 140.0, 30)
        ohlc = np.column_stack([closes - 0.2, closes + 0.5, closes - 0.5, closes])
        vr = np.ones(30)

        feats = compute_technical_and_candle_features(ohlc, vr)
        self.assertEqual(feats.shape, (30, 12))
        self.assertEqual(feats[-1, 1], 1.0)  # rsi_overbought_80
        self.assertEqual(feats[-1, 2], 0.0)  # rsi_oversold_20
        self.assertEqual(feats[-1, 3], 1.0)  # supertrend UP

        closes_dn = np.linspace(140.0, 100.0, 30)
        ohlc_dn = np.column_stack([closes_dn + 0.2, closes_dn + 0.5, closes_dn - 0.5, closes_dn])
        feats_dn = compute_technical_and_candle_features(ohlc_dn, vr)
        self.assertEqual(feats_dn[-1, 1], 0.0)
        self.assertEqual(feats_dn[-1, 2], 1.0)   # rsi_oversold_20
        self.assertEqual(feats_dn[-1, 3], -1.0)  # supertrend DOWN

    def test_bullish_engulfing_requires_volume_confirmation(self):
        ohlc = np.array([
            [105.0, 106.0, 99.0, 100.0],
            [99.5, 107.0, 99.0, 106.0],
        ])
        low_vol = compute_technical_and_candle_features(ohlc, np.array([1.0, 0.8]))
        high_vol = compute_technical_and_candle_features(ohlc, np.array([1.0, 1.5]))
        self.assertEqual(low_vol[1, 10], 0.0)
        self.assertEqual(high_vol[1, 10], 1.0)


class SupportResistanceAndPositioningTests(unittest.TestCase):

    def test_sr_wall_distances_and_banknifty_500_level(self):
        rows = [
            {"strike": 54500.0, "type": "PE", "oi": 2000.0, "oi_change": 15.0},
            {"strike": 54000.0, "type": "PE", "oi": 500.0, "oi_change": 5.0},
            {"strike": 55500.0, "type": "CE", "oi": 3000.0, "oi_change": 20.0},
        ]
        sr = _compute_sr_wall_features("BANKNIFTY", 54800.0, rows, strike_step=100.0)
        self.assertGreater(sr[0], 0.0)
        self.assertEqual(sr[1], 15.0)
        self.assertGreater(sr[2], 0.0)
        self.assertEqual(sr[3], 20.0)
        self.assertEqual(sr[5], 0.0)
        self.assertEqual(sr[6], 0.0)
        self.assertLess(sr[7], 0.0)

    def test_pcr_reversal_features_are_causal(self):
        opt = np.zeros((3, len(OPTION_FEATURE_NAMES)), dtype=np.float64)
        pcr_idx = OPTION_FEATURE_NAMES.index("pcr_oi")
        rel_idx = OPTION_FEATURE_NAMES.index("pcr_oi_reliable")
        opt[:, pcr_idx] = [0.8, 1.4, 1.1]
        opt[:, rel_idx] = 1.0

        rev = _compute_pcr_reversal_features(opt)
        self.assertEqual(rev[0, 0], 0.0)  # 0.8 <= 1.0
        self.assertEqual(rev[1, 0], 1.0)  # 1.4 > 1.0
        self.assertAlmostEqual(rev[1, 1], 1.0)  # highest so far
        self.assertAlmostEqual(rev[2, 1], 2.0 / 3.0)

    def test_futures_positioning_percentages_are_causal(self):
        candles = np.array([
            [100.0, 102.0, 99.0, 101.0, 1000.0, 5000.0, 1.0],
            [101.0, 104.0, 100.0, 103.0, 1500.0, 5500.0, 1.0],
            [103.0, 104.0, 100.0, 101.0, 1200.0, 5800.0, 1.0],
        ])
        nxt = [(0.5, 1.0, 1.0), (0.8, 2.0, 1.0), (-0.4, 1.5, 1.0)]
        pos = _compute_futures_positioning_matrix(candles, nxt)
        self.assertEqual(pos[1, 2], 1.0)
        self.assertEqual(pos[1, 6], 100.0)
        self.assertEqual(pos[2, 3], 1.0)
        self.assertAlmostEqual(pos[2, 6], 50.0)
        self.assertAlmostEqual(pos[2, 7], 50.0)
        self.assertEqual(pos[2, 12], 1.0)


class V2ProcessorAndEnvTests(unittest.TestCase):

    def test_v2_processor_round_trip_and_env_execution(self):
        rng = np.random.default_rng(7)
        n = 40
        candles = np.zeros((n, 13), dtype=np.float64)
        prices = 100.0 + np.cumsum(rng.normal(0.1, 0.5, size=n))
        candles[:, 0] = prices - 0.2
        candles[:, 1] = prices + 0.5
        candles[:, 2] = prices - 0.5
        candles[:, 3] = prices
        candles[:, 4] = 1000.0
        candles[:, 5] = 5000.0
        candles[:, 6] = 1.0
        candles[:, 11:13] = 1.0

        matrix = np.zeros((n, len(V2_FEATURE_NAMES)), dtype=np.float64)
        matrix[:, :13] = candles
        matrix[:, 26] = 10000.0
        matrix[:, 27] = 12000.0
        matrix[:, 28] = 1.2
        matrix[:, 58] = 1.0

        proc = OptionsAwareV2FeatureProcessor()
        scaled = proc.fit_transform(matrix)
        self.assertEqual(scaled.shape, (n, len(V2_FEATURE_NAMES)))
        self.assertTrue(np.isfinite(scaled).all())

        restored = OptionsAwareV2FeatureProcessor.from_state(proc.get_state())
        np.testing.assert_allclose(restored.transform(matrix), scaled)

        env = OptionsAwareTradingEnv(candles, scaled)
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (len(V2_FEATURE_NAMES) + 5,))
        next_obs, reward, terminated, truncated, _ = env.step(1)
        self.assertEqual(next_obs.shape, (len(V2_FEATURE_NAMES) + 5,))
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_strict_expiry_matching_excludes_mismatched_contracts(self):
        t0 = datetime(2026, 10, 27, 9, 15, tzinfo=IST).astimezone(dt_timezone.utc)
        ts_list = [t0 + timedelta(minutes=15 * i) for i in range(32)]
        candles = np.zeros((32, 13), dtype=np.float64)
        candles[:, 0:4] = 55000.0
        candles[:, 4] = 1000.0
        candles[:, 5] = 5000.0
        candles[:, 6] = 1.0

        ds_oct = SimpleNamespace(
            symbol="BANKNIFTY", contract_id=2, contract_symbol="BANKNIFTY26OCTFUT",
            provider_symbol="NSE:BANKNIFTY26OCTFUT", expiry_date="2026-10-27",
            timeframe="15m", timestamps=ts_list, candles=candles.copy(),
        )
        ds_dec = SimpleNamespace(
            symbol="BANKNIFTY", contract_id=4, contract_symbol="BANKNIFTY26DECFUT",
            provider_symbol="NSE:BANKNIFTY26DECFUT", expiry_date="2026-12-29",
            timeframe="15m", timestamps=ts_list, candles=candles.copy(),
        )

        mock_opt_rows = {
            ts: [{"contract_id": 1, "strike": 55000.0, "type": "CE", "close": 100.0,
                  "volume": 500.0, "oi": 1000.0, "premium_change": 1.0, "oi_change": 2.0,
                  "iv": 15.0, "delta": 0.5, "gamma": 0.01, "theta": -5.0, "vega": 10.0,
                  "buildup": (1.0, 0.0, 0.0, 0.0)}]
            for ts in ts_list
        }

        with patch("rl_prediction.data.options_aware_v2_dataset.HistoricalOptionContract") as mock_hoc, \
             patch("rl_prediction.data.options_aware_v2_dataset.iter_historical_datasets", return_value=[ds_oct, ds_dec]), \
             patch("rl_prediction.data.options_aware_v2_dataset._load_bucketed_option_rows", return_value=(mock_opt_rows, [{"strike": 55000.0, "type": "CE"}])):
            chain = mock_hoc.objects.using.return_value.filter.return_value.annotate.return_value.filter.return_value.values_list.return_value
            chain.distinct.return_value = [date(2026, 10, 27)]

            results = build_options_aware_v2_datasets("BANKNIFTY", timeframe="15m")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].contract_symbol, "BANKNIFTY26OCTFUT")
        self.assertEqual(results[0].features.shape, (32, len(V2_FEATURE_NAMES)))


class V2TradingModeTests(unittest.TestCase):

    def _sample(self):
        candles = np.tile([100.0, 102.0, 99.0, 101.0, 1000.0, 5000.0, 1.0], (8, 1))
        feats = np.zeros((8, len(V2_FEATURE_NAMES)), dtype=np.float32)
        return candles, feats

    def test_both_flat_long_only_short_only_and_legacy_modes(self):
        c, f = self._sample()
        env_bf = OptionsAwareV2TradingEnv(c, f, mode="both_flat")
        env_bf.reset()
        _, _, _, _, info1 = env_bf.step(1)
        self.assertEqual(info1["position"], 1)
        _, _, _, _, info2 = env_bf.step(0)
        self.assertEqual(info2["position"], 0)
        self.assertEqual(info2["total_trades"], 2)

        env_lo = OptionsAwareV2TradingEnv(c, f, mode="long_only")
        self.assertEqual(env_lo.action_space.n, 2)
        env_lo.reset()
        _, _, _, _, lo1 = env_lo.step(1)
        self.assertEqual(lo1["position"], 1)
        _, _, _, _, lo2 = env_lo.step(0)
        self.assertEqual(lo2["position"], 0)
        with self.assertRaises(ValueError):
            env_lo.step(2)

        env_so = OptionsAwareV2TradingEnv(c, f, mode="short_only")
        self.assertEqual(env_so.action_space.n, 2)
        env_so.reset()
        _, _, _, _, so1 = env_so.step(1)
        self.assertEqual(so1["position"], -1)
        _, _, _, _, so2 = env_so.step(0)
        self.assertEqual(so2["position"], 0)
        with self.assertRaises(ValueError):
            env_so.step(2)

        env_leg = OptionsAwareV2TradingEnv(c, f, mode="legacy")
        env_leg.reset()
        env_leg.step(1)
        _, _, _, _, leg2 = env_leg.step(0)
        self.assertEqual(leg2["position"], 1)
        self.assertEqual(leg2["total_trades"], 1)

    def test_evaluate_v2_datasets_for_long_only_and_short_only(self):
        c, f = self._sample()
        ds = SimpleNamespace(
            symbol="BANKNIFTY", timeframe="1h", contract_id=1,
            contract_symbol="BANKNIFTY26OCTFUT", expiry_date="2026-10-27",
            futures_candles=c,
        )
        dummy = SimpleNamespace(predict=lambda obs, deterministic=True: (np.array(1), None))
        res_lo = evaluate_v2_datasets(dummy, [ds], [f], mode="long_only")
        res_so = evaluate_v2_datasets(dummy, [ds], [f], mode="short_only")
        self.assertEqual(res_lo["contracts"][0]["action_counts"], {"flat": 0, "long": 7, "short": 0})
        self.assertEqual(res_so["contracts"][0]["action_counts"], {"flat": 0, "long": 0, "short": 7})


class PooledV2TrainingTests(unittest.TestCase):

    def test_pooled_training_uses_independent_per_contract_scalers(self):
        t0 = datetime(2026, 10, 1, 9, 15, tzinfo=IST).astimezone(dt_timezone.utc)
        ts = [t0 + timedelta(hours=i) for i in range(40)]

        def make_ds(sym, cid, px, vol):
            c = np.zeros((40, 13), dtype=np.float64)
            c[:, 0:4] = px
            c[:, 4] = vol
            c[:, 5] = vol * 5.0
            c[:, 6] = 1.0
            opt = np.zeros((40, len(V2_FEATURE_NAMES) - 13), dtype=np.float64)
            return OptionsAwareV2Dataset(
                symbol=sym, timeframe="1h", contract_id=cid,
                contract_symbol=f"NSE:{sym}26OCTFUT",
                expiry_date=date(2026, 10, 27), timestamps=ts,
                futures_candles=c, option_features=opt,
                feature_names=V2_FEATURE_NAMES, metadata={},
            )

        ds_map = {"BANKNIFTY": [make_ds("BANKNIFTY", 1, 55000.0, 10000.0)], "IDFCFIRSTB": [make_ds("IDFCFIRSTB", 2, 70.0, 500000.0)]}
        with tempfile.TemporaryDirectory() as tmp,              patch("rl_prediction.options_aware.v2_trainer.ARTIFACT_ROOT_V2", Path(tmp)),              patch("rl_prediction.options_aware.v2_trainer.RLTrainingRun") as mock_run,              patch("rl_prediction.options_aware.v2_trainer.build_options_aware_v2_datasets", side_effect=lambda symbol, timeframe: ds_map[symbol]):
            res = train_options_aware_v2_pooled(
                timeframe="1h", total_timesteps=1024, mode="long_only",
                symbols=("BANKNIFTY", "IDFCFIRSTB"),
            )
            self.assertEqual(res["validation"]["contract_count"], 2)
            self.assertTrue(Path(res["artifact_path"]).exists())
            self.assertEqual(mock_run.objects.using.return_value.filter.return_value.update.call_count, 1)


class V2PredictorAndApiTests(unittest.TestCase):

    def test_predict_api_handles_unavailable_and_ok_paper_signals(self):
        from django.test import Client
        client = Client()
        with patch("rl_prediction.views.predict_live_v2_signal", return_value={
            "status": "ok", "paper_only": True, "symbol": "BANKNIFTY", "timeframe": "1h",
            "model_run_id": "abc123", "model_mode": "long_only", "signal": "LONG",
            "probabilities": {"flat": 20.0, "long": 80.0, "short": 0.0},
            "validation": {"portfolio_return_pct": 0.5, "worst_contract_drawdown_pct": 0.4, "total_trades": 5},
            "learned_weights_pct": {"technicals_and_candle_patterns": 40.0},
            "v2_indicators": {"rsi_14": 55.0},
        }):
            resp = client.get("/rl-prediction/api/predict/?symbol=BANKNIFTY&timeframe=1h&mode=long_only")
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertEqual(payload["signal"], "LONG")
            self.assertTrue(payload["paper_only"])

    def test_select_latest_v2_run_prefers_full_and_default_position_fraction(self):
        runs = [
            SimpleNamespace(run_id="pooled_newest", metrics={"mode": "long_only", "pooled": True, "feature_set": "full", "position_fraction": 0.25}),
            SimpleNamespace(run_id="ablation_fo", metrics={"mode": "long_only", "feature_set": "futures_options", "position_fraction": 0.25}),
            SimpleNamespace(run_id="full_pf50", metrics={"mode": "long_only", "position_fraction": 0.5}),
            SimpleNamespace(run_id="full_pf25_winner", metrics={"mode": "long_only", "position_fraction": 0.25}),
            SimpleNamespace(run_id="short_run", metrics={"mode": "short_only", "position_fraction": 0.25}),
        ]
        with patch("rl_prediction.options_aware.v2_predictor.RLTrainingRun") as mock_cls:
            mock_cls.objects.using.return_value.filter.return_value.order_by.return_value = runs
            self.assertEqual(select_latest_v2_run("SBIN", "1h", "long_only").run_id, "full_pf25_winner")
            self.assertEqual(
                select_latest_v2_run("SBIN", "1h", "long_only", feature_set="futures_options").run_id,
                "ablation_fo",
            )
            self.assertEqual(
                select_latest_v2_run("SBIN", "1h", "long_only", feature_set="full", position_fraction=None).run_id,
                "full_pf50",
            )
            self.assertEqual(select_latest_v2_run("SBIN", "1h", "short_only").run_id, "short_run")

    def test_select_latest_v2_run_falls_back_gracefully(self):
        runs = [
            SimpleNamespace(run_id="ablation_fo", metrics={"mode": "long_only", "feature_set": "futures_options", "position_fraction": 0.25}),
            SimpleNamespace(run_id="full_pf50_only", metrics={"mode": "long_only", "position_fraction": 0.5}),
        ]
        with patch("rl_prediction.options_aware.v2_predictor.RLTrainingRun") as mock_cls:
            mock_cls.objects.using.return_value.filter.return_value.order_by.return_value = runs
            # No pf=0.25 full run exists -> falls back to full_pf50_only before ablation_fo.
            self.assertEqual(select_latest_v2_run("SBIN", "1h", "long_only").run_id, "full_pf50_only")


class FeatureSetAblationTests(unittest.TestCase):

    def test_futures_options_masks_only_technicals(self):
        rng = np.random.default_rng(1)
        mat = rng.normal(size=(10, len(V2_FEATURE_NAMES))).astype(np.float32)
        full = _apply_feature_set_mask([mat], "full")[0]
        fo = _apply_feature_set_mask([mat], "futures_options")[0]
        np.testing.assert_allclose(full, mat)
        np.testing.assert_allclose(fo[:, :77], mat[:, :77])
        self.assertTrue(np.all(fo[:, 77:89] == 0.0))


class V2RegimePaperTradingTests(unittest.TestCase):

    def test_classify_market_regime(self):
        self.assertEqual(classify_market_regime(1.0, 0.25, 0.80), "UPTREND")
        self.assertEqual(classify_market_regime(-1.0, -0.15, -0.60), "DOWNTREND")
        self.assertEqual(classify_market_regime(1.0, -0.10, 0.50), "CHOPPY")
        self.assertEqual(classify_market_regime(-1.0, 0.10, -0.50), "CHOPPY")
        self.assertEqual(classify_market_regime(1.0, 0.0, 0.50), "CHOPPY")

    def test_route_regime_signal_all_regimes(self):
        long_hit = {"run": None, "run_id": "r_l", "direction": "LONG", "probabilities": {"flat": 15.0, "long": 85.0, "short": 0.0}}
        long_flat = {"run": None, "run_id": "r_l", "direction": "FLAT", "probabilities": {"flat": 90.0, "long": 10.0, "short": 0.0}}
        short_hit = {"run": None, "run_id": "r_s", "direction": "SHORT", "probabilities": {"flat": 20.0, "long": 0.0, "short": 80.0}}
        short_flat = {"run": None, "run_id": "r_s", "direction": "FLAT", "probabilities": {"flat": 88.0, "long": 0.0, "short": 12.0}}
        both_short = {"run": None, "run_id": "r_b", "direction": "SHORT", "probabilities": {"flat": 10.0, "long": 15.0, "short": 75.0}}

        # Uptrend uses long_only even if short_only fired
        up = route_regime_signal("UPTREND", long_hit, short_hit)
        self.assertEqual(up["direction"], "LONG")
        self.assertEqual(up["model_label"], "long_only")

        # Downtrend uses short_only even if long_only fired
        dn = route_regime_signal("DOWNTREND", long_hit, short_hit)
        self.assertEqual(dn["direction"], "SHORT")
        self.assertEqual(dn["model_label"], "short_only")

        # Choppy specialists: single side wins, conflict -> FLAT for safety
        ch_l = route_regime_signal("CHOPPY", long_hit, short_flat, choppy_engine="specialists")
        self.assertEqual(ch_l["direction"], "LONG")
        ch_s = route_regime_signal("CHOPPY", long_flat, short_hit, choppy_engine="specialists")
        self.assertEqual(ch_s["direction"], "SHORT")
        ch_conflict = route_regime_signal("CHOPPY", long_hit, short_hit, choppy_engine="specialists")
        self.assertEqual(ch_conflict["direction"], "FLAT")

        # Choppy both_flat engine
        ch_bf = route_regime_signal("CHOPPY", long_flat, short_flat, both_res=both_short, choppy_engine="both_flat")
        self.assertEqual(ch_bf["direction"], "SHORT")
        self.assertEqual(ch_bf["model_label"], "both_flat")

    def test_determine_next_action_transitions(self):
        self.assertEqual(determine_next_action("FLAT", "LONG")["code"], "ENTER_LONG")
        self.assertEqual(determine_next_action("LONG", "LONG")["code"], "HOLD_LONG")
        self.assertEqual(determine_next_action("LONG", "FLAT")["code"], "EXIT_LONG")
        self.assertEqual(determine_next_action("FLAT", "SHORT")["code"], "ENTER_SHORT")
        self.assertEqual(determine_next_action("SHORT", "SHORT")["code"], "HOLD_SHORT")
        self.assertEqual(determine_next_action("SHORT", "FLAT")["code"], "EXIT_SHORT")
        self.assertEqual(determine_next_action("LONG", "SHORT")["code"], "REVERSE_TO_SHORT")
        self.assertEqual(determine_next_action("SHORT", "LONG")["code"], "REVERSE_TO_LONG")
        self.assertEqual(determine_next_action("FLAT", "FLAT")["code"], "STAY_FLAT")

    def test_paper_trading_page_and_api_endpoints(self):
        from django.test import Client
        client = Client()
        page_resp = client.get("/rl-prediction/paper-trading/")
        self.assertEqual(page_resp.status_code, 200)
        self.assertIn(b"Live Paper Trading", page_resp.content)

        with patch("rl_prediction.views.build_paper_trading_board", return_value={
            "status": "ok", "paper_only": True, "market_regime": "UPTREND", "rows": [], "counts": {}, "accuracy": {},
        }):
            board_resp = client.get("/rl-prediction/api/paper-trading/board/?timeframe=1h&regime_policy=auto_symbol")
            self.assertEqual(board_resp.status_code, 200)
            self.assertEqual(board_resp.json()["market_regime"], "UPTREND")

        with patch("rl_prediction.views.sync_paper_trading_signals", return_value={
            "status": "ok", "applied": True, "signals_logged": 12, "signals_backfilled": 2, "signals_already_logged": 0, "outcomes_evaluated": 0,
        }):
            sync_resp = client.post("/rl-prediction/api/paper-trading/sync/", {"timeframe": "1h", "session_mode": "nse_hybrid"})
            self.assertEqual(sync_resp.status_code, 200)
            self.assertEqual(sync_resp.json()["signals_logged"], 12)

        with patch("rl_prediction.views.export_paper_trades_csv", return_value="candle_time_ist,symbol\n2026-12-10 09:15 IST,BANKNIFTY\n"):
            csv_resp = client.get("/rl-prediction/api/paper-trading/export.csv?timeframe=1h")
            self.assertEqual(csv_resp.status_code, 200)
            self.assertIn("text/csv", csv_resp["Content-Type"])
            self.assertIn(b"BANKNIFTY", csv_resp.content)

    def test_fast_ema9_regime_downgrade_and_nse_hybrid_overnight_rules(self):
        # Fast EMA9 reversal guard downgrades lagging UPTREND -> CHOPPY immediately
        self.assertEqual(classify_market_regime(1.0, 0.25, 0.80, ema9_dist_pct=0.10), "UPTREND")
        self.assertEqual(classify_market_regime(1.0, 0.25, 0.80, ema9_dist_pct=-0.05), "CHOPPY")
        self.assertEqual(classify_market_regime(-1.0, -0.20, -0.50, ema9_dist_pct=0.05), "CHOPPY")

        # NSE Hybrid overnight rules: stocks LONG only; BANKNIFTY both LONG & SHORT
        self.assertTrue(is_overnight_allowed("SBIN", "LONG", "nse_hybrid"))
        self.assertFalse(is_overnight_allowed("SBIN", "SHORT", "nse_hybrid"))
        self.assertTrue(is_overnight_allowed("BANKNIFTY", "LONG", "nse_hybrid"))
        self.assertTrue(is_overnight_allowed("BANKNIFTY", "SHORT", "nse_hybrid"))
        self.assertFalse(is_overnight_allowed("BANKNIFTY", "LONG", "intraday"))

        # Next-day carry rule resets prior-day stock SHORT -> FLAT, keeps stock LONG & BN SHORT
        d1 = datetime(2026, 12, 10, 15, 15, tzinfo=IST).astimezone(dt_timezone.utc)
        d2 = datetime(2026, 12, 11, 9, 15, tzinfo=IST).astimezone(dt_timezone.utc)
        sbin_short = apply_session_carry_rule("SBIN", {"position": "SHORT", "observed_at": d1, "entry_price": 1100.0}, d2, "nse_hybrid")
        sbin_long = apply_session_carry_rule("SBIN", {"position": "LONG", "observed_at": d1, "entry_price": 1100.0}, d2, "nse_hybrid")
        bn_short = apply_session_carry_rule("BANKNIFTY", {"position": "SHORT", "observed_at": d1, "entry_price": 64000.0}, d2, "nse_hybrid")
        self.assertEqual(sbin_short["position"], "FLAT")
        self.assertEqual(sbin_long["position"], "LONG")
        self.assertEqual(bn_short["position"], "SHORT")

    def test_nse_math_guards_and_portfolio_obs_vector(self):
        midday = datetime(2026, 12, 10, 11, 15, tzinfo=IST).astimezone(dt_timezone.utc)
        eod = datetime(2026, 12, 10, 15, 15, tzinfo=IST).astimezone(dt_timezone.utc)

        # Low-confidence fresh entry blocked
        g_low = apply_nse_math_and_session_guards(
            symbol="SBIN", candle_time=midday, timeframe="1h", effective_regime="UPTREND",
            prev_position="FLAT", raw_direction="LONG", confidence_pct=65.0, atr_pct=0.50,
            decision_reason="base", session_mode="nse_hybrid",
        )
        self.assertEqual(g_low["direction"], "FLAT")
        self.assertTrue(g_low["guarded"])

        # Choppy low-ATR entry blocked
        g_atr = apply_nse_math_and_session_guards(
            symbol="SBIN", candle_time=midday, timeframe="1h", effective_regime="CHOPPY",
            prev_position="FLAT", raw_direction="LONG", confidence_pct=92.0, atr_pct=0.20,
            decision_reason="base", session_mode="nse_hybrid",
        )
        self.assertEqual(g_atr["direction"], "FLAT")
        self.assertTrue(g_atr["guarded"])

        # Reversal below 85% downgraded to FLAT exit first
        g_rev = apply_nse_math_and_session_guards(
            symbol="SBIN", candle_time=midday, timeframe="1h", effective_regime="CHOPPY",
            prev_position="LONG", raw_direction="SHORT", confidence_pct=80.0, atr_pct=0.50,
            decision_reason="base", session_mode="nse_hybrid",
        )
        self.assertEqual(g_rev["direction"], "FLAT")
        self.assertTrue(g_rev["guarded"])

        # EOD 15:15 IST squares off stock SHORT, keeps stock LONG and BANKNIFTY SHORT
        g_sbin_eod = apply_nse_math_and_session_guards(
            symbol="SBIN", candle_time=eod, timeframe="1h", effective_regime="DOWNTREND",
            prev_position="SHORT", raw_direction="SHORT", confidence_pct=95.0, atr_pct=0.50,
            decision_reason="base", session_mode="nse_hybrid",
        )
        self.assertEqual(g_sbin_eod["direction"], "FLAT")
        self.assertTrue(g_sbin_eod["eod_squared_off"])

        g_bn_eod = apply_nse_math_and_session_guards(
            symbol="BANKNIFTY", candle_time=eod, timeframe="1h", effective_regime="DOWNTREND",
            prev_position="SHORT", raw_direction="SHORT", confidence_pct=95.0, atr_pct=0.50,
            decision_reason="base", session_mode="nse_hybrid",
        )
        self.assertEqual(g_bn_eod["direction"], "SHORT")
        self.assertFalse(g_bn_eod["eod_squared_off"])

        # Portfolio obs vector stays in-distribution for single-side specialists
        v_long_in_short = build_portfolio_obs_vector({"position": "LONG", "equity_ratio": 1.02, "drawdown": 0.01, "bars_held": 3, "trade_rate": 0.2}, "short_only")
        v_long_in_long = build_portfolio_obs_vector({"position": "LONG", "equity_ratio": 1.02, "drawdown": 0.01, "bars_held": 3, "trade_rate": 0.2}, "long_only")
        self.assertEqual(float(v_long_in_short[0]), 0.0)
        self.assertEqual(float(v_long_in_long[0]), 1.0)

    def test_adaptive_bayesian_brain_learns_from_mistakes_and_persists(self):
        import tempfile
        from pathlib import Path
        from rl_prediction.options_aware.v2_adaptive_learner import (
            OnlineBayesianBrain,
            extract_adaptive_feature_vector,
            load_adaptive_brain,
            save_adaptive_brain,
        )

        brain = OnlineBayesianBrain()
        # High RSI / uptrend technicals repeatedly LOSE (mean-reversion regime)
        x_overbought = extract_adaptive_feature_vector(
            indicators={"rsi_14": 82.0, "supertrend_dir": 1, "ema9_dist_pct": 1.2, "ema_trend_dist_pct": 1.0, "ema_50_dist_pct": 2.0, "atr_pct": 0.65, "pcr_oi_percentile": 20.0, "fut_buildup": "Long Buildup"},
            specialists={"long_prob": 70.0, "short_prob": 20.0},
        )
        for _ in range(18):
            brain.update(x=x_overbought, actual_return_pct=-0.85, symbol="PNB", hour_ist="10:15", taken_direction="LONG")

        prob_after = brain.predict_proba(x_overbought, symbol="PNB", hour_ist="10:15")
        # Brain must learn from mistakes: P(long) drops well below 50%, P(short) rises, PNB LONG reliability drops!
        self.assertLess(prob_after["p_long"], 42.0)
        self.assertGreater(prob_after["p_short"], 58.0)
        self.assertLess(prob_after["sym_long_post_pct"], 36.0)

        dec = brain.decide_direction(prob_info=prob_after, prev_position="FLAT", atr_pct=0.65)
        self.assertEqual(dec["direction"], "SHORT")

        # Minimum-hold hysteresis holds SHORT through mild noise
        mild_prob = dict(prob_after, p_short=51.0, ev_short_gross_pct=0.01, ev_short_net_entry_pct=-0.10, p_long=49.0, ev_long_net_entry_pct=-0.12)
        hold_dec = brain.decide_direction(prob_info=mild_prob, prev_position="SHORT", atr_pct=0.65)
        self.assertEqual(hold_dec["direction"], "SHORT")

        # SQLite save/load round-trip preserves learned weights & samples
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "test_brain.sqlite3"
            save_adaptive_brain(brain, timeframe="1h", db_path=db_file)
            loaded = load_adaptive_brain(timeframe="1h", db_path=db_file)
            self.assertEqual(loaded.samples_seen, 18)
            np.testing.assert_allclose(loaded.weights, brain.weights, atol=1e-5)

    def test_automatic_next_month_expiry_rollover_and_eod_exit(self):
        from types import SimpleNamespace
        from rl_prediction.options_aware.v2_predictor import (
            build_rollover_warm_series,
            select_active_contract_dataset,
        )

        # Build two contracts: Dec expiring 2026-12-29 (100 bars) and Jan expiring 2027-01-25 (10 bars)
        dec_ts = [datetime(2026, 12, 10, 9, 15, tzinfo=IST) + timedelta(hours=i) for i in range(100)]
        jan_ts = [datetime(2026, 12, 29, 10, 15, tzinfo=IST) + timedelta(hours=i) for i in range(10)]
        dec_c = np.tile(np.array([64000.0, 64100.0, 63900.0, 64050.0, 1000.0]), (100, 1))
        jan_c = np.tile(np.array([64400.0, 64500.0, 64300.0, 64450.0, 500.0]), (10, 1))
        ds_dec = SimpleNamespace(contract_symbol="NSE:BANKNIFTY26DECFUT", expiry_date="2026-12-29", timestamps=dec_ts, candles=dec_c)
        ds_jan = SimpleNamespace(contract_symbol="NSE:BANKNIFTY27JANFUT", expiry_date="2027-01-25", timestamps=jan_ts, candles=jan_c)

        # 1. Before expiry (Dec 19 10:30 IST): MUST pick current month 26DECFUT, NOT jump early to 27JANFUT!
        cur_pre, _, info_pre = select_active_contract_dataset([ds_dec, ds_jan], now_dt=datetime(2026, 12, 19, 10, 30, tzinfo=IST))
        self.assertEqual(cur_pre.contract_symbol, "NSE:BANKNIFTY26DECFUT")
        self.assertEqual(info_pre["next_contract"], "NSE:BANKNIFTY27JANFUT")

        # 2. On expiry day AFTER 15:30 IST (Dec 29 15:35 IST): MUST auto-select next month 27JANFUT!
        cur_post, prev_post, info_post = select_active_contract_dataset([ds_dec, ds_jan], now_dt=datetime(2026, 12, 29, 15, 35, tzinfo=IST))
        self.assertEqual(cur_post.contract_symbol, "NSE:BANKNIFTY27JANFUT")
        self.assertEqual(prev_post.contract_symbol, "NSE:BANKNIFTY26DECFUT")
        self.assertEqual(info_post["rolled_from_contract"], "NSE:BANKNIFTY26DECFUT")

        # 3. Day 1 after rollover (only 10 bars in 27JANFUT): warmup stitch fills indicator history cleanly
        st_ts, st_c, warm_n = build_rollover_warm_series(cur_post, prev_post, window=80, min_warmup=60)
        self.assertGreater(warm_n, 0)
        self.assertEqual(len(st_ts), warm_n + 10)
        self.assertAlmostEqual(float(st_c[-1, 3]), 64450.0, places=2)

        # 4. Expiry-day 15:15 IST bar forces EXIT -> FLAT even for BANKNIFTY (and resets on contract rollover)
        exp_eod = datetime(2026, 12, 29, 15, 15, tzinfo=IST).astimezone(dt_timezone.utc)
        g_exp = apply_nse_math_and_session_guards(
            symbol="BANKNIFTY", candle_time=exp_eod, timeframe="1h", effective_regime="ADAPTIVE",
            prev_position="LONG", raw_direction="LONG", confidence_pct=80.0, atr_pct=0.5,
            decision_reason="base", session_mode="nse_hybrid", skip_confidence_gates=True,
            active_expiry_date="2026-12-29",
        )
        self.assertEqual(g_exp["direction"], "FLAT")
        self.assertTrue(g_exp["eod_squared_off"])

        rolled_state = apply_session_carry_rule(
            "BANKNIFTY",
            {"position": "LONG", "contract_symbol": "NSE:BANKNIFTY26DECFUT", "observed_at": exp_eod, "entry_price": 64000.0},
            datetime(2026, 12, 30, 9, 15, tzinfo=IST).astimezone(dt_timezone.utc),
            session_mode="nse_hybrid",
            current_contract_symbol="NSE:BANKNIFTY27JANFUT",
        )
        self.assertEqual(rolled_state["position"], "FLAT")

    def test_retrain_brain_and_timeframe_accuracy_endpoints(self):
        from django.test import Client
        client = Client()
        with patch("rl_prediction.views.run_causal_walkforward_and_train", return_value={"status": "ok", "samples_learned": 100, "adaptive_net_pct": -5.0, "baseline_net_pct": -28.0, "improvement_net_pct": 23.0}):
            with patch("rl_prediction.views.compute_multi_timeframe_accuracy_matrix", return_value={"status": "ok", "overall_best_timeframe": "1d", "rows": []}):
                with patch("rl_prediction.views.get_adaptive_brain_diagnostics", return_value={"samples_seen": 100}):
                    resp = client.post("/rl-prediction/api/paper-trading/retrain-brain/", {"timeframe": "1h"})
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.json()["walkforward"]["improvement_net_pct"], 23.0)

        with patch("rl_prediction.views.load_cached_mtf_accuracy", return_value={"status": "ok", "overall_best_timeframe": "1d", "rows": []}):
            resp2 = client.get("/rl-prediction/api/paper-trading/timeframe-accuracy/")
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.json()["overall_best_timeframe"], "1d")
