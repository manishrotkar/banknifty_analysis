"""Unit tests for Advanced Indicators, Strategy Presets, Multi-Scenario Backtesting & Data Centre."""

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
from unittest.mock import patch
from zoneinfo import ZoneInfo

from django.test import Client, SimpleTestCase

from chain.backtesting_engine import (
    BACKTEST_CATALOG,
    _BarSeriesCache,
    _calc_kama,
    _calc_mfi,
    _simulate_signals_with_rollover_and_exits,
    optimize_backtest_grid,
    parse_timeframe,
    run_multi_scenario_backtest,
)
from chain.backtesting_store import (
    export_backtest_run_csv,
    get_backtest_run_detail,
    list_backtest_runs,
    save_backtest_run,
)
from chain.indicator_calculations import calculate_indicators

IST = ZoneInfo("Asia/Kolkata")


class IsoquantSuiteTests(SimpleTestCase):
    def test_advanced_indicators_vwap_bb_macd_adx(self):
        base = datetime(2026, 12, 18, 9, 15, tzinfo=IST)
        candles = []
        px = 64000.0
        for i in range(65):
            px += (25.0 if i % 3 != 0 else -15.0)
            candles.append(
                {
                    "timestamp": base + timedelta(minutes=15 * i),
                    "open": px - 10.0,
                    "high": px + 35.0,
                    "low": px - 30.0,
                    "close": px,
                    "volume": 1000 + i * 25,
                }
            )
        out = calculate_indicators(candles)
        last = out[-1]
        self.assertIsNotNone(last["vwap"])
        self.assertIsNotNone(last["bb_upper"])
        self.assertIsNotNone(last["bb_lower"])
        self.assertGreater(last["bb_upper"], last["bb_lower"])
        self.assertIsNotNone(last["macd"])
        self.assertIsNotNone(last["macd_signal"])
        self.assertIsNotNone(last["macd_hist"])
        self.assertIsNotNone(last["adx14"])
        self.assertGreaterEqual(last["adx14"], 0.0)
        self.assertLessEqual(last["adx14"], 100.0)
        self.assertIsNotNone(last["atr_pct"])

    def test_backtesting_flexible_cost_and_store_roundtrip(self):
        # Synthetic trending series so trades occur deterministically without touching DB
        base = datetime(2026, 12, 1, 9, 15, tzinfo=IST)
        raw = []
        px = 1000.0
        for i in range(90):
            # 30 bars up, 30 bars down, 30 bars up
            step = 4.0 if (i < 30 or i >= 60) else -4.0
            px += step
            raw.append(
                {
                    "timestamp": base + timedelta(hours=i),
                    "open": px - 1.0,
                    "high": px + 5.0,
                    "low": px - 5.0,
                    "close": px,
                    "volume": 5000.0,
                    "open_interest": 100000.0 + i * 500.0,
                    "contract_symbol": "NSE:SBIN26DECFUT",
                }
            )
        enriched = calculate_indicators(raw)

        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "test_bt.sqlite3"
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(enriched, 0)):
                res_high = run_multi_scenario_backtest(
                    category="technical",
                    strategy="supertrend",
                    symbol="SBIN",
                    timeframe="1h",
                    horizon="1m",
                    round_trip_cost_pct=0.14,
                    capital_inr=200000.0,
                    save=True,
                    sqlite_path=db_file,
                )
                res_low = run_multi_scenario_backtest(
                    category="technical",
                    strategy="supertrend",
                    symbol="SBIN",
                    timeframe="1h",
                    horizon="1m",
                    round_trip_cost_pct=0.06,
                    capital_inr=200000.0,
                    save=True,
                    sqlite_path=db_file,
                )

            self.assertGreater(res_high["metrics"]["total_trades"], 0)
            self.assertAlmostEqual(
                res_high["metrics"]["gross_pnl_pct"],
                res_low["metrics"]["gross_pnl_pct"],
                places=3,
            )
            # Lower broker trading cost (0.06% vs 0.14%) MUST produce strictly higher Net P&L!
            self.assertGreater(res_low["metrics"]["net_pnl_pct"], res_high["metrics"]["net_pnl_pct"])

            runs = list_backtest_runs(limit=10, sqlite_path=db_file)
            self.assertEqual(len(runs), 2)
            detail = get_backtest_run_detail(res_low["run_id"], sqlite_path=db_file)
            self.assertIsNotNone(detail)
            self.assertEqual(len(detail["trades"]), res_low["metrics"]["total_trades"])
            csv_txt = export_backtest_run_csv(res_low["run_id"], sqlite_path=db_file)
            self.assertIn("ISOQUANT Backtest Report", csv_txt)
            self.assertIn("SBIN", csv_txt)

    def test_backtesting_rejects_non_banknifty_symbols(self):
        with self.assertRaises(ValueError):
            run_multi_scenario_backtest(symbol="RELIANCE", save=False)

    def test_pages_render_200_and_contain_unified_navigation(self):
        client = Client()
        with patch("chain.backtesting_views.get_backtest_storage_info", return_value={"pg_ready": False, "runs_count": 0, "trades_count": 0}):
            for path, marker in [
                ("/overview/", b"Market Overview"),
                ("/backtesting/", b"Multi-Scenario Backtesting Engine"),
                ("/data-centre/", b"Unified Data Centre"),
                ("/indicators/", b"indicators.js"),
            ]:
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200, f"Failed page: {path}")
                self.assertIn(marker, resp.content)

    def test_parse_timeframe_flexible(self):
        self.assertEqual(parse_timeframe("3m"), ("3m", "m", 3))
        self.assertEqual(parse_timeframe("9min"), ("9m", "m", 9))
        self.assertEqual(parse_timeframe("60m"), ("1h", "m", 60))
        self.assertEqual(parse_timeframe("2h"), ("2h", "m", 120))
        self.assertEqual(parse_timeframe("1d"), ("1d", "d", 1))
        self.assertEqual(parse_timeframe("1w"), ("1w", "w", 7))
        with self.assertRaises(ValueError):
            parse_timeframe("0m")
        with self.assertRaises(ValueError):
            parse_timeframe("bad_tf")

    def test_contract_rollover_no_phantom_basis_profit(self):
        """Force-closing expiring contract on rollover must NOT book the Nov->Dec basis jump as profit."""
        import numpy as np

        base = datetime(2026, 11, 19, 9, 15, tzinfo=IST)
        bars = [
            {"timestamp": base, "open": 60000.0, "high": 60050.0, "low": 59950.0, "close": 60000.0, "volume": 1000.0, "open_interest": 10000.0, "contract_symbol": "NSE:BANKNIFTY26NOVFUT"},
            {"timestamp": base + timedelta(hours=1), "open": 60000.0, "high": 60050.0, "low": 59950.0, "close": 60000.0, "volume": 1000.0, "open_interest": 10000.0, "contract_symbol": "NSE:BANKNIFTY26NOVFUT"},
            # Contract rolls over with a +1000 pt futures basis jump; price inside each contract is flat!
            {"timestamp": base + timedelta(days=1), "open": 61000.0, "high": 61050.0, "low": 60950.0, "close": 61000.0, "volume": 1000.0, "open_interest": 10000.0, "contract_symbol": "NSE:BANKNIFTY26DECFUT"},
            {"timestamp": base + timedelta(days=1, hours=1), "open": 61000.0, "high": 61050.0, "low": 60950.0, "close": 61000.0, "volume": 1000.0, "open_interest": 10000.0, "contract_symbol": "NSE:BANKNIFTY26DECFUT"},
        ]
        cache = _BarSeriesCache(bars, 0, "1h")
        sig = np.array([1, 1, 1, 1], dtype=np.int8)
        trades, summary = _simulate_signals_with_rollover_and_exits(
            cache, sig, symbol="BANKNIFTY", strategy_label="test",
            round_trip_cost_pct=0.10, capital_inr=200000.0,
        )
        # Must split into 2 trades (Rollover Close on NOVFUT + End Close on DECFUT), with 0.0% gross return!
        self.assertEqual(len(trades), 2)
        self.assertAlmostEqual(summary["gross_pnl_pct"], 0.0, places=4)
        self.assertIn("Rollover", trades[0]["notes"])

    def test_kama_mfi_exits_and_top5_optimizer(self):
        import numpy as np

        base = datetime(2026, 10, 1, 9, 15, tzinfo=IST)
        bars = []
        px = 55000.0
        for i in range(160):
            # Oscillating trend regimes so MA/KAMA/MFI generate multiple clean trades
            cyc = i % 40
            step = 110.0 if cyc < 20 else -95.0
            px = max(40000.0, px + step)
            bars.append(
                {
                    "timestamp": base + timedelta(hours=i),
                    "open": px - 30.0,
                    "high": px + 80.0,
                    "low": px - 80.0,
                    "close": px,
                    "volume": 5000.0 + (i % 7) * 800.0,
                    "open_interest": 120000.0 + i * 250.0,
                    "contract_symbol": "NSE:BANKNIFTY26DECFUT",
                }
            )
        close = np.array([b["close"] for b in bars])
        high = np.array([b["high"] for b in bars])
        low = np.array([b["low"] for b in bars])
        vol = np.array([b["volume"] for b in bars])
        kama = _calc_kama(close, 10, 2, 30)
        mfi = _calc_mfi(high, low, close, vol, 14)
        self.assertFalse(np.isnan(kama[-1]))
        self.assertGreaterEqual(float(mfi[-1]), 0.0)
        self.assertLessEqual(float(mfi[-1]), 100.0)

        with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(bars, 30)):
            res_combo = run_multi_scenario_backtest(
                category="technical",
                strategy="multi_indicator",
                symbol="BANKNIFTY",
                timeframe="9m",
                horizon="3m",
                exit_rule="kama_or_mfi_exit",
                combo_indicators=["ma_crossover", "kama", "mfi"],
                combo_mode="majority",
                indicator_params={"ma_type": "ema", "ma_fast": 5, "ma_slow": 15, "kama_er": 10, "mfi_period": 14},
                save=False,
            )
            self.assertEqual(res_combo["params"]["timeframe"], "9m")
            self.assertEqual(res_combo["params"]["exit_rule"], "kama_or_mfi_exit")
            self.assertGreater(res_combo["metrics"]["total_trades"], 0)

            opt = optimize_backtest_grid(
                category="technical",
                strategy="ma_crossover",
                symbol="BANKNIFTY",
                timeframes=["9m", "1h"],
                horizon="3m",
                round_trip_cost_pct=0.11,
                exit_rules=["signal_flip", "kama_exit"],
                param_ranges={"ma_fast": {"min": 5, "max": 20, "step": 5}, "ma_slow": {"min": 15, "max": 45, "step": 15}},
                top_k=5,
                min_trades=2,
            )
            self.assertEqual(opt["status"], "ok")
            self.assertGreaterEqual(len(opt["top_results"]), 1)
            self.assertLessEqual(len(opt["top_results"]), 5)
            self.assertEqual(opt["top_results"][0]["rank"], 1)
            self.assertIn("apply_payload", opt["top_results"][0])

            # Verify HTTP POST /backtesting/api/optimize/ accepts BOTH comma-string & list timeframes
            import json as _json
            client = Client()
            resp = client.post(
                "/backtesting/api/optimize/",
                data=_json.dumps({
                    "category": "technical",
                    "strategy": "multi_indicator",
                    "symbol": "BANKNIFTY",
                    "timeframes": "9m, 1h",
                    "horizon": "3m",
                    "round_trip_cost_pct": 0.11,
                    "exit_rules": ["signal_flip", "kama_exit"],
                    "combo_indicators": ["supertrend", "rsi_trend"],
                    "combo_mode": "all",
                    "param_ranges": {"st_period": {"min": 7, "max": 13, "step": 3}, "st_mult": {"min": 2.0, "max": 3.0, "step": 1.0}},
                    "top_k": 5,
                    "min_trades": 1,
                }),
                content_type="application/json",
            )
            self.assertEqual(resp.status_code, 200, resp.content)
            body = resp.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["timeframes_tested"], ["9m", "1h"])

    def test_dedicated_option_backtester_intraday_positional_compare_and_optimizer(self):
        from chain.option_backtesting_engine import (
            compare_option_adjustments,
            optimize_option_strategies,
            parse_hhmm,
            run_option_backtest,
        )

        self.assertEqual(parse_hhmm("09:40"), (9, 40, "09:40"))
        self.assertEqual(parse_hhmm("15:30"), (15, 30, "15:30"))
        with self.assertRaises(ValueError):
            parse_hhmm("17:00")

        # Build 6 synthetic trading days of 5-minute candles (09:15..15:25)
        bars = []
        px = 63000.0
        for d_off in range(6):
            day_start = datetime(2026, 12, 1 + d_off, 9, 15, tzinfo=IST)
            for m in range(0, 375, 5):
                px += (15.0 if (m // 5) % 4 < 2 else -12.0)
                bars.append(
                    {
                        "timestamp": day_start + timedelta(minutes=m),
                        "open": px - 5.0,
                        "high": px + 20.0,
                        "low": px - 20.0,
                        "close": px,
                        "volume": 2000.0,
                        "open_interest": 100000.0,
                        "contract_symbol": "NSE:BANKNIFTY26DECFUT",
                    }
                )

        with patch("chain.option_backtesting_engine._load_raw_bars_with_warmup", return_value=(bars, 0)), \
             patch("chain.option_backtesting_engine._load_option_buckets", return_value={"snapshots": []}):
            # 1. Intraday 09:40 -> 15:25 with SL=0 & Target=0 MUST hold till 15:25 (NOT exit at 09:45!)
            r_int = run_option_backtest(
                symbol="BANKNIFTY", mode="intraday", strategy="short_strangle",
                entry_time="09:40", exit_time="15:25", sl_pct=0.0, target_pct=0.0,
                round_trip_cost_pct=0.35, save=False,
            )
            self.assertEqual(r_int["metrics"]["total_trades"], 6)
            self.assertIn("09:40 IST", r_int["trades"][0]["entry_time"])
            self.assertIn("15:25 IST", r_int["trades"][0]["exit_time"])

            # 2. Positional multi-day hold with Iron Condor & ₹+Slippage cost mode
            r_pos = run_option_backtest(
                symbol="BANKNIFTY", mode="positional", strategy="iron_condor",
                entry_time="09:40", exit_time="15:15", positional_hold_days=3,
                sl_pct=35.0, target_pct=55.0, cost_mode="inr_slippage",
                brokerage_per_order_inr=20.0, slippage_pts_per_leg=2.0, save=False,
            )
            self.assertGreaterEqual(r_pos["metrics"]["total_trades"], 1)
            self.assertGreater(r_pos["margin_info"]["margin_saved_pct"], 20.0)

            # 3. Side-by-side 4-Adjustment Comparison
            cmp_res = compare_option_adjustments(
                symbol="BANKNIFTY", mode="intraday", strategy="short_strangle",
                entry_time="09:40", exit_time="15:25", sl_pct=30.0, target_pct=50.0,
            )
            self.assertEqual(len(cmp_res["comparison"]), 4)

            # 4. Option Auto-Optimizer (Top 5)
            opt_res = optimize_option_strategies(
                symbol="BANKNIFTY", mode="intraday", horizon="1m",
                strategies=["short_strangle", "iron_condor"],
                entry_times=["09:40", "10:15"], exit_time="15:25",
                adjustments=["none", "leg_sl_cost_trail"],
                entry_filters=["none", "iv_filter"],
                otm_steps_list=[2], sl_list=[30.0], target_list=[50.0],
                top_k=5, min_trades=1,
            )
            self.assertEqual(opt_res["status"], "ok")
            self.assertGreaterEqual(len(opt_res["top_results"]), 1)
            self.assertLessEqual(len(opt_res["top_results"]), 5)

            # 5. Regression guard: Iron Condor + Leg SL must NOT leave dangling BUY wing open on a huge rally!
            rally_bars = []
            px_r = 60000.0
            for d_off in range(3):
                ds = datetime(2026, 12, 10 + d_off, 9, 15, tzinfo=IST)
                for m in range(0, 375, 5):
                    px_r += 25.0  # Strong +5000pt rally!
                    rally_bars.append({
                        "timestamp": ds + timedelta(minutes=m),
                        "open": px_r - 5.0, "high": px_r + 10.0, "low": px_r - 10.0, "close": px_r,
                        "volume": 2000.0, "open_interest": 100000.0, "contract_symbol": "NSE:BANKNIFTY26DECFUT",
                    })
            with patch("chain.option_backtesting_engine._load_raw_bars_with_warmup", return_value=(rally_bars, 0)):
                r_ic = run_option_backtest(
                    symbol="BANKNIFTY", mode="positional", strategy="iron_condor",
                    adjustment="leg_sl_cost_trail", entry_time="09:20", exit_time="15:15",
                    positional_hold_days=3, otm_steps=2, wing_steps=2, sl_pct=0.0, target_pct=0.0,
                    leg_sl_pct=35.0, save=False,
                )
                # On a 5000pt runaway rally, an Iron Condor cannot make > +10% (its max profit is only the small credit!)
                self.assertLess(r_ic["metrics"]["gross_pnl_pct"], 10.0)

                # Bull Put Spread + shift_wings_butterfly on an UP rally must NOT buy a naked CE!
                r_bps = run_option_backtest(
                    symbol="BANKNIFTY", mode="positional", strategy="bull_put_spread",
                    adjustment="shift_wings_butterfly", entry_time="09:20", exit_time="15:15",
                    positional_hold_days=3, otm_steps=2, wing_steps=2, sl_pct=0.0, target_pct=0.0,
                    breach_pct=0.85, save=False,
                )
                self.assertEqual(r_bps["trades"][0]["adjustments"], "None")

                # 6. Option Buying (Auto CE/PE + Target Delta 0.60 + Trailing SL + KAMA Exit) on strong rally!
                r_buy = run_option_backtest(
                    symbol="BANKNIFTY", mode="intraday", strategy="auto_directional_buy",
                    entry_time="09:30", exit_time="15:20", entry_filter="orb_breakout",
                    target_delta=0.60, max_iv_pct=30.0, sl_pct=25.0, target_pct=60.0,
                    trail_sl_pct=15.0, use_kama_exit=True, save=False,
                )
                self.assertGreaterEqual(r_buy["metrics"]["total_trades"], 1)
                self.assertIn("Debit", r_buy["trades"][0]["notes"])
                self.assertIn("Δ=", r_buy["trades"][0]["notes"])

                # 7. User's Exact ATM Breakout Credit Spread (otm=0 Sell ATM PE + wing=4 Buy 4-step OTM PE on Custom Level!)
                r_atm_cs = run_option_backtest(
                    symbol="BANKNIFTY", mode="intraday", strategy="auto_directional_spread",
                    entry_time="09:30", exit_time="15:20", entry_filter="custom_level",
                    custom_level=60050.0, otm_steps=0, wing_steps=4, sl_pct=35.0, target_pct=55.0,
                    save=False,
                )
                self.assertGreaterEqual(r_atm_cs["metrics"]["total_trades"], 1)
                self.assertEqual(r_atm_cs["trades"][0]["strategy"], "bull_put_spread")
                self.assertGreater(r_atm_cs["margin_info"]["margin_saved_pct"], 50.0)

                # 8. Major Support & Resistance Breakout Filter (causal prior-day S/R!)
                r_sr = run_option_backtest(
                    symbol="BANKNIFTY", mode="intraday", strategy="auto_directional_buy",
                    entry_time="09:30", exit_time="15:20", entry_filter="sr_breakout",
                    target_delta=0.65, sl_pct=35.0, target_pct=60.0, save=False,
                )
                self.assertGreaterEqual(r_sr["metrics"]["total_trades"], 1)
                self.assertIn("Major Resistance Breakout", r_sr["trades"][0]["notes"])

                # 9. Dhan ±1σ Intraday SD Breakout Filter + Dynamic SD Strike Placement (1σ short / 2σ wing!)
                r_sd1 = run_option_backtest(
                    symbol="BANKNIFTY", mode="intraday", strategy="auto_directional_buy",
                    entry_time="09:20", exit_time="15:20", entry_filter="sd1_breakout",
                    target_delta=0.65, sl_pct=20.0, target_pct=95.0, use_kama_exit=True, save=False,
                )
                self.assertGreaterEqual(r_sd1["metrics"]["total_trades"], 1)
                self.assertIn("+1σ SD Breakout", r_sd1["trades"][0]["notes"])
                self.assertIn("max_drawdown_inr", r_sd1["metrics"])
                self.assertIn("max_losing_streak", r_sd1["metrics"])
                self.assertIn("drawdown_pct", r_sd1["equity_curve"][0])

                r_sd_ic = run_option_backtest(
                    symbol="BANKNIFTY", mode="intraday", strategy="iron_condor",
                    strike_mode="sd", short_sd_mult=1.0, wing_sd_mult=2.0,
                    entry_time="09:40", exit_time="15:20", sl_pct=35.0, target_pct=55.0, save=False,
                )
                self.assertGreaterEqual(r_sd_ic["metrics"]["total_trades"], 1)
                self.assertIn("SD Strikes (1σ=", r_sd_ic["trades"][0]["notes"])

                # 9b. Podcast Rising-IV Expansion + 0.65Δ Option Buying Filter
                r_iv_buy = run_option_backtest(
                    symbol="BANKNIFTY", mode="intraday", strategy="auto_directional_buy",
                    entry_time="09:30", exit_time="15:20", entry_filter="iv_rising_buy",
                    target_delta=0.65, max_iv_pct=30.0, sl_pct=30.0, target_pct=60.0, save=False,
                )
                self.assertEqual(r_iv_buy["status"], "ok")
                self.assertEqual(r_iv_buy["params"]["entry_filter"], "iv_rising_buy")

        # 10. Dhan 20-Session Daily SD Profile Math & Historical Coverage Proof
        from chain.option_backtesting_engine import compute_daily_sd_profile
        synth_daily = []
        p_d = 60000.0
        for d_i in range(35):
            # Alternating +/- 0.8% daily moves with one big +2.5% shock day
            delta_pct = 0.025 if d_i == 30 else (0.008 if d_i % 2 == 0 else -0.007)
            p_next = p_d * (1.0 + delta_pct)
            synth_daily.append({
                "timestamp": datetime(2026, 10, 1, 9, 15, tzinfo=IST) + timedelta(days=d_i),
                "open": p_d, "high": max(p_d, p_next) * 1.003, "low": min(p_d, p_next) * 0.997,
                "close": p_next, "volume": 5000.0, "open_interest": 100000.0, "contract_symbol": "NSE:BANKNIFTY26DECFUT",
            })
            p_d = p_next
        with patch("chain.option_backtesting_engine._load_raw_bars_with_warmup", return_value=(synth_daily, 0)):
            prof = compute_daily_sd_profile("BANKNIFTY", live_ltp=p_d * 1.018, atm_iv_pct=15.0, dte_days=7.0)
            self.assertTrue(prof["available"])
            self.assertGreater(prof["sd_20d_pct"], 0.5)
            self.assertGreater(prof["sd3_high"], prof["sd2_high"])
            self.assertGreater(prof["sd2_high"], prof["sd1_high"])
            self.assertLess(prof["sd3_low"], prof["sd2_low"])
            self.assertIsNotNone(prof["iv_1d_pts"])
            self.assertIsNotNone(prof["iv_exp_pts"])
            self.assertGreater(prof["history_proof"]["sessions_evaluated"], 5)

        # 10b. Stock & Index Correlation Matrix Math
        from chain.option_backtesting_engine import compute_symbol_correlation_matrix
        def _fake_daily_bars(sym, tf, horizon):
            base = 60000.0 if sym == "BANKNIFTY" else 1000.0
            out = []
            p = base
            for d_i in range(25):
                # HDFCBANK mirrors BANKNIFTY closely; INDUSINDBK moves inverse!
                step_r = (0.012 if d_i % 3 == 0 else (-0.008 if d_i % 3 == 1 else 0.005))
                if sym == "INDUSINDBK":
                    step_r = -step_r
                p = p * (1.0 + step_r)
                out.append({
                    "timestamp": datetime(2026, 11, 1, 9, 15, tzinfo=IST) + timedelta(days=d_i),
                    "open": p, "high": p * 1.002, "low": p * 0.998, "close": p,
                    "volume": 1000.0, "open_interest": 10000.0, "contract_symbol": f"NSE:{sym}26DECFUT",
                })
            return out, 0
        with patch("chain.option_backtesting_engine._load_raw_bars_with_warmup", side_effect=_fake_daily_bars):
            cm = compute_symbol_correlation_matrix(window_long=20, window_short=10)
            self.assertTrue(cm["available"])
            self.assertEqual(cm["symbols"][0], "BANKNIFTY")
            self.assertEqual(cm["matrix_60d"]["BANKNIFTY"]["BANKNIFTY"], 1.0)
            self.assertGreater(cm["matrix_60d"]["BANKNIFTY"]["HDFCBANK"], 0.95)
            self.assertLess(cm["matrix_60d"]["BANKNIFTY"]["INDUSINDBK"], -0.95)
            self.assertGreaterEqual(len(cm["strongest_pairs"]), 5)
            self.assertEqual(len(cm["banknifty_leaders"]), 11)

        # 12. Strategy Playbook + Automated Multi-Strategy Paper Bot Lifecycle (Isolated temp SQLite!)
        from chain.advanced_paper_portfolio import (
            activate_bot_playbook_strategy,
            evaluate_auto_sd1_paper_bot,
            list_bot_playbook_strategies,
            save_bot_playbook_strategy,
            update_auto_sd1_bot_config,
        )
        with tempfile.TemporaryDirectory() as td_bot:
            bot_db = Path(td_bot) / "auto_bot_test.sqlite3"
            # Verify built-in No.1 & No.2 Playbook strategies exist + save a custom No.3 strategy
            pb0 = list_bot_playbook_strategies(db_path=bot_db)
            self.assertGreaterEqual(len(pb0), 2)
            self.assertEqual(pb0[0]["code"], "no1_rising_iv_atm")
            saved_3 = save_bot_playbook_strategy(
                name="No.3 My Custom Steady Trend Buy",
                description="Custom steady low-DD strategy",
                entry_filter="tech_adx_trend",
                est_cagr_pct=28.5,
                max_dd_pct=7.2,
                db_path=bot_db,
            )
            self.assertEqual(len(list_bot_playbook_strategies(db_path=bot_db)), 3)
            self.assertGreater(saved_3["id"], 0)

            # Activate No.2 (±1σ Breakout + KAMA) and test Entry -> KAMA Exit
            activate_bot_playbook_strategy("no2_sd1_breakout_kama", db_path=bot_db)
            update_auto_sd1_bot_config(enabled=True, lots=1, sl_pct=20.0, target_pct=95.0, use_kama_exit=True, db_path=bot_db)
            fake_bars_up = [
                {"timestamp": datetime(2026, 12, 23, 9, 15, tzinfo=IST) + timedelta(minutes=5 * k),
                 "open": 63500 + k * 8, "high": 63510 + k * 8, "low": 63490 + k * 8, "close": 63505 + k * 8,
                 "volume": 1000.0, "open_interest": 100000.0, "contract_symbol": "NSE:BANKNIFTY26DECFUT"}
                for k in range(20)
            ]
            fake_sd = {"available": True, "anchor_close": 62965.0, "sd_20d_pct": 0.88, "sd1_pts": 553.0, "sd1_high": 63518.0, "sd1_low": 62412.0}
            fake_chain = {
                "status": "ok", "symbol": "BANKNIFTY", "expiry": "2026-12-29", "spot": 63660.0, "atm_iv_pct": 14.0, "dte_days": 6,
                "rows": [
                    {"strike": 63200.0, "CE": {"option_symbol": "NSE:BANKNIFTY26DEC63200CE", "ltp": 640.0, "delta": 0.65, "iv_pct": 14.0},
                     "PE": {"option_symbol": "NSE:BANKNIFTY26DEC63200PE", "ltp": 180.0, "delta": -0.35, "iv_pct": 14.0}},
                    {"strike": 63600.0, "CE": {"option_symbol": "NSE:BANKNIFTY26DEC63600CE", "ltp": 420.0, "delta": 0.50, "iv_pct": 14.0},
                     "PE": {"option_symbol": "NSE:BANKNIFTY26DEC63600PE", "ltp": 410.0, "delta": -0.50, "iv_pct": 14.0}},
                ],
            }
            t_in = datetime(2026, 12, 23, 10, 15, tzinfo=IST)
            _ok_sp = lambda cs, ltp, **kw: {"allowed": True, "bid": ltp, "ask": ltp, "ltp": ltp, "mid": ltp, "spread_pts": 0.0, "spread_pct": 0.1, "max_spread_pct": 0.5, "limit_entry_price": ltp, "source": "MOCK", "reason": "ok"}
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_up, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=fake_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.0, 14.0)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio._check_live_bid_ask_spread", side_effect=_ok_sp), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63660.0}}, "MOCK")):
                res_in = evaluate_auto_sd1_paper_bot(now_dt=t_in, db_path=bot_db)
                self.assertEqual(res_in["status"], "ok")
                self.assertIsNotNone(res_in["event"])
                self.assertEqual(res_in["event"]["event_type"], "AUTO_ENTRY")
                self.assertEqual(res_in["event"]["option_type"], "CE")
                self.assertEqual(res_in["bot_stats"]["open_trades"], 1)

            # Now simulate Spot dropping below KAMA -> Auto KAMA Exit fires!
            t_out = datetime(2026, 12, 23, 11, 30, tzinfo=IST)
            fake_bars_dn = fake_bars_up + [
                {"timestamp": datetime(2026, 12, 23, 11, 25, tzinfo=IST),
                 "open": 63500.0, "high": 63510.0, "low": 63180.0, "close": 63200.0,
                 "volume": 2000.0, "open_interest": 100000.0, "contract_symbol": "NSE:BANKNIFTY26DECFUT"}
            ]
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_dn, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=fake_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.0, 14.0)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63200.0}, "NSE:BANKNIFTY26DEC63200CE": {"lp": 580.0}}, "MOCK")):
                res_out = evaluate_auto_sd1_paper_bot(now_dt=t_out, db_path=bot_db)
                self.assertIsNotNone(res_out["event"])
                self.assertEqual(res_out["event"]["event_type"], "AUTO_EXIT_KAMA")
                self.assertEqual(res_out["bot_stats"]["closed_trades"], 1)

            # Now test No.1 Steady Afternoon Rising-IV ATM Buy (11:00, Δ=0.50, IV≤18%, SL25/TG40) on next day!
            activate_bot_playbook_strategy("no1_rising_iv_atm", db_path=bot_db)
            update_auto_sd1_bot_config(enabled=True, db_path=bot_db)
            t_iv_in = datetime(2026, 12, 24, 11, 20, tzinfo=IST)
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_up, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=fake_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.65, 13.35)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio._check_live_bid_ask_spread", side_effect=_ok_sp), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63660.0}}, "MOCK")):
                r_no1_in = evaluate_auto_sd1_paper_bot(now_dt=t_iv_in, db_path=bot_db)
                self.assertIsNotNone(r_no1_in["event"])
                self.assertEqual(r_no1_in["event"]["event_type"], "AUTO_ENTRY")
                self.assertEqual(r_no1_in["event"]["strike"], 63600.0)  # ATM 0.50Δ!

            # Simulate +42% option jump -> Target Hit (+40%) Auto Exit!
            t_iv_out = datetime(2026, 12, 24, 13, 15, tzinfo=IST)
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_up, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=fake_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.80, 13.20)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63950.0}, "NSE:BANKNIFTY26DEC63600CE": {"lp": 600.0}}, "MOCK")):
                r_no1_out = evaluate_auto_sd1_paper_bot(now_dt=t_iv_out, db_path=bot_db)
                self.assertIsNotNone(r_no1_out["event"])
                self.assertEqual(r_no1_out["event"]["event_type"], "AUTO_EXIT_TARGET")
                self.assertEqual(r_no1_out["bot_stats"]["closed_trades"], 2)

            # 13. Capital Ledger (Deposits/Withdrawals) & Exact Excel-Compatible XIRR Math
            from datetime import date as dt_date
            from chain.advanced_paper_portfolio import (
                add_capital_cashflow,
                compute_xirr,
                delete_capital_cashflow,
                export_capital_ledger_csv,
                get_capital_xirr_summary,
            )
            # Known textbook check: -100,000 on Jan 1, +120,000 exactly 365 days later -> exact +20.00% XIRR!
            x_exact = compute_xirr([(dt_date(2026, 1, 1), -100000.0), (dt_date(2027, 1, 1), 120000.0)])
            self.assertAlmostEqual(x_exact, 20.0, places=1)

            # Multi-deposit ledger test (Jan 1 +2L, Apr 1 +1L, Jul 1 +2L, total P&L +1.10L on Dec 31 -> ~31% XIRR!)
            e1 = add_capital_cashflow(tx_type="DEPOSIT", amount_inr=200000, tx_date="2026-01-01", notes="Initial", db_path=bot_db)
            add_capital_cashflow(tx_type="DEPOSIT", amount_inr=100000, tx_date="2026-04-01", notes="Topup 1", db_path=bot_db)
            add_capital_cashflow(tx_type="DEPOSIT", amount_inr=200000, tx_date="2026-07-01", notes="Topup 2", db_path=bot_db)
            cx = get_capital_xirr_summary(total_pnl_inr=110000.0, today_date=dt_date(2026, 12, 31), db_path=bot_db)
            self.assertEqual(cx["net_invested_inr"], 500000.0)
            self.assertEqual(cx["current_equity_inr"], 610000.0)
            self.assertEqual(cx["simple_return_pct"], 22.0)
            self.assertIsNotNone(cx["xirr_pct"])
            self.assertGreater(cx["xirr_pct"], 28.0)
            self.assertLess(cx["xirr_pct"], 34.0)
            csv_cf = export_capital_ledger_csv(db_path=bot_db)
            self.assertIn("Signed_Cashflow_For_Excel_XIRR", csv_cf)
            self.assertTrue(delete_capital_cashflow(e1["id"], db_path=bot_db))

            # 14. Telegram Mobile Alert Notifier (Mocked HTTP — zero real network calls!) & 30-Day AWS Prune
            from chain.telegram_notifier import (
                get_telegram_config,
                send_telegram_alert,
                update_telegram_config,
            )
            from chain.advanced_paper_portfolio import prune_old_paper_snapshots

            tg_cfg = update_telegram_config(enabled=True, bot_token="123456789:TEST_TOKEN_ABCD", chat_id="987654321", db_path=bot_db)
            self.assertTrue(tg_cfg["enabled"])
            self.assertTrue(tg_cfg["has_token"])
            self.assertNotIn("TEST_TOKEN_ABCD", tg_cfg["bot_token_masked"])
            class _FakeResp:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self): return b'{"ok": true}'
            with patch("urllib.request.urlopen", return_value=_FakeResp()):
                tg_res = send_telegram_alert("Test Entry", "BUY BANKNIFTY 63000 CE", db_path=bot_db)
                self.assertTrue(tg_res["sent"])
                self.assertEqual(get_telegram_config(db_path=bot_db)["last_status"], "OK")
            self.assertGreaterEqual(prune_old_paper_snapshots(retain_days=30, db_path=bot_db), 0)

            # 15. Hard ₹50,000 Trade Capital Cap & Strict 1-Lot Lock (blocks ₹1,750 × 30 = ₹52,500!)
            update_auto_sd1_bot_config(enabled=True, lots=1, max_trade_capital_inr=50000.0, reset_today_lock=True, db_path=bot_db)
            expensive_chain = {
                "status": "ok", "symbol": "BANKNIFTY", "expiry": "2027-01-25", "spot": 63660.0, "atm_iv_pct": 14.0, "dte_days": 28,
                "rows": [
                    {"strike": 63600.0, "CE": {"option_symbol": "NSE:BANKNIFTY27JAN63600CE", "ltp": 1750.0, "delta": 0.50, "iv_pct": 14.0},
                     "PE": {"option_symbol": "NSE:BANKNIFTY27JAN63600PE", "ltp": 1700.0, "delta": -0.50, "iv_pct": 14.0}},
                ],
            }
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_up, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=expensive_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.70, 13.30)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio._check_live_bid_ask_spread", side_effect=_ok_sp), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63660.0}}, "MOCK")), \
                 patch("urllib.request.urlopen", return_value=_FakeResp()):
                r_blk = evaluate_auto_sd1_paper_bot(now_dt=datetime(2026, 12, 25, 11, 30, tzinfo=IST), db_path=bot_db)
                self.assertIsNone(r_blk["event"])
                self.assertIn("BLOCKED", r_blk["bot_status"])
                self.assertIn("50,000", r_blk["status_detail"])

            # 16. Live Bid–Ask Spread ≤ 0.5% Guard + Best-Ask Limit Price
            from chain.advanced_paper_portfolio import _check_live_bid_ask_spread
            sp_wide = _check_live_bid_ask_spread(
                "NSE:BANKNIFTY27JAN63600CE", 402.0, max_spread_pct=0.5,
                live_quote_override={"bid": 400.0, "ask": 404.0, "lp": 402.0, "source": "MOCK"},
            )
            self.assertFalse(sp_wide["allowed"])
            self.assertGreater(sp_wide["spread_pct"], 0.5)

            sp_tight = _check_live_bid_ask_spread(
                "NSE:BANKNIFTY27JAN63600CE", 418.8, max_spread_pct=0.5,
                live_quote_override={"bid": 418.2, "ask": 419.5, "lp": 418.8, "source": "MOCK"},
            )
            self.assertTrue(sp_tight["allowed"])
            self.assertLessEqual(sp_tight["spread_pct"], 0.5)
            self.assertEqual(sp_tight["limit_entry_price"], 419.5)

            # Verify bot skips wide spread (>0.5%) AND enters at Best Ask (₹422.40) when tight (≤0.5%)!
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_up, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=fake_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.70, 13.30)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63660.0}}, "MOCK")), \
                 patch("chain.advanced_paper_portfolio._check_live_bid_ask_spread", return_value=sp_wide), \
                 patch("urllib.request.urlopen", return_value=_FakeResp()):
                r_sp_blk = evaluate_auto_sd1_paper_bot(now_dt=datetime(2026, 12, 28, 11, 30, tzinfo=IST), db_path=bot_db)
                self.assertIsNone(r_sp_blk["event"])
                self.assertIn("SKIPPED (SPREAD", r_sp_blk["bot_status"])

            sp_tight_422 = _check_live_bid_ask_spread(
                "NSE:BANKNIFTY26DEC63600CE", 420.0, max_spread_pct=0.5,
                live_quote_override={"bid": 421.0, "ask": 422.4, "lp": 420.0, "source": "MOCK"},
            )
            with patch("chain.backtesting_engine._load_raw_bars_with_warmup", return_value=(fake_bars_up, 0)), \
                 patch("chain.option_backtesting_engine.compute_daily_sd_profile", return_value=fake_sd), \
                 patch("chain.advanced_strategy_engine.get_option_chain_payload", return_value=fake_chain), \
                 patch("chain.advanced_paper_portfolio._fetch_live_option_chain_60s", return_value=(None, "DB_SNAPSHOT")), \
                 patch("chain.advanced_paper_portfolio._compute_live_30m_iv_change", return_value=(0.70, 13.30)), \
                 patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30}), \
                 patch("chain.advanced_paper_portfolio.fetch_live_quotes_readonly", return_value=({"NSE:BANKNIFTY26DECFUT": {"lp": 63660.0}}, "MOCK")), \
                 patch("chain.advanced_paper_portfolio._check_live_bid_ask_spread", return_value=sp_tight_422), \
                 patch("urllib.request.urlopen", return_value=_FakeResp()):
                r_sp_ok = evaluate_auto_sd1_paper_bot(now_dt=datetime(2026, 12, 28, 11, 35, tzinfo=IST), db_path=bot_db)
                self.assertIsNotNone(r_sp_ok["event"])
                self.assertEqual(r_sp_ok["event"]["entry_price"], 422.4)
                self.assertEqual(r_sp_ok["event"]["best_ask"], 422.4)
                self.assertLessEqual(r_sp_ok["event"]["spread_pct"], 0.5)

            # 17. RL Adaptive Brain Actionable + Hourly Digest + Best-Timeframe (5m/15m/1h/1d) Telegram Alerts
            from chain.rl_telegram_alerts import dispatch_rl_brain_telegram_alerts, extract_best_timeframe_setups
            fake_rl_board = {
                "status": "ok",
                "timeframe": "1h",
                "data_freshness": {"futures_completed_candle": "2026-12-28 13:15 IST"},
                "next_close": {"next_close_ist": "2026-12-28 14:15 IST"},
                "rows": [
                    {
                        "status": "ok", "symbol": "HDFCBANK", "target_signal": "LONG",
                        "reference_price": 857.15, "live_price": 858.0, "suggested_stop_loss": 853.13,
                        "confidence_pct": 64.5, "mtm_pnl_pct": 0.45,
                        "next_action": {"urgency": "action", "code": "ENTER_LONG", "label": "ENTER LONG"},
                        "adaptive": {"expected_ev_pct": 0.145, "top_drivers": ["Close vs EMA50 % (+0.19)", "Futures Long Unwinding (+0.14)"]},
                        "indicators": {"fut_buildup": "Long Buildup"},
                    },
                    {
                        "status": "ok", "symbol": "BANKNIFTY", "target_signal": "FLAT",
                        "reference_price": 63035.8, "live_price": 63040.0, "suggested_stop_loss": None,
                        "confidence_pct": 51.0, "mtm_pnl_pct": 0.0,
                        "next_action": {"urgency": "hold", "code": "STAY_FLAT", "label": "STAY FLAT"},
                        "adaptive": {"expected_ev_pct": 0.0, "top_drivers": []},
                        "indicators": {"fut_buildup": "Neutral"},
                    },
                ],
                "accuracy": {"daily": [{"date": "2026-12-28", "hits": 5, "active_trades": 7, "hit_rate_pct": 71.4, "net_pct": 1.81, "portfolio_net_pct": 0.45}]},
                "brain": {
                    "group_weights_pct": {"Technicals (Learned)": 62.9, "Futures Positioning": 26.5, "Options Flow": 6.3, "PPO Specialists": 3.8},
                    "timeframe_matrix": {
                        "symbols": [
                            {
                                "symbol": "HDFCBANK", "best_timeframe": "1h",
                                "timeframes": {"1h": {"latest_dir": "LONG", "hit_rate_pct": 58.2, "profit_factor": 1.38, "net_pct": 3.4, "move_to_cost_ratio": 3.2, "latest_prob_up_pct": 76.0, "score": 4.1}},
                            },
                            {
                                "symbol": "WEAKBANK", "best_timeframe": "5m",
                                "timeframes": {"5m": {"latest_dir": "LONG", "hit_rate_pct": 38.0, "profit_factor": 0.85, "net_pct": -2.1, "move_to_cost_ratio": 0.9, "latest_prob_up_pct": 60.0, "score": -2.0}},
                            },
                        ]
                    },
                },
            }
            picks = extract_best_timeframe_setups(fake_rl_board)
            self.assertEqual(len(picks), 1)
            self.assertEqual(picks[0]["symbol"], "HDFCBANK")
            rl_state_file = Path(td_bot) / "rl_tg_state.json"
            with patch("urllib.request.urlopen", return_value=_FakeResp()):
                d1 = dispatch_rl_brain_telegram_alerts(fake_rl_board, state_path=rl_state_file, db_path=bot_db)
                self.assertTrue(d1["action_sent"])
                self.assertTrue(d1["summary_sent"])
                self.assertEqual(d1["best_tf_count"], 1)
                # Second run on same candle must be deduplicated (zero spam!)
                d2 = dispatch_rl_brain_telegram_alerts(fake_rl_board, state_path=rl_state_file, db_path=bot_db)
                self.assertFalse(d2["action_sent"])
                self.assertFalse(d2["summary_sent"])

            # 18. Hard 1.5xATR Stop-Loss enforcement in v2_paper_trader (prevents holding breached losers!)
            from rl_prediction.options_aware.v2_paper_trader import _evaluate_bar_decision, determine_next_action
            sl_act = determine_next_action("LONG", "FLAT", sl_triggered=True)
            self.assertEqual(sl_act["code"], "EXIT_LONG")
            self.assertEqual(sl_act["urgency"], "action")
            self.assertIn("SL EXIT LONG", sl_act["label"])

            class _DummyRun:
                run_id = "test_sl_run"
            fake_bar_ctx = {
                "symbol": "HDFCBANK", "contract_symbol": "NSE:HDFCBANK26DECFUT",
                "active_expiry_date": "2026-12-29", "rollover_info": {}, "timeframe": "1h",
                "candle_time": datetime(2026, 12, 29, 11, 15, tzinfo=IST),
                "reference_price": 849.0, "live_price": 847.75,
                "live_price_time": datetime(2026, 12, 29, 12, 20, tzinfo=IST),
                "detected_regime": "CHOPPY", "atr_14": 5.2, "atr_pct": 0.61,
                "indicators": {"rsi_14": 35.0, "supertrend_dir": -1, "ema9_dist_pct": -0.5, "ema_trend_dist_pct": -0.6, "ema_50_dist_pct": -1.2, "atr_pct": 0.61, "fut_buildup": "Short Buildup"},
            }
            fake_long_res = {"direction": "LONG", "run": _DummyRun(), "run_id": "test_sl_run", "probabilities": {"flat": 10.0, "long": 90.0, "short": 0.0}}
            fake_short_res = {"direction": "FLAT", "run": _DummyRun(), "run_id": "test_sl_run", "probabilities": {"flat": 90.0, "long": 0.0, "short": 10.0}}
            with patch("rl_prediction.options_aware.v2_paper_trader._infer_single_mode", side_effect=[fake_long_res, fake_short_res]):
                ev_sl = _evaluate_bar_decision(
                    fake_bar_ctx,
                    market_regime="UPTREND",
                    regime_policy="uptrend",
                    choppy_engine="specialists",
                    session_mode="nse_hybrid",
                    prev_state={"position": "LONG", "entry_price": 861.4, "entry_time": "2026-12-23T03:45:00+00:00"},
                )
            self.assertEqual(ev_sl["target_signal"], "FLAT")
            self.assertTrue(ev_sl["sl_triggered"])
            self.assertEqual(ev_sl["triggered_sl_price"], 853.6)
            self.assertIn("SL EXIT LONG", ev_sl["next_action"]["label"])
            self.assertIn("HARD SL HIT", ev_sl["decision_reason"])

            # 19. Hard Stale-Candle Safety Guard (blocks fake ENTER alarm on 26-day-old rollover bars!)
            stale_bar_ctx = dict(fake_bar_ctx)
            stale_bar_ctx["candle_time"] = datetime(2026, 12, 4, 15, 15, tzinfo=IST)
            stale_bar_ctx["contract_symbol"] = "NSE:BANKNIFTY27JANFUT"
            with patch("rl_prediction.options_aware.v2_paper_trader._infer_single_mode", side_effect=[fake_long_res, fake_short_res]):
                ev_stale = _evaluate_bar_decision(
                    stale_bar_ctx,
                    market_regime="UPTREND",
                    regime_policy="uptrend",
                    choppy_engine="specialists",
                    session_mode="nse_hybrid",
                    prev_state={"position": "FLAT", "entry_price": None, "entry_time": None},
                    check_stale_age=True,
                )
            self.assertEqual(ev_stale["target_signal"], "FLAT")
            self.assertTrue(ev_stale["stale_blocked"])
            self.assertIn("STALE CANDLE BLOCKED", ev_stale["decision_reason"])

        # 11. Dedicated page HTTP 200 check (including SD controls & tooltips!)
        client = Client()
        with patch("chain.option_backtesting_views.get_backtest_storage_info", return_value={"pg_ready": False, "runs_count": 0, "trades_count": 0}):
            resp2 = client.get("/option-backtesting/")
            self.assertEqual(resp2.status_code, 200)
            self.assertIn(b"Dedicated Option Strategy Backtesting", resp2.content)
            self.assertIn(b"Dynamic SD Multipliers", resp2.content)
