"""Unit tests for Advanced Indicators, Strategy Presets, Multi-Scenario Backtesting & Data Centre."""

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
from unittest.mock import patch
from zoneinfo import ZoneInfo

from django.test import Client, SimpleTestCase

from chain.backtesting_engine import BACKTEST_CATALOG, run_multi_scenario_backtest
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
            with patch("chain.backtesting_engine._load_futures_bars", return_value=enriched):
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
