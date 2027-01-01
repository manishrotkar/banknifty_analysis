"""Tests verifying 100% isolation of `nifty_suite` (`nifty` DB), analytics, and all `/nifty/` pages & APIs."""

from __future__ import annotations

import unittest
from datetime import date, datetime
from zoneinfo import ZoneInfo

from django.test import Client

from isoquant_django.db_routers import NiftySuiteRouter
from nifty_suite.models import (
    NiftyAggregateCandle,
    NiftyCandle1m,
    NiftyInstrument,
    NiftyOptionChainSummary,
    NiftyOptionSnapshot,
)
from nifty_suite.services.collector import solve_iv_and_greeks
from nifty_suite.services.indicators import classify_vix_regime, compute_indicator_pack

IST = ZoneInfo("Asia/Kolkata")


class NiftyIsolationAndSuiteTests(unittest.TestCase):

    def setUp(self):
        self.client = Client()

    def test_router_enforces_strict_nifty_db_isolation(self):
        router = NiftySuiteRouter()
        self.assertEqual(router.db_for_read(NiftyInstrument), "nifty")
        self.assertEqual(router.db_for_write(NiftyCandle1m), "nifty")
        self.assertEqual(router.db_for_read(NiftyAggregateCandle), "nifty")
        self.assertEqual(router.db_for_write(NiftyOptionSnapshot), "nifty")
        self.assertEqual(router.db_for_read(NiftyOptionChainSummary), "nifty")
        self.assertTrue(router.allow_migrate("nifty", "nifty_suite"))
        self.assertFalse(router.allow_migrate("default", "nifty_suite"))
        self.assertFalse(router.allow_migrate("prediction", "nifty_suite"))
        self.assertFalse(router.allow_migrate("nifty", "chain"))
        self.assertFalse(router.allow_migrate("nifty", "prediction_store"))
        self.assertFalse(router.allow_migrate("nifty", "rl_prediction"))

    def test_vix_regime_and_bs_greeks(self):
        self.assertEqual(classify_vix_regime(11.2)["label"], "LOW VOL / CALM")
        self.assertEqual(classify_vix_regime(13.4)["label"], "NORMAL")
        self.assertEqual(classify_vix_regime(18.5)["label"], "ELEVATED")
        self.assertEqual(classify_vix_regime(24.0)["label"], "HIGH FEAR")

        g = solve_iv_and_greeks(
            spot=25100.0,
            strike=25100.0,
            expiry_date=date(2027, 1, 5),
            ltp=175.0,
            opt_type="CE",
            now_ist=datetime(2026, 12, 30, 12, 0, tzinfo=IST),
        )
        self.assertIsNotNone(g["iv"])
        self.assertTrue(5.0 < g["iv"] < 40.0)
        self.assertTrue(0.40 < g["delta"] < 0.65)
        self.assertLess(g["theta"], 0)
        self.assertGreater(g["vega"], 0)

    def test_indicator_pack_computes_all_fields(self):
        bars = [
            {
                "time_ist": f"2026-12-30 {9 + i // 60:02d}:{i % 60:02d} IST",
                "open": 25000 + i * 2,
                "high": 25008 + i * 2,
                "low": 24995 + i * 2,
                "close": 25002 + i * 2,
                "volume": 1000,
                "oi": 100000,
            }
            for i in range(70)
        ]
        pack = compute_indicator_pack(bars)
        latest = pack["latest"]
        self.assertIsNotNone(latest["ema9"])
        self.assertIsNotNone(latest["ema50"])
        self.assertIsNotNone(latest["rsi14"])
        self.assertIsNotNone(latest["adx14"])
        self.assertIsNotNone(latest["supertrend"])
        self.assertIn("trend_bias", latest)

    def test_all_nifty_pages_and_apis_return_200(self):
        pages = [
            "/nifty/",
            "/nifty/futures/",
            "/nifty/options/",
            "/nifty/indicators/",
            "/nifty/strategy/",
            "/nifty/backtesting/",
            "/nifty/option-backtesting/",
            "/nifty/paper-trading/",
            "/nifty/data-centre/",
            "/nifty/rl-agent/",
            "/nifty/rl-prediction/",
        ]
        for url in pages:
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, f"Failed on {url}")

        ov = self.client.get("/nifty/api/overview/").json()
        self.assertEqual(ov["status"], "ok")
        self.assertEqual(ov["database"], "nifty")
        self.assertTrue(ov["spot"]["available"])
        self.assertTrue(ov["india_vix"]["available"])

        cd = self.client.get("/nifty/api/candles/?role=FUT_CURRENT&tf=15m&limit=50").json()
        self.assertEqual(cd["status"], "ok")
        self.assertGreater(cd["count"], 10)

        op = self.client.get("/nifty/api/options/").json()
        self.assertEqual(op["status"], "ok")
        self.assertTrue(op["available"])
        self.assertGreater(len(op["rows"]), 10)

        ind = self.client.get("/nifty/api/indicators/?role=FUT_CURRENT&tf=15m").json()
        self.assertEqual(ind["status"], "ok")
        self.assertIn("rsi14", ind["latest"])

        dc = self.client.get("/nifty/api/data-centre/").json()
        self.assertEqual(dc["status"], "ok")
        self.assertEqual(dc["database_name"], "nifty")

        csv_resp = self.client.get("/nifty/api/export.csv?role=FUT_CURRENT&tf=15m&limit=10")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("NSE:NIFTY", csv_resp.content.decode("utf-8"))

    def test_phase2_strategy_payoff_paper_and_backtest_apis(self):
        import json
        from nifty_suite.models import NiftyBacktestRun, NiftyPaperPosition

        # 1. Strategy analytics & live payoff calculation
        an = self.client.get("/nifty/api/strategy/analytics/").json()
        self.assertEqual(an["status"], "ok")
        self.assertTrue(an["available"])
        self.assertGreater(len(an["presets"]), 4)

        preset = an["presets"][0]
        pay = self.client.post(
            "/nifty/api/strategy/payoff/",
            data=json.dumps({
                "legs": preset["legs"],
                "spot": an["summary"]["spot"],
                "expiry_date": an["selected_expiry"],
                "lot_size": an["lot_size"],
            }),
            content_type="application/json",
        ).json()
        self.assertEqual(pay["status"], "ok")
        self.assertEqual(len(pay["curve"]), 81)
        self.assertIn("delta", pay["greeks"])

        # 2. Paper Portfolio open -> portfolio -> close -> delete (zero pollution left behind)
        opened = self.client.post(
            "/nifty/api/paper/open/",
            data=json.dumps({
                "strategy_name": "UnitTest NIFTY Paper",
                "legs": [preset["legs"][0]],
            }),
            content_type="application/json",
        ).json()
        self.assertEqual(opened["status"], "ok")
        pid = opened["created_ids"][0]
        try:
            port = self.client.get("/nifty/api/paper/portfolio/").json()
            self.assertTrue(port["paper_only"])
            self.assertTrue(any(p["id"] == pid for p in port["open_positions"]))
            closed = self.client.post(
                "/nifty/api/paper/close/",
                data=json.dumps({"id": pid, "exit_price": preset["legs"][0]["premium"] + 5}),
                content_type="application/json",
            ).json()
            self.assertEqual(closed["status"], "ok")
            self.assertGreater(closed["realized_pnl"], 0)
        finally:
            NiftyPaperPosition.objects.using("nifty").filter(id=pid).delete()

        # 3. Technical & Option Backtesters + Optimizer (clean up test run rows)
        bt_tech = self.client.post(
            "/nifty/api/backtest/technical/run/",
            data=json.dumps({"strategy": "strategy_no1_trend", "timeframe": "15m", "lots": 1}),
            content_type="application/json",
        ).json()
        self.assertEqual(bt_tech["status"], "ok")
        self.assertIn("metrics", bt_tech)
        if bt_tech.get("run_id"):
            NiftyBacktestRun.objects.using("nifty").filter(id=bt_tech["run_id"]).delete()

        bt_opt = self.client.post(
            "/nifty/api/backtest/option/run/",
            data=json.dumps({"strategy": "strategy_no1_atm_buyer", "expiry_cycle": "WEEKLY", "timeframe": "5m"}),
            content_type="application/json",
        ).json()
        self.assertEqual(bt_opt["status"], "ok")
        self.assertIn("metrics", bt_opt)
        if bt_opt.get("run_id"):
            NiftyBacktestRun.objects.using("nifty").filter(id=bt_opt["run_id"]).delete()

        opt_res = self.client.post(
            "/nifty/api/backtest/option/optimize/",
            data=json.dumps({"strategy": "strategy_no1_atm_buyer", "expiry_cycle": "WEEKLY", "timeframe": "15m"}),
            content_type="application/json",
        ).json()
        self.assertEqual(opt_res["status"], "ok")
        self.assertGreater(len(opt_res["top_configs"]), 0)

        tech_opt = self.client.post(
            "/nifty/api/backtest/technical/optimize/",
            data=json.dumps({"role": "FUT_CURRENT", "capital": 200000, "lots": 1}),
            content_type="application/json",
        ).json()
        self.assertEqual(tech_opt["status"], "ok")
        self.assertGreater(len(tech_opt["top_configs"]), 0)
        self.assertLessEqual(tech_opt["top_configs"][0]["max_drawdown_pct"], 8.0)

    def test_phase3_rl_agent_prediction_paper_board_and_nifty_no1(self):
        ag = self.client.get("/nifty/api/rl-agent/?tf=15m").json()
        self.assertEqual(ag["status"], "ok")
        self.assertIn("weights", ag)
        self.assertAlmostEqual(
            sum(ag["weights"].values()),
            100.0,
            delta=0.3,
        )
        self.assertTrue(ag["strategy_no1"]["available"])
        self.assertIn("NIFTY No.1", ag["strategy_no1"]["spec"]["name"])

        rp = self.client.get("/nifty/api/rl-prediction/status/?tf=1h").json()
        self.assertEqual(rp["status"], "ok")
        self.assertIn("prediction", rp)

        pb = self.client.get("/nifty/api/paper-trading/board/?tf=1h").json()
        self.assertEqual(pb["status"], "ok")
        self.assertTrue(pb["paper_only"])
        self.assertFalse(pb["stale_blocked"])
        self.assertGreater(len(pb["mtf_matrix"]), 0)
