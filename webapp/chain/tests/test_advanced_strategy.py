"""Unit tests for the isolated Advanced Option Strategy Suite."""

import json
import math
import unittest
from unittest.mock import patch

from django.test import Client

from chain.advanced_strategy_engine import (
    RISK_FREE_RATE,
    _classify_option_buildup,
    _compute_max_pain,
    bs_price_and_greeks,
    evaluate_strategy_payoff,
)


class AdvancedStrategyMathTests(unittest.TestCase):

    def test_black_scholes_put_call_parity_and_greeks(self):
        s, k, t, iv = 60000.0, 60000.0, 15.0 / 365.0, 0.16
        ce = bs_price_and_greeks(s, k, t, iv, "CE")
        pe = bs_price_and_greeks(s, k, t, iv, "PE")
        parity_rhs = s - k * math.exp(-RISK_FREE_RATE * t)
        self.assertAlmostEqual(ce["price"] - pe["price"], parity_rhs, places=4)
        self.assertGreater(ce["delta"], 0.45)
        self.assertLess(ce["delta"], 0.65)
        self.assertAlmostEqual(ce["delta"] - pe["delta"], 1.0, places=6)
        self.assertGreater(ce["gamma"], 0.0)
        self.assertGreater(ce["vega"], 0.0)
        self.assertLess(ce["theta"], 0.0)

    def test_iron_condor_defined_risk_breakevens_and_pop(self):
        legs = [
            {"side": "SELL", "option_type": "CE", "strike": 60500, "lots": 1, "price": 220.0, "iv": 16.0},
            {"side": "BUY", "option_type": "CE", "strike": 61000, "lots": 1, "price": 90.0, "iv": 16.0},
            {"side": "SELL", "option_type": "PE", "strike": 59500, "lots": 1, "price": 210.0, "iv": 16.0},
            {"side": "BUY", "option_type": "PE", "strike": 59000, "lots": 1, "price": 80.0, "iv": 16.0},
        ]
        res = evaluate_strategy_payoff(legs, spot=60000.0, lot_size=30, dte_days=10.0, atm_iv=16.0)
        m = res["metrics"]
        self.assertFalse(m["unlimited_loss"])
        self.assertFalse(m["unlimited_profit"])
        # Net credit = (220 - 90 + 210 - 80) * 30 = 260 * 30 = 7800
        self.assertAlmostEqual(m["net_premium"], 7800.0, places=1)
        self.assertAlmostEqual(m["max_profit"], 7800.0, places=0)
        # Max loss = (500 - 260) * 30 = -7200
        self.assertAlmostEqual(m["max_loss"], -7200.0, places=0)
        self.assertEqual(len(m["breakevens"]), 2)
        self.assertGreater(m["pop_pct"], 20.0)
        self.assertLess(m["pop_pct"], 95.0)
        self.assertGreater(m["net_theta"], 0.0)  # net seller collects positive theta

    def test_long_call_unlimited_profit_and_what_if_sliders(self):
        legs = [{"side": "BUY", "option_type": "CE", "strike": 60000, "lots": 1, "price": 400.0, "iv": 16.0}]
        base = evaluate_strategy_payoff(legs, spot=60000.0, lot_size=30, dte_days=10.0, atm_iv=16.0)
        up = evaluate_strategy_payoff(legs, spot=60000.0, lot_size=30, dte_days=10.0, atm_iv=16.0, spot_shift_pct=3.0)
        self.assertEqual(base["metrics"]["max_profit"], "Unlimited")
        self.assertAlmostEqual(base["metrics"]["max_loss"], -12000.0, places=0)
        self.assertGreater(up["metrics"]["sim_pnl"], base["metrics"]["sim_pnl"])

    def test_max_pain_and_buildup(self):
        rows = {
            59500.0: {"CE": {"oi": 1000}, "PE": {"oi": 8000}},
            60000.0: {"CE": {"oi": 9000}, "PE": {"oi": 9000}},
            60500.0: {"CE": {"oi": 8000}, "PE": {"oi": 1000}},
        }
        self.assertEqual(_compute_max_pain(rows), 60000.0)
        self.assertEqual(_classify_option_buildup(5.0, 100), "Long Buildup")
        self.assertEqual(_classify_option_buildup(-5.0, 100), "Short Buildup")
        self.assertEqual(_classify_option_buildup(5.0, -100), "Short Covering")
        self.assertEqual(_classify_option_buildup(-5.0, -100), "Long Unwinding")


class AdvancedStrategyHttpTests(unittest.TestCase):

    def test_dashboard_and_payoff_api(self):
        client = Client()
        with patch("chain.advanced_strategy_views.get_lot_sizes", return_value={"BANKNIFTY": 30}):
            resp = client.get("/advanced-strategy/")
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Advanced Option Strategy", resp.content)
            self.assertIn(b"NO LIVE BROKER ORDERS", resp.content)

        payoff_resp = client.post(
            "/advanced-strategy/api/payoff/",
            data=json.dumps({
                "spot": 60000,
                "lot_size": 30,
                "dte_days": 10,
                "atm_iv": 16,
                "legs": [
                    {"side": "BUY", "option_type": "CE", "strike": 60000, "lots": 1, "price": 400},
                    {"side": "SELL", "option_type": "CE", "strike": 60500, "lots": 1, "price": 180},
                ],
            }),
            content_type="application/json",
        )
        self.assertEqual(payoff_resp.status_code, 200)
        data = payoff_resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertFalse(data["metrics"]["unlimited_loss"])
        self.assertAlmostEqual(data["metrics"]["max_loss"], -6600.0, places=0)

    def test_readonly_analysis_apis_return_ok(self):
        client = Client()
        endpoints = [
            ("/advanced-strategy/api/chain/?symbol=BANKNIFTY", "chain.advanced_strategy_views.get_option_chain_payload", {"status": "ok", "symbol": "BANKNIFTY", "rows": []}),
            ("/advanced-strategy/api/wizard/?symbol=BANKNIFTY&view=neutral", "chain.advanced_strategy_views.run_strategy_wizard", {"status": "ok", "strategies": []}),
            ("/advanced-strategy/api/expiry-trades/?symbol=BANKNIFTY", "chain.advanced_strategy_views.get_expiry_trades_payload", {"status": "ok", "trades": []}),
            ("/advanced-strategy/api/oi-charts/?symbol=BANKNIFTY", "chain.advanced_strategy_views.get_oi_charts_payload", {"status": "ok", "strike_bars": []}),
            ("/advanced-strategy/api/multistrike-oi/?symbol=BANKNIFTY", "chain.advanced_strategy_views.get_multistrike_oi_payload", {"status": "ok", "series": {}}),
            ("/advanced-strategy/api/straddle-strangle/?symbol=BANKNIFTY", "chain.advanced_strategy_views.get_straddle_strangle_payload", {"status": "ok", "curves": {}}),
            ("/advanced-strategy/api/stocks-overview/", "chain.advanced_strategy_views.get_stocks_overview_payload", {"status": "ok", "rows": []}),
            ("/advanced-strategy/api/screener/?symbol=ALL", "chain.advanced_strategy_views.run_options_screener", {"status": "ok", "count": 0, "rows": []}),
            ("/advanced-strategy/api/technical-signals/?timeframe=1h", "chain.advanced_strategy_views.get_technical_signals_payload", {"status": "ok", "rows": []}),
        ]
        for url, target, mock_val in endpoints:
            with patch(target, return_value=mock_val):
                resp = client.get(url)
                self.assertEqual(resp.status_code, 200, msg=f"Failed URL: {url}")
                self.assertEqual(resp.json()["status"], "ok")


class AdvancedPaperPortfolioTests(unittest.TestCase):

    def test_multi_segment_pnl_1515_equity_sqoff_and_fno_carry(self):
        from datetime import datetime
        from pathlib import Path
        import tempfile
        from zoneinfo import ZoneInfo
        from chain.advanced_paper_portfolio import (
            add_paper_position,
            export_pnl_snapshots_csv,
            export_positions_csv,
            refresh_and_evaluate_portfolio,
            update_portfolio_settings,
        )

        ist = ZoneInfo("Asia/Kolkata")
        t_open = datetime(2026, 12, 18, 10, 0, tzinfo=ist)
        t_1516 = datetime(2026, 12, 18, 15, 16, tzinfo=ist)

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test_paper.sqlite3"
            with patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"BANKNIFTY": 30, "HDFCBANK": 650, "SBIN": 750}):
                p_eq_intra = add_paper_position(
                    segment="EQUITY", underlying="HDFCBANK", side="BUY", lots=10,
                    product="INTRADAY", entry_price=900.0, now_dt=t_open, db_path=db,
                )
                p_eq_carry = add_paper_position(
                    segment="EQUITY", underlying="SBIN", side="BUY", lots=10,
                    product="CARRY", entry_price=1100.0, now_dt=t_open, db_path=db,
                )
                p_fut = add_paper_position(
                    segment="FUTURE", underlying="BANKNIFTY", side="BUY", lots=1,
                    contract_symbol="NSE:BANKNIFTY26DECFUT", expiry_date="2026-12-29",
                    entry_price=63500.0, now_dt=t_open, db_path=db,
                )
                p_opt = add_paper_position(
                    segment="OPTION", underlying="BANKNIFTY", side="SELL", lots=1,
                    contract_symbol="NSE:BANKNIFTY26DEC64000CE", strike=64000, option_type="CE",
                    expiry_date="2026-12-29", entry_price=250.0, now_dt=t_open, db_path=db,
                )

                quotes = {
                    "NSE:HDFCBANK-EQ": {"lp": 918.0, "prev_close": 900.0, "chp": 2.0},
                    "NSE:SBIN-EQ": {"lp": 1122.0, "prev_close": 1100.0, "chp": 2.0},
                    "NSE:BANKNIFTY26DECFUT": {"lp": 63700.0, "prev_close": 63500.0, "chp": 0.31},
                    "NSE:BANKNIFTY26DEC64000CE": {"lp": 200.0, "prev_close": 250.0, "chp": -20.0},
                }

                # At 15:16 IST: ONLY Equity INTRADAY auto squares off; Equity CARRY, FUTURE, OPTION stay OPEN!
                res = refresh_and_evaluate_portfolio(
                    quotes_override=quotes, record_snapshot=True, force_snapshot=True, now_dt=t_1516, db_path=db,
                )
                by_id = {r["id"]: r for r in res["positions"]}
                self.assertEqual(by_id[p_eq_intra["id"]]["status"], "AUTO_SQOFF_1515")
                self.assertEqual(by_id[p_eq_carry["id"]]["status"], "OPEN")
                self.assertEqual(by_id[p_fut["id"]]["status"], "OPEN")
                self.assertEqual(by_id[p_opt["id"]]["status"], "OPEN")

                # Separate P&L checks:
                # Equity: HDFCBANK (+180) + SBIN (+220) = +400
                # Future: +200 * 30 = +6000
                # Option: SELL 250 -> 200 = +50 * 30 = +1500
                self.assertAlmostEqual(res["summary"]["EQUITY"]["total_pnl_inr"], 400.0, places=2)
                self.assertAlmostEqual(res["summary"]["FUTURE"]["total_pnl_inr"], 6000.0, places=2)
                self.assertAlmostEqual(res["summary"]["OPTION"]["total_pnl_inr"], 1500.0, places=2)
                self.assertAlmostEqual(res["summary"]["TOTAL"]["total_pnl_inr"], 7900.0, places=2)
                self.assertEqual(len(res["pnl_history"]), 1)

                # Test Combined SL trigger closes remaining open positions
                update_portfolio_settings(sl_target_mode="COMBINED", combined_sl_inr=1000.0, combined_scope="ALL", db_path=db)
                loss_quotes = {
                    "NSE:SBIN-EQ": {"lp": 1080.0, "prev_close": 1100.0, "chp": -1.82},
                    "NSE:BANKNIFTY26DECFUT": {"lp": 63400.0, "prev_close": 63500.0, "chp": -0.16},
                    "NSE:BANKNIFTY26DEC64000CE": {"lp": 280.0, "prev_close": 250.0, "chp": 12.0},
                }
                res2 = refresh_and_evaluate_portfolio(
                    quotes_override=loss_quotes, record_snapshot=True, force_snapshot=True, now_dt=t_1516, db_path=db,
                )
                by_id2 = {r["id"]: r for r in res2["positions"]}
                self.assertEqual(by_id2[p_fut["id"]]["status"], "COMBINED_SL_HIT")
                self.assertEqual(by_id2[p_opt["id"]]["status"], "COMBINED_SL_HIT")
                self.assertEqual(by_id2[p_eq_carry["id"]]["status"], "COMBINED_SL_HIT")

                # Verify CSV exports contain stored positions & live P&L snapshots
                pos_csv = export_positions_csv("ALL", db_path=db)
                pnl_csv = export_pnl_snapshots_csv(db_path=db)
                self.assertIn("NSE:HDFCBANK-EQ", pos_csv)
                self.assertIn("AUTO_SQOFF_1515", pos_csv)
                self.assertGreaterEqual(len(pnl_csv.strip().splitlines()), 3)

    def test_scrip_wise_sl_target_and_new_http_endpoints(self):
        from datetime import datetime
        from pathlib import Path
        import tempfile
        from zoneinfo import ZoneInfo
        from chain.advanced_paper_portfolio import add_paper_position, refresh_and_evaluate_portfolio

        ist = ZoneInfo("Asia/Kolkata")
        t_mid = datetime(2026, 12, 18, 11, 30, tzinfo=ist)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test_sl.sqlite3"
            with patch("chain.advanced_paper_portfolio.get_lot_sizes", return_value={"SBIN": 750}):
                p = add_paper_position(
                    segment="EQUITY", underlying="SBIN", side="BUY", lots=5,
                    product="INTRADAY", entry_price=1000.0, target_price=1030.0,
                    now_dt=t_mid, db_path=db,
                )
                res = refresh_and_evaluate_portfolio(
                    quotes_override={"NSE:SBIN-EQ": {"lp": 1035.0, "prev_close": 1000.0, "chp": 3.5}},
                    now_dt=t_mid, db_path=db,
                )
                self.assertEqual(res["positions"][0]["id"], p["id"])
                self.assertEqual(res["positions"][0]["status"], "TARGET_HIT")

        client = Client()
        with patch("chain.advanced_strategy_views.get_nse_fii_dii_payload", return_value={"status": "ok", "cash": [], "participants": [], "delivery": []}):
            r1 = client.get("/advanced-strategy/api/nse-fii-dii/")
            self.assertEqual(r1.status_code, 200)
        with patch("chain.advanced_strategy_views.export_positions_csv", return_value="id,segment\n1,EQUITY\n"):
            r2 = client.get("/advanced-strategy/api/paper-portfolio/export-positions.csv?segment=EQUITY")
            self.assertEqual(r2.status_code, 200)
            self.assertIn("text/csv", r2["Content-Type"])
        with patch("chain.advanced_strategy_views.export_pnl_snapshots_csv", return_value="id,total_pnl_inr\n1,500\n"):
            r3 = client.get("/advanced-strategy/api/paper-portfolio/export-pnl.csv")
            self.assertEqual(r3.status_code, 200)
            self.assertIn("text/csv", r3["Content-Type"])


class BankNiftyEquityHistoryTests(unittest.TestCase):

    def test_restricts_to_11_banknifty_components_and_stores_1m_and_daily(self):
        from datetime import datetime
        from pathlib import Path
        import tempfile
        from zoneinfo import ZoneInfo
        from chain.equity_history_store import (
            BANKNIFTY_COMPONENT_EQUITIES,
            collect_equity_1m_history,
            get_equity_db_summary,
            get_latest_equity_quote,
        )

        self.assertEqual(len(BANKNIFTY_COMPONENT_EQUITIES), 11)
        self.assertNotIn("RELIANCE", BANKNIFTY_COMPONENT_EQUITIES)

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test_eq.sqlite3"
            with self.assertRaises(ValueError):
                collect_equity_1m_history(symbols=["RELIANCE"], days=5, apply=False, db_path=db)

            ist = ZoneInfo("Asia/Kolkata")
            t1 = int(datetime(2026, 12, 17, 15, 29, tzinfo=ist).timestamp())
            t2 = int(datetime(2026, 12, 18, 9, 15, tzinfo=ist).timestamp())
            t3 = int(datetime(2026, 12, 18, 9, 16, tzinfo=ist).timestamp())

            class DummyFyers:
                def history(self, payload):
                    return {
                        "s": "ok",
                        "candles": [
                            [t1, 1000.0, 1005.0, 998.0, 1000.0, 5000],
                            [t2, 1010.0, 1025.0, 1008.0, 1020.0, 8000],
                            [t3, 1020.0, 1030.0, 1019.0, 1025.0, 6000],
                        ],
                    }

            with patch("chain.equity_history_store._wait_for_fyers_request_slot"):
                res = collect_equity_1m_history(
                    symbols=["HDFCBANK"], days=5, apply=True, db_path=db, fyers_client=DummyFyers(),
                )
            self.assertEqual(res["total_inserted"], 3)
            q = get_latest_equity_quote("HDFCBANK", db_path=db)
            self.assertIsNotNone(q)
            self.assertAlmostEqual(q["lp"], 1025.0, places=2)
            self.assertAlmostEqual(q["prev_close"], 1000.0, places=2)
            self.assertAlmostEqual(q["chp"], 2.5, places=2)
            summary = get_equity_db_summary(db_path=db)
            self.assertEqual(summary[0]["total_1m_rows"], 3)


class StraddleDailyDecayTrackerTests(unittest.TestCase):

    def test_monthly_weekly_daily_aggregation_and_csv(self):
        from pathlib import Path
        import sqlite3
        import tempfile
        from chain.straddle_decay_tracker import (
            _ensure_schema,
            export_straddle_decay_csv,
            get_straddle_monthly_report,
        )

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test_sdd.sqlite3"
            conn = sqlite3.connect(str(db))
            _ensure_schema(conn)
            sample_rows = [
                ("2026-12-17", "2026-12", "BANKNIFTY", "2026-12-29", "ATM_STRADDLE", "ATM Straddle", 30, "09:19", "15:34", 20, 64000, 63950, 64000, 64000, 64000, 1500.0, 1400.0, 1550.0, 1390.0, 100.0, 6.67, 3000.0, 147.5, 2852.5, -1500.0, "2026-12-17T15:48:00+05:30"),
                ("2026-12-18", "2026-12", "BANKNIFTY", "2026-12-29", "ATM_STRADDLE", "ATM Straddle", 30, "09:19", "15:34", 20, 63900, 63910, 63900, 63900, 63900, 1400.0, 1260.0, 1410.0, 1255.0, 140.0, 10.0, 4200.0, 143.0, 4057.0, -300.0, "2026-12-18T15:48:00+05:30"),
            ]
            conn.executemany(
                "INSERT INTO straddle_daily_decay VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                sample_rows,
            )
            conn.commit()
            conn.close()

            rep = get_straddle_monthly_report("BANKNIFTY", db_path=db)
            self.assertEqual(len(rep["monthly"]), 1)
            self.assertEqual(len(rep["weekly"]), 1)
            self.assertEqual(len(rep["daily"]), 2)
            self.assertAlmostEqual(rep["monthly"][0]["monthly_gross_inr"], 7200.0, places=2)
            self.assertAlmostEqual(rep["weekly"][0]["weekly_net_inr"], 6909.5, places=2)
            self.assertEqual(rep["monthly"][0]["win_rate_pct"], 100.0)

            csv_out = export_straddle_decay_csv("BANKNIFTY", db_path=db)
            self.assertIn("2026-12-18", csv_out)
            self.assertIn("ATM_STRADDLE", csv_out)

        client = Client()
        with patch("chain.advanced_strategy_views.get_straddle_monthly_report", return_value={"status": "ok", "monthly": [], "weekly": [], "daily": []}):
            r = client.get("/advanced-strategy/api/straddle-monthly/?symbol=BANKNIFTY")
            self.assertEqual(r.status_code, 200)
        with patch("chain.advanced_strategy_views.export_straddle_decay_csv", return_value="trade_date,symbol\n2026-12-18,BANKNIFTY\n"):
            rc = client.get("/advanced-strategy/api/straddle-monthly/export.csv?symbol=BANKNIFTY")
            self.assertEqual(rc.status_code, 200)
            self.assertIn("text/csv", rc["Content-Type"])
