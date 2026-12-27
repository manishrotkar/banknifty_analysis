"""Lightweight AWS-Ready Paper Trading Auto-Bot Runner (Strictly Paper Simulation + Telegram Alerts).

Designed for AWS Mumbai `t3.micro` Free Tier (< 150 MB RAM, SQLite only — zero PyTorch/PostgreSQL required!).
NEVER places live broker orders — strictly logs paper positions in SQLite and sends Telegram alerts.

Usage:
  python manage.py run_paper_auto_bot --once
  python manage.py run_paper_auto_bot --loop --interval 30 --retain-days 30 --activate-no1
"""

from __future__ import annotations

from datetime import datetime
import time
from zoneinfo import ZoneInfo

from django.core.management.base import BaseCommand

from chain.advanced_paper_portfolio import (
    activate_bot_playbook_strategy,
    evaluate_auto_sd1_paper_bot,
    get_auto_sd1_bot_config,
    get_capital_xirr_summary,
    prune_old_paper_snapshots,
    refresh_and_evaluate_portfolio,
    update_auto_sd1_bot_config,
)
from chain.telegram_notifier import send_telegram_alert

IST = ZoneInfo("Asia/Kolkata")


def _check_fyers_token_health() -> tuple[bool, str]:
    """Read-only Fyers profile ping to verify today's OAuth token is valid before 11:00 IST."""
    try:
        from chain.fyers_client import FyersClient
        prof = FyersClient().profile()
        name = ((prof or {}).get("data") or {}).get("name") or "Fyers Account"
        return True, f"Valid ({name})"
    except Exception as exc:
        return False, f"Expired/Missing ({type(exc).__name__})"


class Command(BaseCommand):
    help = "Run the ISOQUANT Paper Trading Auto-Bot + Telegram Alerts (strictly paper/simulation — zero live orders)."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="Run a single evaluation cycle and exit.")
        parser.add_argument("--loop", action="store_true", help="Run continuously during NSE market hours (AWS cloud mode).")
        parser.add_argument("--interval", type=int, default=30, help="Poll interval in seconds during market hours (default: 30).")
        parser.add_argument(
            "--retain-days",
            type=int,
            default=0,
            help="If > 0 (e.g. 30 on AWS Free Tier), auto-prune old PnL snapshots older than N days at EOD (keeps all trades & XIRR forever!). Default 0 = disabled.",
        )
        parser.add_argument(
            "--activate-no1",
            action="store_true",
            help="Ensure Strategy No.1 (Steady Afternoon Rising-IV ATM Buy) is active and enabled on startup.",
        )
        parser.add_argument(
            "--max-lots",
            type=int,
            default=0,
            help="Hard ceiling on lots (e.g. 1 on AWS Free Tier).",
        )
        parser.add_argument(
            "--max-capital",
            type=float,
            default=0.0,
            help="Hard per-trade capital limit in INR (e.g. 50000 blocks any option costing > ₹50,000).",
        )

    def handle(self, *args, **options):
        import os
        if options["max_lots"] > 0:
            os.environ["ISOQUANT_STRICT_MAX_LOTS"] = str(int(options["max_lots"]))
        if options["max_capital"] > 0:
            os.environ["ISOQUANT_MAX_CAPITAL_INR"] = str(float(options["max_capital"]))

        if options["activate_no1"]:
            cfg = get_auto_sd1_bot_config()
            if cfg.get("strategy_code") != "no1_rising_iv_atm":
                activate_bot_playbook_strategy("no1_rising_iv_atm")
            update_auto_sd1_bot_config(
                enabled=True,
                lots=1 if options["max_lots"] == 1 else None,
                max_trade_capital_inr=float(options["max_capital"]) if options["max_capital"] > 0 else None,
            )
            self.stdout.write(self.style.SUCCESS(
                f"Strategy No.1 armed (PAPER ONLY | Max Lots={options['max_lots'] or cfg['lots']} | Max Cap=₹{options['max_capital'] or cfg.get('max_trade_capital_inr', 50000):,.0f})."
            ))

        if options["once"] or not options["loop"]:
            res = evaluate_auto_sd1_paper_bot(allow_actions=True)
            self.stdout.write(
                f"[{res['live']['time_ist']}] {res['config']['strategy_name']} | "
                f"Status: {res['bot_status']} | Spot: {res['live']['spot']} | "
                f"ATM IV: {res['live']['atm_iv_pct']}% (Δ30m {res['live']['iv_chg_30m']:+.2f}%) | "
                f"ST: {res['live']['supertrend']} ADX: {res['live']['adx']}"
            )
            if options["retain_days"] > 0:
                pruned = prune_old_paper_snapshots(retain_days=options["retain_days"])
                self.stdout.write(f"Pruned {pruned} old PnL snapshot(s) older than {options['retain_days']} days.")
            return

        interval = max(10, int(options["interval"] or 30))
        retain_days = max(0, int(options["retain_days"] or 0))
        self.stdout.write(self.style.SUCCESS(
            f"ISOQUANT AWS Paper Auto-Bot loop started (interval={interval}s, retain_days={retain_days or 'OFF'} — PAPER ONLY)."
        ))

        morning_checked_day = ""
        eod_sent_day = ""
        last_snap_ep = 0.0

        while True:
            now_ist = datetime.now(IST)
            day_str = now_ist.date().isoformat()
            mins = now_ist.hour * 60 + now_ist.minute
            is_weekday = now_ist.weekday() < 5

            # 1. Morning 09:08–09:15 IST Token Health Check & Telegram Reminder
            if is_weekday and (9 * 60 + 8 <= mins <= 9 * 60 + 20) and morning_checked_day != day_str:
                morning_checked_day = day_str
                ok_tok, tok_msg = _check_fyers_token_health()
                cfg = get_auto_sd1_bot_config()
                if ok_tok:
                    send_telegram_alert(
                        "☀️ ISOQUANT Morning Check OK (Bot Armed)",
                        f"Fyers Token: {tok_msg}\nActive Strategy: {cfg['strategy_name']}\n"
                        f"Window: {cfg['entry_start']}–{cfg['exit_time']} IST | Lots: {cfg['lots']} | "
                        f"SL -{cfg['sl_pct']:g}% / Target +{cfg['target_pct']:g}%",
                    )
                else:
                    send_telegram_alert(
                        "⚠️ ACTION REQUIRED: Refresh Daily Fyers Token!",
                        f"Fyers Token Status: {tok_msg}\n"
                        f"Please run `python auth/generate_token.py` + `./sync_token_to_aws.sh` before {cfg['entry_start']} IST so live 60s option IV & quotes work today!",
                    )
                self.stdout.write(f"[{now_ist.strftime('%H:%M IST')}] Morning check: {tok_msg}")

            # 2. NSE Market Hours Evaluation (09:15–15:30 IST)
            if is_weekday and (9 * 60 + 15 <= mins <= 15 * 60 + 30):
                try:
                    res = evaluate_auto_sd1_paper_bot(allow_actions=True)
                    self.stdout.write(
                        f"[{now_ist.strftime('%H:%M:%S')}] {res['bot_status']} | Spot {res['live']['spot']} | "
                        f"IV {res['live']['atm_iv_pct']}% ({res['live']['iv_chg_30m']:+.2f}%) | "
                        f"ST {res['live']['supertrend']} ADX {res['live']['adx']}"
                    )
                    # Periodically record live portfolio P&L snapshot when a trade is open
                    if res.get("active_position") and (time.time() - last_snap_ep) >= 60.0:
                        refresh_and_evaluate_portfolio(record_snapshot=True)
                        last_snap_ep = time.time()
                except Exception as exc:
                    self.stderr.write(f"[{now_ist.strftime('%H:%M:%S')}] Bot cycle error: {exc}")
                time.sleep(interval)
                continue

            # 3. End-of-Day 15:35 IST Summary + Optional 30-Day AWS Storage Prune
            if is_weekday and mins >= 15 * 60 + 35 and eod_sent_day != day_str:
                eod_sent_day = day_str
                try:
                    res = evaluate_auto_sd1_paper_bot(allow_actions=False)
                    st = res["bot_stats"]
                    cx = get_capital_xirr_summary()
                    pruned = prune_old_paper_snapshots(retain_days=retain_days) if retain_days > 0 else 0
                    xirr_s = f"{cx['xirr_pct']:+.2f}%" if cx.get("xirr_pct") is not None else "N/A"
                    send_telegram_alert(
                        "📊 ISOQUANT EOD Paper Summary (15:35 IST)",
                        f"Strategy: {res['config']['strategy_name']}\n"
                        f"Status Today: {res['bot_status']}\n"
                        f"Cumulative Bot Trades: {st['total_trades']} ({st['wins']}W/{st['losses']}L, WR {st['win_rate_pct']}%)\n"
                        f"Bot Net P&L: ₹{st['total_pnl_inr']:+,.0f}\n"
                        f"Account Live XIRR: {xirr_s} (Equity ₹{cx['current_equity_inr']:,.0f})"
                        + (f"\nAWS Storage Prune: removed {pruned} snapshot(s) > {retain_days}d." if retain_days > 0 else ""),
                    )
                    self.stdout.write(f"[{now_ist.strftime('%H:%M IST')}] EOD summary sent (pruned={pruned}).")
                except Exception as exc:
                    self.stderr.write(f"EOD summary error: {exc}")

            # Sleep quietly outside market hours (check every 120s so CPU stays near 0%)
            time.sleep(120)
