"""ISOQUANT Cloud / Docker IST Background Scheduler.

Replaces local Ubuntu `systemd --user` timers & crontab inside Docker containers.
Runs Mon–Fri in Asia/Kolkata (IST) timezone:
  - Every 5m  (09:20–15:40): refresh_prediction_data --apply --skip-next
  - Every 15m (09:15–15:45): refresh_options_data
  - Hourly    (10:17..15:17 & 15:42): sync_v2_paper_signals --apply --regime-policy adaptive_brain
  - Daily     15:45 IST: refresh_prediction_data --apply (current + next expiry full catchup)
  - Daily     15:46 IST: collect_equity_1m_history --days 3 --apply
  - Daily     15:48 IST: sync_straddle_daily_decay --days 3
  - Daily     15:52 IST: train_v2_adaptive_brain --timeframe 1h --apply
"""

from datetime import datetime
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
WEBAPP_DIR = "/app/webapp"


def _run_cmd(name: str, args: list[str]) -> None:
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    print(f"[scheduler {now_str}] START {name}: {' '.join(args)}", flush=True)
    try:
        res = subprocess.run(
            [sys.executable, "manage.py", *args],
            cwd=WEBAPP_DIR,
            timeout=600,
            check=False,
        )
        print(f"[scheduler] DONE {name} (exit={res.returncode})", flush=True)
    except Exception as exc:
        print(f"[scheduler] ERROR {name}: {exc}", flush=True)


def main() -> None:
    print("[scheduler] ISOQUANT Docker IST Scheduler started (Mon-Fri NSE hours).", flush=True)
    last_slot_fired: dict[str, str] = {}

    while True:
        now = datetime.now(IST)
        # Monday=0 .. Friday=4
        if now.weekday() < 5:
            hm = (now.hour, now.minute)
            minute_key = now.strftime("%Y-%m-%d %H:%M")

            # 1. Fast 5m futures refresh (09:20 to 15:40)
            if ((9, 20) <= hm <= (15, 40)) and (now.minute % 5 == 0):
                if last_slot_fired.get("pred_5m") != minute_key:
                    last_slot_fired["pred_5m"] = minute_key
                    _run_cmd("pred_5m", ["refresh_prediction_data", "--apply", "--skip-next"])

            # 2. Option chain refresh every 15m (09:15 to 15:45)
            if ((9, 15) <= hm <= (15, 45)) and (now.minute % 15 == 0):
                if last_slot_fired.get("opt_15m") != minute_key:
                    last_slot_fired["opt_15m"] = minute_key
                    _run_cmd("opt_15m", ["refresh_options_data"])

            # 3. Hourly v2 Adaptive Paper Signals (10:17, 11:17, ..., 15:17, 15:42)
            if hm in ((10, 17), (11, 17), (12, 17), (13, 17), (14, 17), (15, 17), (15, 42)):
                if last_slot_fired.get("paper_1h") != minute_key:
                    last_slot_fired["paper_1h"] = minute_key
                    _run_cmd(
                        "paper_1h",
                        [
                            "sync_v2_paper_signals", "--apply",
                            "--timeframe", "1h",
                            "--regime-policy", "adaptive_brain",
                            "--choppy-engine", "specialists",
                            "--session-mode", "nse_hybrid",
                        ],
                    )

            # 4. Daily EOD full catchup (current + next contract futures)
            if hm == (15, 45) and last_slot_fired.get("pred_eod") != minute_key:
                last_slot_fired["pred_eod"] = minute_key
                _run_cmd("pred_eod", ["refresh_prediction_data", "--apply"])

            # 5. Daily EOD 1m Cash Equity update (11 BANKNIFTY stocks)
            if hm == (15, 46) and last_slot_fired.get("eq_eod") != minute_key:
                last_slot_fired["eq_eod"] = minute_key
                _run_cmd("eq_eod", ["collect_equity_1m_history", "--days", "3", "--apply"])

            # 6. Daily EOD Straddle/Strangle Decay Tracker sync
            if hm == (15, 48) and last_slot_fired.get("straddle_eod") != minute_key:
                last_slot_fired["straddle_eod"] = minute_key
                _run_cmd("straddle_eod", ["sync_straddle_daily_decay", "--days", "3"])

            # 7. Daily EOD Adaptive Brain + 5m/15m/1h/1d Matrix retrain
            if hm == (15, 52) and last_slot_fired.get("brain_eod") != minute_key:
                last_slot_fired["brain_eod"] = minute_key
                _run_cmd("brain_eod", ["train_v2_adaptive_brain", "--timeframe", "1h", "--apply"])

        time.sleep(20)


if __name__ == "__main__":
    main()
