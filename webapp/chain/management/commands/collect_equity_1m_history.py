"""Management command to backfill & daily-update 1-minute Cash Equity data for BANKNIFTY's 11 stocks."""

import fcntl
from django.core.management.base import BaseCommand, CommandError

from chain.equity_history_store import (
    BANKNIFTY_COMPONENT_EQUITIES,
    collect_equity_1m_history,
)


class Command(BaseCommand):
    help = (
        "Collect 1-minute NSE Cash Equity (-EQ) history for BANKNIFTY's 11 component stocks "
        "into ~/.local/share/isoquant/equity_1m_history.sqlite3. Dry-run by default; pass --apply."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--symbols",
            default="ALL",
            help="Comma-separated BANKNIFTY component symbols or ALL (default: ALL 11 stocks).",
        )
        parser.add_argument(
            "--days",
            type=int,
            default=365,
            help="Lookback days for initial backfill (default: 365). Incremental runs resume from checkpoint.",
        )
        parser.add_argument(
            "--force-full",
            action="store_true",
            help="Ignore checkpoint resume and scan full --days range.",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Fetch from Fyers API and persist candles into SQLite.",
        )

    def handle(self, *args, **options):
        raw_syms = str(options["symbols"]).upper().strip()
        if raw_syms == "ALL":
            symbols = list(BANKNIFTY_COMPONENT_EQUITIES)
        else:
            symbols = [s.strip() for s in raw_syms.split(",") if s.strip()]
            bad = [s for s in symbols if s not in BANKNIFTY_COMPONENT_EQUITIES]
            if bad:
                raise CommandError(
                    f"Only BANKNIFTY's 11 component stocks are allowed. Invalid: {', '.join(bad)}"
                )

        lock_path = "/tmp/isoquant_equity_1m_refresh.lock"
        with open(lock_path, "w") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.stdout.write(self.style.WARNING("Another equity 1m refresh is already running; skipping."))
                return

            def _on_progress(info):
                if info["status"] == "OK":
                    self.stdout.write(
                        f"  {info['symbol']:12s} | {info['start']}..{info['end']} | "
                        f"chunks={info['chunks']} recv={info.get('received', 0):6d} "
                        f"ins={info['inserted']:6d} total_1m={info.get('total_1m_rows', 0):6d} "
                        f"days={info.get('daily_bars', 0)}"
                    )
                else:
                    self.stderr.write(
                        self.style.ERROR(f"  {info['symbol']:12s} | ERROR: {info.get('error')}")
                    )

            res = collect_equity_1m_history(
                symbols=symbols,
                days=options["days"],
                apply=bool(options["apply"]),
                force_full=bool(options["force_full"]),
                progress_cb=_on_progress,
            )

            mode = "APPLY" if res["applied"] else "DRY-RUN"
            if not res["applied"]:
                for info in res["symbols"]:
                    self.stdout.write(
                        f"  [DRY-RUN] {info['symbol']:12s} ({info['provider_symbol']}) "
                        f"{info['start']}..{info['end']} ({info['chunks']} chunk(s))"
                    )
            self.stdout.write(
                self.style.SUCCESS(
                    f"[{mode}] Completed {len(res['symbols'])} BANKNIFTY component stocks; "
                    f"total_inserted={res['total_inserted']}"
                )
            )
