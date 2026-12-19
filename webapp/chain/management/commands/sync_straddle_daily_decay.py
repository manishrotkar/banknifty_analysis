"""Management command to backfill & daily-update Short Straddle / Strangle seller earnings."""

import fcntl
from django.core.management.base import BaseCommand, CommandError

from chain.straddle_decay_tracker import sync_straddle_daily_decay
from rl_prediction.data.futures_repository import SUPPORTED_SYMBOLS


class Command(BaseCommand):
    help = (
        "Compute and store daily Short Straddle / Strangle seller decay earnings "
        "from saved isoquant_options snapshots into SQLite for month-wise analysis."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--symbol",
            default="ALL",
            help="Symbol (e.g. BANKNIFTY) or ALL (default: ALL 12 symbols).",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Persist daily seller earnings records into SQLite.",
        )

    def handle(self, *args, **options):
        sym_arg = str(options["symbol"]).upper().strip()
        if sym_arg == "ALL":
            symbols = list(SUPPORTED_SYMBOLS)
        elif sym_arg in SUPPORTED_SYMBOLS:
            symbols = [sym_arg]
        else:
            raise CommandError(f"Unsupported symbol: {sym_arg}")

        lock_path = "/tmp/isoquant_straddle_decay_sync.lock"
        with open(lock_path, "w") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.stdout.write(self.style.WARNING("Another straddle decay sync is already running; skipping."))
                return

            res = sync_straddle_daily_decay(symbols=symbols, apply=bool(options["apply"]))
            mode = "APPLY" if res["applied"] else "DRY-RUN"
            self.stdout.write(
                self.style.SUCCESS(
                    f"[{mode}] symbols={res['symbols_scanned']} days_processed={res['days_processed']} "
                    f"records_upserted={res['records_upserted']}"
                )
            )
