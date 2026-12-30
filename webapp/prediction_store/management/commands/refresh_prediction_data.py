from datetime import timedelta
import fcntl
from zoneinfo import ZoneInfo

from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone


IST = ZoneInfo("Asia/Kolkata")


class Command(BaseCommand):
    help = (
        "Refresh RL prediction data: synchronize contracts, "
        "collect current/next 1-minute futures, collect BANKNIFTY "
        "index candles, and resample."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Perform the actual refresh. Without this option, run dry-run.",
        )
        parser.add_argument(
            "--skip-next",
            action="store_true",
            help="Skip next-expiry futures collection for fast 5m refreshes.",
        )

    def handle(self, *args, **options):
        lock_path = "/tmp/isoquant_prediction_refresh.lock"
        with open(lock_path, "w") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise CommandError(
                    "An RL Prediction data refresh is already running."
                )
            return self._run_refresh(*args, **options)

    def _run_refresh(self, *args, **options):
        today = timezone.now().astimezone(IST).date()
        start_date = today - timedelta(days=180)
        end_date = today
        apply = options["apply"]

        self.stdout.write(self.style.MIGRATE_HEADING(
            "RL PREDICTION DATA REFRESH"
        ))
        self.stdout.write(f"Date range: {start_date} to {end_date}")
        skip_next = options.get("skip_next", False)
        self.stdout.write(
            "Contracts: current only (--skip-next)"
            if skip_next else "Contracts: current + next"
        )
        self.stdout.write("Base timeframe: 1 minute")
        self.stdout.write("Aggregate timeframes: 5m, 15m, 1h, 1d")
        self.stdout.write(
            "Mode: " + ("APPLY" if apply else "DRY RUN")
        )

        self.stdout.write("\n[1/4] Synchronizing futures contracts...")
        call_command(
            "sync_prediction_instruments",
            **({"apply": True} if apply else {}),
        )

        current_error = None
        self.stdout.write("\n[2a/4] Collecting current 1-minute futures...")
        try:
            call_command(
                "collect_prediction_history",
                symbol="ALL",
                contracts="current",
                timeframe="1m",
                start=start_date,
                end=end_date,
                allow_empty_leading_chunks=True,
                allow_sparse_sessions=True,
                continue_on_error=True,
                **({"apply": True} if apply else {}),
            )
        except Exception as exc:
            current_error = exc
            self.stderr.write(self.style.ERROR(
                f"Current futures collection had partial failures: {exc}"
            ))
            self.stderr.write(
                "Continuing with next-expiry, index, and resampling."
            )

        next_error = None
        if skip_next:
            self.stdout.write("\n[2b/4] Skipping next-expiry futures (--skip-next).")
        else:
            self.stdout.write("\n[2b/4] Collecting next-expiry 1-minute futures...")
            try:
                call_command(
                    "collect_prediction_history",
                    symbol="ALL",
                    contracts="next",
                    timeframe="1m",
                    start=start_date,
                    end=end_date,
                    allow_empty_leading_chunks=True,
                    allow_sparse_sessions=True,
                    continue_on_error=True,
                    **({"apply": True} if apply else {}),
                )
            except Exception as exc:
                next_error = exc
                self.stderr.write(self.style.WARNING(
                    f"Next-expiry futures collection had partial failures: {exc}"
                ))
                self.stderr.write(
                    "Continuing with index collection and resampling."
                )

        index_error = None

        self.stdout.write("\n[3/4] Collecting BANKNIFTY index 5-minute candles...")
        try:
            call_command(
                "collect_prediction_index_history",
                start=start_date,
                end=end_date,
                **({"apply": True} if apply else {}),
            )
        except Exception as exc:
            index_error = exc
            self.stderr.write(self.style.ERROR(
                f"BANKNIFTY index collection failed: {exc}"
            ))
            self.stderr.write(
                "Continuing with futures resampling."
            )

        self.stdout.write("\n[4/4] Resampling prediction candles...")
        call_command(
            "resample_prediction_candles",
            contracts="active",
            **({"apply": True} if apply else {}),
        )

        if current_error is not None or index_error is not None:
            details = []
            if current_error is not None:
                details.append(f"current futures: {current_error}")
            if index_error is not None:
                details.append(f"BANKNIFTY index: {index_error}")
            raise CommandError(
                "Refresh partially completed (resampling ran): "
                + "; ".join(details)
            )

        if next_error is not None:
            self.stderr.write(self.style.WARNING(
                "Refresh completed for current futures, index, and resampling; "
                f"next-expiry futures reported partial warnings: {next_error}"
            ))

        if apply:
            self.stdout.write(self.style.SUCCESS(
                "\nRL prediction data refresh completed."
            ))
        else:
            self.stdout.write(self.style.WARNING(
                "\nDRY RUN completed. No database writes were requested. "
                "Use --apply to perform the refresh."
            ))
