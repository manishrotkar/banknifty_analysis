
from django.core.management.base import BaseCommand, CommandError

from options_store.importer import (
    OptionsRefreshAlreadyRunning,
    refresh_all_options,
)


class Command(BaseCommand):
    help = "Refresh option-chain data and aggregate PCR snapshots from Fyers."

    def add_arguments(self, parser):
        parser.add_argument(
            "--strike-count",
            type=int,
            default=50,
            help="Number of strikes to fetch around ATM (default: 50).",
        )

    def handle(self, *args, **options):
        strike_count = options["strike_count"]

        if strike_count < 1:
            raise CommandError("--strike-count must be at least 1.")

        self.stdout.write(
            f"Starting Option Chain refresh (strike_count={strike_count})..."
        )

        try:
            result = refresh_all_options(strike_count=strike_count)

        except OptionsRefreshAlreadyRunning:
            self.stdout.write(
                self.style.WARNING(
                    "Skipped: another Option Chain refresh is already running."
                )
            )
            return

        except Exception as exc:
            raise CommandError(
                f"Option Chain refresh failed: {exc}"
            ) from exc

        self.stdout.write(self.style.SUCCESS("Option Chain refresh completed."))

        if isinstance(result, dict):
            for key, value in result.items():
                self.stdout.write(f"{key}: {value}")
