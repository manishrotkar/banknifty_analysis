"""Management command to refresh the isolated `nifty` database from Fyers (read-only)."""

from __future__ import annotations

from django.core.management.base import BaseCommand

from nifty_suite.services.collector import run_nifty_refresh


class Command(BaseCommand):
    help = "Sync NIFTY 50 Spot, India VIX, Current/Next Futures (auto-rollover), aggregates, and Weekly+Monthly Options into the `nifty` DB."

    def add_arguments(self, parser):
        parser.add_argument(
            "--days",
            type=int,
            default=5,
            help="Number of trailing calendar days of 1m candles to sync (default: 5; use 60 for initial backfill).",
        )
        parser.add_argument(
            "--trigger",
            type=str,
            default="CLI",
            help="Trigger label recorded in nifty_refresh_run (CLI, TIMER, BACKFILL, MANUAL).",
        )
        parser.add_argument(
            "--force-master",
            action="store_true",
            help="Force re-downloading Fyers NSE_FO.csv master for contract discovery/rollover.",
        )
        parser.add_argument(
            "--skip-options",
            action="store_true",
            help="Skip option chain capture (useful for pure historical candle backfills).",
        )

    def handle(self, *args, **options):
        result = run_nifty_refresh(
            days=options["days"],
            trigger=options["trigger"],
            force_master=options["force_master"],
            include_options=not options["skip_options"],
        )
        if result.get("status") == "ok":
            self.stdout.write(self.style.SUCCESS(f"NIFTY refresh OK: {result['message']}"))
        else:
            self.stderr.write(self.style.ERROR(f"NIFTY refresh FAILED: {result.get('message')}"))
            raise SystemExit(1)
