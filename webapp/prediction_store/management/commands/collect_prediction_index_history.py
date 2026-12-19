from datetime import date

from django.core.management.base import BaseCommand, CommandError

from chain.fyers_client import FyersReadOnlyClient
from prediction_store.models import PredictionInstrument
from prediction_store.services.historical_collector import (
    collect_historical_stream,
)
from prediction_store.services import collection_checkpoint


PROVIDER_SYMBOL = "NSE:NIFTYBANK-INDEX"
INSTRUMENT_SYMBOL = "BANKNIFTY"
TIMEFRAME = "5m"


class Command(BaseCommand):
    help = (
        "Collect BANKNIFTY index 5-minute history into the prediction "
        "database. Dry-run by default; use --apply for collection."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--start",
            type=date.fromisoformat,
            required=True,
            help="Start date in YYYY-MM-DD format.",
        )
        parser.add_argument(
            "--end",
            type=date.fromisoformat,
            required=True,
            help="End date in YYYY-MM-DD format.",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Request FYERS data and persist index candles.",
        )

    def handle(self, *args, **options):
        start_date = options["start"]
        end_date = options["end"]

        if end_date < start_date:
            raise CommandError("--end cannot be earlier than --start.")

        instrument = (
            PredictionInstrument.objects.using("prediction")
            .filter(
                symbol=INSTRUMENT_SYMBOL,
                provider_symbol=PROVIDER_SYMBOL,
                instrument_type=PredictionInstrument.INDEX,
                is_active=True,
            )
            .first()
        )

        if instrument is None:
            raise CommandError(
                "Active BANKNIFTY index instrument not found with "
                f"provider symbol {PROVIDER_SYMBOL}. "
                "Check prediction instrument synchronization."
            )

        stream_key = collection_checkpoint.make_stream_key(
            "index",
            PROVIDER_SYMBOL,
        )

        checkpoint = collection_checkpoint.get_checkpoint(stream_key)
        resume_date = collection_checkpoint.get_resume_date(
            start_date,
            end_date,
            checkpoint,
        )

        self.stdout.write("BANKNIFTY INDEX HISTORY COLLECTION")
        self.stdout.write("Database: isoquant_prediction")
        self.stdout.write(f"Instrument: {INSTRUMENT_SYMBOL}")
        self.stdout.write(f"Provider: {PROVIDER_SYMBOL}")
        self.stdout.write(f"Timeframe: {TIMEFRAME}")
        self.stdout.write("FYERS cont_flag: 1")
        self.stdout.write(f"Checkpoint: {stream_key}")
        self.stdout.write(f"Requested range: {start_date} to {end_date}")
        self.stdout.write(f"Resume from: {resume_date}")
        self.stdout.write(
            "Mode: " + ("APPLY" if options["apply"] else "DRY RUN")
        )

        if not options["apply"]:
            self.stdout.write("")
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY: no FYERS requests or database writes."
                )
            )
            self.stdout.write(
                "Review the selection, then use --apply only when "
                "production collection is separately approved."
            )
            return

        client = FyersReadOnlyClient()

        if not client.available:
            raise CommandError(
                f"FYERS client unavailable: {client.status.reason}"
            )

        self.stdout.write("")
        self.stdout.write("Starting BANKNIFTY index collection...")

        try:
            report = collect_historical_stream(
                client,
                stream_type="index",
                provider_symbol=PROVIDER_SYMBOL,
                start_date=start_date,
                end_date=end_date,
                checkpoint_service=collection_checkpoint,
                timeframe=TIMEFRAME,
                cont_flag="1",
                checkpoint_key=stream_key,
            )
        except Exception as exc:
            raise CommandError(
                f"BANKNIFTY index collection failed: {exc}"
            ) from exc

        self.stdout.write("")
        self.stdout.write("--- COLLECTION SUMMARY ---")
        self.stdout.write(f"Chunks requested: {report.chunks_requested}")
        self.stdout.write(f"Candles received: {report.candles_received}")
        self.stdout.write(f"Inserted: {report.inserted}")
        self.stdout.write(f"Updated: {report.updated}")
        self.stdout.write(f"Skipped: {report.skipped}")
        self.stdout.write(
            f"Rejected out of session: {report.rejected_out_of_session}"
        )
        self.stdout.write(
            f"Rejected invalid OHLC: {report.rejected_invalid_count}"
        )
        self.stdout.write(
            f"Candidate missing candles: {report.candidate_missing_count}"
        )
        self.stdout.write(f"First candle: {report.first_candle_at}")
        self.stdout.write(f"Last candle: {report.last_candle_at}")

        self.stdout.write(
            self.style.SUCCESS(
                "BANKNIFTY index collection finished."
            )
        )
