
from datetime import date

from django.core.management.base import BaseCommand, CommandError
from django.db.models import Q

from chain.fyers_client import FyersReadOnlyClient
from prediction_store.models import PredictionFutureContract
from prediction_store.services.historical_collector import (
    collect_historical_stream,
    normalize_timeframe,
)
from prediction_store.services import collection_checkpoint


TARGETS = (
    "BANKNIFTY",
    "SBIN",
    "PNB",
    "KOTAKBANK",
    "INDUSINDBK",
    "IDFCFIRSTB",
    "ICICIBANK",
    "HDFCBANK",
    "FEDERALBNK",
    "CANBK",
    "BANKBARODA",
    "AXISBANK",
)


class Command(BaseCommand):
    help = (
        "Collect futures history into the prediction database. "
        "Supports 1-minute and 5-minute candles. "
        "Dry-run by default; use --apply for actual collection."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--symbol",
            type=str,
            default="ALL",
            help="Underlying symbol, or ALL for all 12 instruments.",
        )
        parser.add_argument(
            "--contracts",
            choices=("current", "next", "both", "historical"),
            default="both",
            help="Select current, next, both, or inactive historical contracts.",
        )
        parser.add_argument(
            "--timeframe",
            choices=("1m", "5m"),
            default="5m",
            help="Candle timeframe: 1m or 5m. Default: 5m.",
        )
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
            help="Actually request Fyers data and persist candles.",
        )
        parser.add_argument(
            "--backfill",
            action="store_true",
            help="Use independent checkpoints for a historical 1-minute backfill.",
        )
        parser.add_argument(
            "--allow-empty-leading-chunks",
            action="store_true",
            help="Skip empty chunks prior to a contract's first trading candles.",
        )
        parser.add_argument(
            "--allow-sparse-sessions",
            action="store_true",
            help="Allow sparse historical far-month sessions (<385 traded minutes) without aborting.",
        )
        parser.add_argument(
            "--continue-on-error",
            action="store_true",
            help="Log per-contract errors and continue remaining contracts.",
        )

    def handle(self, *args, **options):
        start_date = options["start"]
        end_date = options["end"]
        timeframe = normalize_timeframe(options["timeframe"])

        if end_date < start_date:
            raise CommandError("--end cannot be earlier than --start.")

        symbol = options["symbol"].strip().upper()

        if symbol == "ALL":
            symbols = list(TARGETS)
        else:
            if symbol not in TARGETS:
                raise CommandError(
                    f"Unsupported symbol: {symbol}. "
                    f"Choose from: {', '.join(TARGETS)}"
                )
            symbols = [symbol]

        selection = options["contracts"]

        contract_query = PredictionFutureContract.objects.using(
            "prediction"
        ).filter(underlying__symbol__in=symbols)

        if selection == "historical":
            contracts = list(
                contract_query.filter(
                    is_active=False,
                    is_current=False,
                    is_next=False,
                    expiry_date__gte=start_date,
                    expiry_date__lte=end_date,
                )
                .select_related("underlying")
                .order_by("underlying__symbol", "expiry_date")
            )
        else:
            roles = (
                ("is_current",)
                if selection == "current"
                else ("is_next",)
                if selection == "next"
                else ("is_current", "is_next")
            )

            role_filter = Q()
            for role in roles:
                role_filter |= Q(**{role: True})

            contracts = list(
                contract_query.filter(is_active=True)
                .filter(role_filter)
                .select_related("underlying")
                .order_by("underlying__symbol", "expiry_date")
            )

            expected_count = len(symbols) * len(roles)

            if len(contracts) != expected_count:
                found = {
                    (item.underlying.symbol, item.is_current, item.is_next)
                    for item in contracts
                }
                raise CommandError(
                    f"Expected {expected_count} active contracts, "
                    f"found {len(contracts)}. Check prediction contract "
                    f"synchronization. Found roles: {sorted(found)}"
                )

        provider_symbols = [item.provider_symbol for item in contracts]

        if any(not value for value in provider_symbols):
            raise CommandError(
                "A selected contract has an empty provider symbol."
            )

        if len(provider_symbols) != len(set(provider_symbols)):
            raise CommandError(
                "Duplicate provider symbols found. Collection stopped."
            )

        self.stdout.write("PREDICTION FUTURES HISTORY COLLECTION")
        self.stdout.write("Database: isoquant_prediction")
        self.stdout.write(f"Symbols: {', '.join(symbols)}")
        self.stdout.write(f"Contract selection: {selection}")
        self.stdout.write(f"Timeframe: {timeframe}")
        self.stdout.write(f"Date range: {start_date} to {end_date}")
        self.stdout.write(f"Selected contracts: {len(contracts)}")
        self.stdout.write("")

        if options["backfill"] and timeframe != "1m":
            raise CommandError("--backfill is supported only with --timeframe 1m.")

        selected_streams = []

        for contract in contracts:
            role = (
                "HISTORICAL"
                if not contract.is_active
                else "CURRENT"
                if contract.is_current
                else "NEXT"
            )

            if timeframe == "1m" and options["backfill"]:
                stream_key = f"future_backfill:1m:{contract.provider_symbol}"
            elif timeframe == "1m":
                stream_key = collection_checkpoint.make_stream_key(
                    "future",
                    contract.provider_symbol,
                    timeframe="1m",
                )
            else:
                stream_key = collection_checkpoint.make_stream_key(
                    "future",
                    contract.provider_symbol,
                )

            checkpoint = collection_checkpoint.get_checkpoint(stream_key)
            resume_date = collection_checkpoint.get_resume_date(
                start_date,
                end_date,
                checkpoint,
            )

            selected_streams.append(
                (contract, role, stream_key, resume_date)
            )

            self.stdout.write(
                f"{contract.underlying.symbol:12} {role:7} "
                f"{contract.provider_symbol} "
                f"expiry={contract.expiry_date} "
                f"resume_from={resume_date}"
            )

        if not options["apply"]:
            self.stdout.write("")
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY: no Fyers requests or database writes."
                )
            )
            self.stdout.write(
                "Review the selected contracts, then add --apply "
                "to begin collection."
            )
            return

        if not contracts:
            raise CommandError("No contracts selected. Nothing to collect.")

        client = FyersReadOnlyClient()

        if not client.available:
            raise CommandError(
                f"Fyers client unavailable: {client.status.reason}"
            )

        self.stdout.write("")
        self.stdout.write(
            self.style.SUCCESS(
                "Fyers credentials available. Starting collection."
            )
        )

        failed_contracts = []

        for contract, role, stream_key, resume_date in selected_streams:
            self.stdout.write("")
            self.stdout.write(
                f"Collecting {contract.underlying.symbol} {role}: "
                f"{contract.provider_symbol}"
            )

            try:
                report = collect_historical_stream(
                    client,
                    stream_type="future",
                    provider_symbol=contract.provider_symbol,
                    start_date=start_date,
                    end_date=end_date,
                    checkpoint_service=collection_checkpoint,
                    timeframe=timeframe,
                    checkpoint_key=stream_key,
                    allow_empty_leading_chunks=options["allow_empty_leading_chunks"],
                    strict_session_coverage=not options["allow_sparse_sessions"],
                )
            except Exception as exc:
                if not options["continue_on_error"]:
                    raise CommandError(
                        f"Collection failed for {contract.provider_symbol}: "
                        f"{exc}"
                    ) from exc
                failed_contracts.append((contract.provider_symbol, str(exc)))
                self.stderr.write(
                    self.style.ERROR(
                        f"  Collection failed for {contract.provider_symbol}: {exc}"
                    )
                )
                continue

            self.stdout.write(
                f"  Chunks requested: {report.chunks_requested}"
            )
            self.stdout.write(
                f"  Candles received: {report.candles_received}"
            )
            self.stdout.write(f"  Inserted: {report.inserted}")
            self.stdout.write(f"  Updated: {report.updated}")
            self.stdout.write(f"  Skipped: {report.skipped}")
            self.stdout.write(
                f"  Rejected out of session: "
                f"{report.rejected_out_of_session}"
            )
            self.stdout.write(
                f"  Rejected invalid OHLC: {report.rejected_invalid_count}"
            )
            for rejected in report.rejected_invalid_details[:10]:
                self.stdout.write(
                    f"    timestamp={rejected['timestamp']} "
                    f"reason={rejected['reason']}"
                )
            if report.rejected_invalid_count > 10:
                self.stdout.write(
                    f"    ... {report.rejected_invalid_count - 10} more rejected"
                )
            self.stdout.write(
                f"  Candidate missing candles: "
                f"{report.candidate_missing_count}"
            )
            self.stdout.write(
                f"  First candle: {report.first_candle_at}"
            )
            self.stdout.write(
                f"  Last candle: {report.last_candle_at}"
            )

        if failed_contracts:
            summary = "; ".join(f"{sym}: {err}" for sym, err in failed_contracts)
            raise CommandError(
                f"Collection failed for {len(failed_contracts)} contract(s): {summary}"
            )

        self.stdout.write("")
        self.stdout.write(
            self.style.SUCCESS("Collection process completed.")
        )
