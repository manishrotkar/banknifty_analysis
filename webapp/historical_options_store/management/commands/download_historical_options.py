from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import time

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone as django_timezone

from chain.fyers_client import (
    FyersReadOnlyClient,
    DataSourceError,
    _wait_for_fyers_request_slot,
    _is_rate_limit_error,
)

from historical_options_store.models import (
    HistoricalOptionContract,
    HistoricalOptionCandle,
    HistoricalOptionRequest,
)


DB = "historical_options"
CHUNK_DAYS = 100
REQUEST_PAUSE_SECONDS = 1
MAX_RETRIES = 3


def decimal_value(value):
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"Invalid numeric candle value: {value!r}")


def optional_integer(value):
    if value is None or value == "":
        return None
    return int(value)


def parse_candle(row, contract, resolution):
    if not isinstance(row, (list, tuple)) or len(row) < 6:
        raise ValueError("Invalid F&O candle row: expected at least 6 fields")

    epoch = int(row[0])
    timestamp = datetime.fromtimestamp(epoch, tz=timezone.utc)

    values = list(row) + [None] * max(0, 12 - len(row))

    return HistoricalOptionCandle(
        contract=contract,
        resolution=resolution,
        timestamp_epoch=epoch,
        timestamp=timestamp,
        open=decimal_value(values[1]),
        high=decimal_value(values[2]),
        low=decimal_value(values[3]),
        close=decimal_value(values[4]),
        volume=optional_integer(values[5]),
        open_interest=optional_integer(values[6]),
        implied_volatility=decimal_value(values[7]),
        delta=decimal_value(values[8]),
        gamma=decimal_value(values[9]),
        theta=decimal_value(values[10]),
        vega=decimal_value(values[11]),
    )


def contract_chunks(contract):
    start = contract.request_from
    end = contract.request_to

    while start <= end:
        chunk_end = min(
            start + timedelta(days=CHUNK_DAYS - 1),
            end,
        )
        yield start, chunk_end
        start = chunk_end + timedelta(days=1)


class Command(BaseCommand):
    help = (
        "Download expired F&O historical candles into the separate "
        "historical_options database."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Actually call FYERS and save historical candles.",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Maximum number of contracts to process.",
        )
        parser.add_argument(
            "--contract",
            type=str,
            default=None,
            help="Process one exact option symbol.",
        )
        parser.add_argument(
            "--retry-failed",
            action="store_true",
            help="Include contracts previously marked failed.",
        )
        parser.add_argument(
            "--retry-no-data",
            action="store_true",
            help="Retry contracts previously marked no_data.",
        )
        parser.add_argument(
            "--offset",
            type=int,
            default=0,
            help="Skip this many eligible contracts before applying --limit.",
        )
        parser.add_argument(
            "--max-chunks",
            type=int,
            default=None,
            help="Maximum number of seven-day chunks per contract.",
        )

    def handle(self, *args, **options):
        execute = options["execute"]
        limit = options["limit"]
        symbol = options["contract"]
        retry_failed = options["retry_failed"]
        retry_no_data = options["retry_no_data"]
        offset = options["offset"]
        max_chunks = options["max_chunks"]

        if retry_failed and retry_no_data:
            raise CommandError("Use only one of --retry-failed or --retry-no-data.")
        if offset < 0:
            raise CommandError("--offset cannot be negative")
        if limit is not None and limit < 1:
            raise CommandError("--limit must be at least 1")
        if max_chunks is not None and max_chunks < 1:
            raise CommandError("--max-chunks must be at least 1")

        if retry_no_data:
            statuses = [HistoricalOptionContract.Status.NO_DATA]
        else:
            statuses = [HistoricalOptionContract.Status.PENDING]
            if retry_failed:
                statuses.append(HistoricalOptionContract.Status.FAILED)

        contracts = (
            HistoricalOptionContract.objects.using(DB)
            .filter(status__in=statuses)
            .order_by("underlying_symbol", "expiry_date", "option_symbol")
        )

        if symbol:
            contracts = contracts.filter(option_symbol=symbol)

        if offset:
            contracts = contracts[offset:]

        if limit is not None:
            contracts = contracts[:limit]

        contracts = list(contracts)

        if not contracts:
            self.stdout.write(self.style.WARNING("No eligible contracts found."))
            return

        max_chunks = options["max_chunks"]
        total_chunks = sum(
            min(
                sum(1 for _ in contract_chunks(contract)),
                max_chunks if max_chunks is not None else 10**9,
            )
            for contract in contracts
        )

        self.stdout.write(f"Database: {DB}")
        self.stdout.write(f"Contracts selected: {len(contracts)}")
        self.stdout.write(f"Potential chunks: {total_chunks}")
        self.stdout.write(f"Chunk size: {CHUNK_DAYS} calendar days")
        self.stdout.write(f"Pause between API requests: {REQUEST_PAUSE_SECONDS}s")
        self.stdout.write(f"Execute mode: {execute}")

        if not execute:
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY. No API calls or database writes performed. "
                    "Use --execute to start downloading."
                )
            )
            for contract in contracts[:10]:
                chunks = list(contract_chunks(contract))
                self.stdout.write(
                    f"{contract.option_symbol}: {len(chunks)} chunks "
                    f"({chunks[0][0]} to {chunks[-1][1]})"
                )
            return

        client = FyersReadOnlyClient()
        if not client.available:
            raise CommandError(
                "FYERS credentials are unavailable. No download started."
            )

        sdk = client._client()
        self.last_request_started = None

        for index, contract in enumerate(contracts, start=1):
            self.stdout.write(
                f"\n[{index}/{len(contracts)}] {contract.option_symbol}"
            )
            self.current_max_chunks = max_chunks
            self.process_contract(sdk, contract, retry_no_data=retry_no_data)

        self.stdout.write(self.style.SUCCESS("Selected contract batch finished."))

    def pace_request(self):
        now = time.monotonic()

        if self.last_request_started is not None:
            elapsed = now - self.last_request_started
            remaining = REQUEST_PAUSE_SECONDS - elapsed
            if remaining > 0:
                time.sleep(remaining)

        _wait_for_fyers_request_slot()
        self.last_request_started = time.monotonic()

    def completed_chunk(self, contract, start, end, retry_no_data=False):
        completed_statuses = [HistoricalOptionRequest.Status.SUCCEEDED]
        if not retry_no_data:
            completed_statuses.append(HistoricalOptionRequest.Status.NO_DATA)

        return HistoricalOptionRequest.objects.using(DB).filter(
            contract_id=contract.pk,
            resolution=contract.resolution,
            range_from=start,
            range_to=end,
            status__in=completed_statuses,
        ).exists()

    def process_contract(self, sdk, contract, retry_no_data=False):
        received_total = 0
        inserted_total = 0
        failed_chunks = 0
        completed_chunks = 0
        total_chunks = 0

        for start, end in contract_chunks(contract):
            if (
                self.current_max_chunks is not None
                and total_chunks >= self.current_max_chunks
            ):
                break
            total_chunks += 1

            if self.completed_chunk(
                contract, start, end, retry_no_data=retry_no_data
            ):
                completed_chunks += 1
                self.stdout.write(f"  SKIP completed: {start} to {end}")
                continue

            request_log = HistoricalOptionRequest.objects.using(DB).create(
                contract=contract,
                resolution=contract.resolution,
                range_from=start,
                range_to=end,
                status=HistoricalOptionRequest.Status.RUNNING,
                started_at=django_timezone.now(),
            )

            contract.attempts += 1
            contract.last_attempt_at = django_timezone.now()
            contract.save(
                using=DB,
                update_fields=["attempts", "last_attempt_at", "updated_at"],
            )

            payload = {
                "symbol": contract.option_symbol,
                "resolution": contract.resolution,
                "date_format": 1,
                "range_from": start.isoformat(),
                "range_to": end.isoformat(),
                "include_oi": 1,
                "include_greeks": 1,
            }

            response = None
            last_error = ""

            for attempt in range(MAX_RETRIES + 1):
                try:
                    self.pace_request()
                    response = sdk.fno_historical_data(payload)

                    if _is_rate_limit_error(data=response):
                        raise DataSourceError(
                            "FYERS rate limit response (HTTP/API 429)"
                        )

                    # FYERS s=no_data is a valid empty result, not an API failure.
                    if isinstance(response, dict) and response.get("s") == "no_data":
                        response = {
                            **response,
                            "candles": [],
                        }
                    else:
                        response = FyersReadOnlyClient._require_ok(
                            response,
                            "F&O historical data",
                        )
                    break

                except Exception as exc:
                    last_error = (
                        f"{type(exc).__name__}: {str(exc)[:500]}"
                    )

                    if _is_rate_limit_error(exc=exc) or "429" in last_error:
                        if attempt < MAX_RETRIES:
                            delay = (2, 4, 8)[attempt]
                            self.stdout.write(
                                f"  Rate limited; retry {attempt + 1} "
                                f"after {delay}s"
                            )
                            time.sleep(delay)
                            continue

                    response = None
                    break

            if response is None:
                failed_chunks += 1
                request_log.status = HistoricalOptionRequest.Status.FAILED
                request_log.error_details = last_error or "Unknown API error"
                request_log.completed_at = django_timezone.now()
                request_log.save(
                    using=DB,
                    update_fields=[
                        "status", "error_details", "completed_at"
                    ],
                )
                contract.last_error = request_log.error_details
                contract.save(using=DB, update_fields=["last_error", "updated_at"])
                self.stderr.write(
                    self.style.ERROR(f"  FAILED {start} to {end}: {last_error}")
                )
                continue

            candles = response.get("candles") or []
            if not isinstance(candles, list):
                raise CommandError(
                    f"Unexpected candles response for {contract.option_symbol}"
                )

            request_log.response_code = str(response.get("code", ""))
            request_log.response_message = str(
                response.get("message", response.get("s", ""))
            )[:1000]
            request_log.candles_received = len(candles)

            if not candles:
                request_log.status = HistoricalOptionRequest.Status.NO_DATA
                request_log.completed_at = django_timezone.now()
                request_log.save(
                    using=DB,
                    update_fields=[
                        "status", "response_code", "response_message",
                        "candles_received", "completed_at",
                    ],
                )
                completed_chunks += 1
                self.stdout.write(f"  NO DATA: {start} to {end}")
                continue

            parsed = [
                parse_candle(row, contract, contract.resolution)
                for row in candles
            ]

            # Deduplicate timestamps within the provider response first.
            unique_by_epoch = {}
            for item in parsed:
                unique_by_epoch.setdefault(item.timestamp_epoch, item)

            # Lock this contract so concurrent downloader processes cannot
            # insert the same contract's chunks simultaneously.
            with transaction.atomic(using=DB):
                HistoricalOptionContract.objects.using(DB).select_for_update().get(
                    pk=contract.pk
                )

                unique_epochs = list(unique_by_epoch)
                existing_epochs = set(
                    HistoricalOptionCandle.objects.using(DB)
                    .filter(
                        contract_id=contract.pk,
                        resolution=contract.resolution,
                        timestamp_epoch__in=unique_epochs,
                    )
                    .values_list("timestamp_epoch", flat=True)
                )

                new_candles = [
                    item
                    for epoch, item in unique_by_epoch.items()
                    if epoch not in existing_epochs
                ]

                if new_candles:
                    HistoricalOptionCandle.objects.using(DB).bulk_create(
                        new_candles,
                        batch_size=1000,
                        ignore_conflicts=True,
                    )

                # Contract row locking serializes this downloader's writes
                # for the same contract. Existing rows are never updated.
                inserted_count = len(new_candles)

                request_log.status = HistoricalOptionRequest.Status.SUCCEEDED
                request_log.candles_inserted = inserted_count
                request_log.candles_duplicated = (
                    len(parsed) - inserted_count
                )
                request_log.completed_at = django_timezone.now()
                request_log.save(
                    using=DB,
                    update_fields=[
                        "status", "response_code", "response_message",
                        "candles_received", "candles_inserted",
                        "candles_duplicated", "completed_at",
                    ],
                )

            received_total += len(parsed)
            inserted_total += request_log.candles_inserted
            completed_chunks += 1

            self.stdout.write(
                f"  OK {start} to {end}: received={len(parsed)}, "
                f"inserted={request_log.candles_inserted}, "
                f"duplicates={request_log.candles_duplicated}"
            )

        contract.candles_received += received_total

        if failed_chunks:
            contract.status = HistoricalOptionContract.Status.FAILED
        elif completed_chunks == total_chunks:
            has_candles = HistoricalOptionCandle.objects.using(DB).filter(
                contract_id=contract.pk,
                resolution=contract.resolution,
            ).exists()
            contract.status = (
                HistoricalOptionContract.Status.DOWNLOADED
                if has_candles
                else HistoricalOptionContract.Status.NO_DATA
            )

        if not failed_chunks:
            contract.last_error = ""

        contract.save(
            using=DB,
            update_fields=[
                "status", "candles_received", "last_error", "updated_at"
            ],
        )

        self.stdout.write(
            f"  CONTRACT RESULT: status={contract.status}, "
            f"received_this_run={received_total}, inserted_this_run={inserted_total}, "
            f"completed_chunks={completed_chunks}/{total_chunks}, "
            f"failed_chunks={failed_chunks}"
        )
