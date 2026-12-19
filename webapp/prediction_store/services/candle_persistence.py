
"""Persistence for validated 1-minute and 5-minute candles."""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from django.db import IntegrityError, transaction
from django.utils import timezone

from isoquant.candle_ingestion import validate_candle_record
from prediction_store.models import (
    PredictionFutureCandle,
    PredictionFutureCandle1m,
    PredictionFutureContract,
    PredictionIndexCandle,
    PredictionInstrument,
)

PREDICTION_DB = "prediction"


@dataclass(frozen=True)
class PredictionCandlePersistenceResult:
    inserted: int
    updated: int
    skipped: int


def _normalize_timeframe(timeframe: str) -> str:
    """Normalize supported timeframe names."""
    value = str(timeframe).strip().lower()

    if value in {"1", "1m"}:
        return "1m"

    if value in {"5", "5m"}:
        return "5m"

    raise ValueError(
        f"Unsupported timeframe: {timeframe}. "
        "Supported timeframes are 1m and 5m."
    )


def persist_prediction_candles(
    records: Sequence[Mapping[str, Any]],
    *,
    stream_type: str,
    provider_symbol: str,
    is_complete: bool = True,
    timeframe: str = "5m",
) -> PredictionCandlePersistenceResult:
    """
    Insert or reconcile validated prediction candles.

    Futures:
      1m -> PredictionFutureCandle1m
      5m -> PredictionFutureCandle

    Legacy index:
      5m -> PredictionIndexCandle

    All database access is restricted to the prediction database.
    Existing OI is preserved when the incoming record has no OI.
    Completed candles are never downgraded to provisional.
    """

    stream_type = stream_type.strip().lower()
    timeframe = _normalize_timeframe(timeframe)

    if stream_type not in {"index", "future"}:
        raise ValueError("stream_type must be 'index' or 'future'")

    if not provider_symbol or not provider_symbol.strip():
        raise ValueError("provider_symbol is required")

    # Validate the complete batch before database access.
    normalized = [
        validate_candle_record(record)
        for record in records
    ]

    seen = set()

    for item in normalized:
        if item["provider_symbol"] != provider_symbol:
            raise ValueError(
                "Record provider_symbol does not match stream"
            )

        item_timeframe = _normalize_timeframe(item["timeframe"])
        if item_timeframe != timeframe:
            if timeframe == "5m":
                raise ValueError(
                    "Only 5-minute candles are accepted when "
                    "timeframe='5m'"
                )

            raise ValueError(
                f"Record timeframe {item['timeframe']} does not match "
                f"requested timeframe {timeframe}"
            )

        if not timezone.is_aware(item["timestamp"]):
            raise ValueError(
                "Candle timestamp must be timezone-aware"
            )

        key = (item["provider_symbol"], item["timestamp"])

        if key in seen:
            raise ValueError(
                "Duplicate candle timestamp in batch"
            )

        seen.add(key)

    if not normalized:
        return PredictionCandlePersistenceResult(0, 0, 0)

    with transaction.atomic(using=PREDICTION_DB):

        if stream_type == "future":
            contract = (
                PredictionFutureContract.objects.using(PREDICTION_DB)
                .filter(provider_symbol=provider_symbol)
                .first()
            )

            if contract is None:
                raise ValueError(
                    "Registered prediction futures contract not found: "
                    f"{provider_symbol}"
                )

            model = (
                PredictionFutureCandle1m
                if timeframe == "1m"
                else PredictionFutureCandle
            )

            parent_field = "contract"
            parent = contract

        else:
            instrument = (
                PredictionInstrument.objects.using(PREDICTION_DB)
                .filter(
                    provider_symbol=provider_symbol,
                    is_active=True,
                )
                .first()
            )

            if instrument is None:
                raise ValueError(
                    "Active prediction index instrument not found: "
                    f"{provider_symbol}"
                )

            if timeframe != "5m":
                raise ValueError(
                    "Index cash-market candle persistence is disabled. "
                    "Only futures support 1m persistence."
                )

            model = PredictionIndexCandle
            parent_field = "instrument"
            parent = instrument

        inserted = 0
        updated = 0
        skipped = 0

        for item in normalized:
            defaults = {
                "open": item["open_price"],
                "high": item["high_price"],
                "low": item["low_price"],
                "close": item["close_price"],
                "volume": item["volume"],
                "source": item["source"],
                "is_complete": is_complete,
            }

            if stream_type == "future":
                defaults["open_interest"] = item["open_interest"]

            lookup = {
                parent_field: parent,
                "timestamp": item["timestamp"],
            }

            existing = (
                model.objects.using(PREDICTION_DB)
                .filter(**lookup)
                .first()
            )

            if existing is None:
                try:
                    # Use a savepoint so a duplicate-key race does not break
                    # the surrounding prediction-database transaction.
                    with transaction.atomic(using=PREDICTION_DB):
                        model.objects.using(PREDICTION_DB).create(
                            **lookup,
                            **defaults,
                        )
                    inserted += 1
                    continue

                except IntegrityError:
                    # Another collector may have inserted this exact candle.
                    # Only treat it as a race if the matching row now exists.
                    existing = (
                        model.objects.using(PREDICTION_DB)
                        .filter(**lookup)
                        .first()
                    )

                    if existing is None:
                        raise

            # Completed candles are immutable. Never overwrite historical
            # OHLCV, OI, source, or completion status.
            if existing.is_complete:
                skipped += 1
                continue

            changed_fields = []

            for field, value in defaults.items():

                # Never downgrade a completed candle.
                if (
                    field == "is_complete"
                    and existing.is_complete
                    and not value
                ):
                    continue

                # Do not erase stored OI when incoming OI is None.
                if (
                    field == "open_interest"
                    and value is None
                    and existing.open_interest is not None
                ):
                    continue

                if getattr(existing, field) != value:
                    setattr(existing, field, value)
                    changed_fields.append(field)

            if changed_fields:
                existing.save(
                    using=PREDICTION_DB,
                    update_fields=changed_fields,
                )
                updated += 1
            else:
                skipped += 1

    return PredictionCandlePersistenceResult(
        inserted=inserted,
        updated=updated,
        skipped=skipped,
    )
