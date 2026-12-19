
"""Insert-only persistence for validated historical candles."""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .candle_ingestion import validate_candle_record


@dataclass(frozen=True)
class CandlePersistenceResult:
    inserted: int
    updated: int
    skipped: int


def persist_candle_records(
    records: Sequence[Mapping[str, Any]],
    provider: str = "FYERS",
    exchange: str = "NSE",
) -> CandlePersistenceResult:
    """Insert new candles and never modify an existing candle."""
    from django.db import transaction
    from chain.models import HistoricalCandle, MarketInstrument

    # Validate the entire batch before accessing the database.
    normalized = [validate_candle_record(record) for record in records]

    # Reject duplicate instrument/timeframe/timestamp keys in one batch.
    seen = set()
    for item in normalized:
        key = (
            item["provider_symbol"],
            item["timeframe"],
            item["timestamp"],
        )
        if key in seen:
            raise ValueError("Duplicate candle key in batch")
        seen.add(key)

    inserted = skipped = 0

    with transaction.atomic():
        for item in normalized:
            instrument = MarketInstrument.objects.filter(
                provider=provider.upper(),
                exchange=exchange.upper(),
                provider_symbol=item["provider_symbol"],
            ).first()

            if instrument is None:
                raise ValueError(
                    "Instrument not found: " + item["provider_symbol"]
                )

            # Existing timestamps are deliberately left untouched,
            # regardless of differences in incoming values.
            _, created = HistoricalCandle.objects.get_or_create(
                instrument=instrument,
                timeframe=item["timeframe"],
                timestamp=item["timestamp"],
                defaults={
                    "open_price": item["open_price"],
                    "high_price": item["high_price"],
                    "low_price": item["low_price"],
                    "close_price": item["close_price"],
                    "volume": item["volume"],
                    "open_interest": item["open_interest"],
                    "source": item["source"],
                },
            )

            if created:
                inserted += 1
            else:
                skipped += 1

    return CandlePersistenceResult(
        inserted=inserted,
        updated=0,
        skipped=skipped,
    )
