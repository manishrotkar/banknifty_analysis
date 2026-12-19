"""Validation and normalization for historical OHLCV candles."""

from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping


class CandleRecordError(ValueError):
    """Raised when a historical candle is invalid."""


def _decimal(value: Any, field: str) -> Decimal:
    if value is None or isinstance(value, bool):
        raise CandleRecordError(f"{field} is required")

    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise CandleRecordError(f"{field} must be numeric") from None

    if not result.is_finite() or result < 0:
        raise CandleRecordError(f"{field} must be finite and non-negative")

    return result


def validate_candle_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one candle without accessing or writing to a database."""
    if not isinstance(record, Mapping):
        raise CandleRecordError("Candle must be a mapping")

    instrument = record.get("provider_symbol")
    if not isinstance(instrument, str) or not instrument.strip():
        raise CandleRecordError("provider_symbol is required")

    timeframe = record.get("timeframe")
    if not isinstance(timeframe, str) or not timeframe.strip():
        raise CandleRecordError("timeframe is required")

    timestamp = record.get("timestamp")
    if isinstance(timestamp, str):
        try:
            timestamp = datetime.fromisoformat(timestamp)
        except ValueError:
            raise CandleRecordError("timestamp must be ISO datetime") from None

    if not isinstance(timestamp, datetime):
        raise CandleRecordError("timestamp must be a datetime")

    prices = {
        field: _decimal(record.get(field), field)
        for field in ("open_price", "high_price", "low_price", "close_price")
    }

    if prices["high_price"] < max(
        prices["open_price"], prices["low_price"], prices["close_price"]
    ):
        raise CandleRecordError("high_price is below another candle price")

    if prices["low_price"] > min(
        prices["open_price"], prices["high_price"], prices["close_price"]
    ):
        raise CandleRecordError("low_price is above another candle price")

    result = {
        "provider_symbol": instrument.strip(),
        "timeframe": timeframe.strip().lower(),
        "timestamp": timestamp,
        **prices,
        "volume": record.get("volume"),
        "open_interest": record.get("open_interest"),
        "source": str(record.get("source", "FYERS")).strip().upper(),
    }

    for field in ("volume", "open_interest"):
        value = result[field]
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CandleRecordError(
                    f"{field} must be a non-negative integer or None"
                )

    if not result["source"]:
        raise CandleRecordError("source is required")

    return result
