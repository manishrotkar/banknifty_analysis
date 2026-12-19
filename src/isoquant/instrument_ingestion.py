"""Validation helpers for market instrument metadata. No network or database writes."""

from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping


class InstrumentRecordError(ValueError):
    """Raised when an instrument metadata record is invalid."""


_ALLOWED_TYPES = {"INDEX", "EQUITY", "FUTURE", "OPTION"}
_ALLOWED_OPTION_TYPES = {"CE", "PE"}


def _required_text(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if value is None or not str(value).strip():
        raise InstrumentRecordError(
            "Missing required field: " + field
        )
    return str(value).strip()


def _optional_positive_int(value: Any, field: str) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise InstrumentRecordError(
            "Invalid integer for " + field
        ) from None
    if not number.is_finite() or number != number.to_integral_value() or number <= 0:
        raise InstrumentRecordError(
            field + " must be a positive integer"
        )
    return int(number)


def _optional_positive_decimal(value: Any, field: str) -> Decimal | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise InstrumentRecordError(
            "Invalid decimal for " + field
        ) from None
    if not number.is_finite() or number <= 0:
        raise InstrumentRecordError(
            field + " must be a positive number"
        )
    return number


def _optional_date(value: Any) -> date | None:
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise InstrumentRecordError(
            "expiry_date must use YYYY-MM-DD format"
        ) from None


def validate_instrument_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one instrument record without persisting it."""
    if not isinstance(record, Mapping):
        raise InstrumentRecordError("Record must be a mapping")

    provider = _required_text(record, "provider").upper()
    exchange = _required_text(record, "exchange").upper()
    symbol = _required_text(record, "symbol").upper()
    provider_symbol = _required_text(record, "provider_symbol")
    instrument_type = _required_text(record, "instrument_type").upper()

    if instrument_type not in _ALLOWED_TYPES:
        raise InstrumentRecordError("Unsupported instrument_type")

    lot_size = _optional_positive_int(record.get("lot_size"), "lot_size")
    strike_step = _optional_positive_decimal(
        record.get("strike_step"), "strike_step"
    )
    strike_price = _optional_positive_decimal(
        record.get("strike_price"), "strike_price"
    )
    expiry_date = _optional_date(record.get("expiry_date"))

    underlying_value = record.get("underlying_symbol")
    underlying_symbol = (
        str(underlying_value).strip().upper()
        if underlying_value is not None and str(underlying_value).strip()
        else None
    )

    option_value = record.get("option_type")
    option_type = (
        str(option_value).strip().upper()
        if option_value is not None and str(option_value).strip()
        else None
    )

    if instrument_type == "OPTION":
        if not underlying_symbol:
            raise InstrumentRecordError(
                "Options require underlying_symbol"
            )
        if expiry_date is None:
            raise InstrumentRecordError("Options require expiry_date")
        if strike_price is None:
            raise InstrumentRecordError("Options require strike_price")
        if option_type not in _ALLOWED_OPTION_TYPES:
            raise InstrumentRecordError("Option type must be CE or PE")

    verified = record.get("metadata_verified", False)
    if not isinstance(verified, bool):
        raise InstrumentRecordError("metadata_verified must be boolean")

    source_value = record.get("metadata_source")
    metadata_source = (
        str(source_value).strip()
        if source_value is not None and str(source_value).strip()
        else None
    )
    if verified and not metadata_source:
        raise InstrumentRecordError(
            "Verified metadata requires metadata_source"
        )

    return {
        "provider": provider,
        "exchange": exchange,
        "symbol": symbol,
        "instrument_type": instrument_type,
        "provider_symbol": provider_symbol,
        "underlying_symbol": underlying_symbol,
        "expiry_date": expiry_date,
        "strike_price": strike_price,
        "option_type": option_type,
        "lot_size": lot_size,
        "strike_step": strike_step,
        "is_active": bool(record.get("is_active", True)),
        "metadata_verified": verified,
        "metadata_source": metadata_source,
    }


def validate_instrument_records(
    records: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate a batch and reject duplicate provider/exchange symbols."""
    normalized = []
    seen = set()

    for record in records:
        item = validate_instrument_record(record)
        key = (
            item["provider"],
            item["exchange"],
            item["provider_symbol"],
        )
        if key in seen:
            raise InstrumentRecordError(
                "Duplicate provider/exchange/provider_symbol in batch"
            )
        seen.add(key)
        normalized.append(item)

    return normalized
