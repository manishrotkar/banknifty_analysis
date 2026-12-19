"""Convert Fyers historical candle arrays to validated project records."""

from datetime import datetime, timezone
from typing import Any, Mapping

from .candle_ingestion import CandleRecordError, validate_candle_record


def adapt_fyers_candles(
    response: Mapping[str, Any],
    *,
    provider_symbol: str,
    timeframe: str,
    skip_invalid_candles: bool = False,
    rejected_candles: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Convert a successful Fyers history response into validated candles.

    By default, validation remains strict: an invalid candle raises an error.

    If skip_invalid_candles=True, individual candles that fail record
    validation are skipped. Their index, timestamp, and reason are appended
    to rejected_candles when a list is supplied.

    Malformed candle structures, invalid timestamps, and duplicate timestamps
    remain errors because they may indicate a corrupted provider response.
    """
    if not isinstance(response, Mapping) or response.get("s") != "ok":
        raise ValueError("Fyers history response is not successful")

    candles = response.get("candles")
    if not isinstance(candles, list):
        raise ValueError("Fyers response must contain a candles list")

    records: list[dict[str, Any]] = []
    seen = set()

    for index, candle in enumerate(candles):
        if not isinstance(candle, (list, tuple)) or len(candle) not in (6, 7):
            raise ValueError(f"Invalid Fyers candle at index {index}")

        timestamp, open_price, high, low, close, volume = candle[:6]
        open_interest = candle[6] if len(candle) == 7 else None

        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
        ):
            raise ValueError(f"Invalid candle timestamp at index {index}")

        try:
            dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ValueError(
                f"Invalid candle timestamp at index {index}"
            ) from None

        key = (provider_symbol.strip(), timeframe.strip().lower(), dt)

        if key in seen:
            raise ValueError(f"Duplicate candle timestamp at index {index}")

        try:
            record = validate_candle_record({
                "provider_symbol": provider_symbol,
                "timeframe": timeframe,
                "timestamp": dt,
                "open_price": open_price,
                "high_price": high,
                "low_price": low,
                "close_price": close,
                "volume": volume,
                "open_interest": open_interest,
                "source": "FYERS",
            })
        except CandleRecordError as exc:
            if not skip_invalid_candles:
                raise

            if rejected_candles is not None:
                rejected_candles.append({
                    "index": index,
                    "timestamp": dt.isoformat(),
                    "reason": str(exc),
                })

            continue

        seen.add(key)
        records.append(record)

    return records