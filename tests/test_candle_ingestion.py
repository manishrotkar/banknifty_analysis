from datetime import datetime
from decimal import Decimal

from src.isoquant.candle_ingestion import (
    CandleRecordError,
    validate_candle_record,
)


def _candle():
    return {
        "provider_symbol": "NSE:NIFTYBANK-INDEX",
        "timeframe": "1",
        "timestamp": datetime(2026, 10, 19, 9, 15),
        "open_price": 55000,
        "high_price": 55100,
        "low_price": 54900,
        "close_price": 55050,
        "volume": 1000,
        "open_interest": 2000,
        "source": "FYERS",
    }


def test_valid_candle_is_normalized():
    result = validate_candle_record(_candle())
    assert result["timeframe"] == "1"
    assert result["open_price"] == Decimal("55000")
    assert result["source"] == "FYERS"


def test_rejects_high_below_open():
    record = _candle()
    record["high_price"] = 54950
    try:
        validate_candle_record(record)
    except CandleRecordError:
        return
    raise AssertionError("Expected invalid high price to be rejected")


def test_rejects_low_above_close():
    record = _candle()
    record["low_price"] = 55075
    try:
        validate_candle_record(record)
    except CandleRecordError:
        return
    raise AssertionError("Expected invalid low price to be rejected")


def test_rejects_negative_volume():
    record = _candle()
    record["volume"] = -1
    try:
        validate_candle_record(record)
    except CandleRecordError:
        return
    raise AssertionError("Expected negative volume to be rejected")


def test_rejects_missing_provider_symbol():
    record = _candle()
    record["provider_symbol"] = ""
    try:
        validate_candle_record(record)
    except CandleRecordError:
        return
    raise AssertionError("Expected missing symbol to be rejected")
