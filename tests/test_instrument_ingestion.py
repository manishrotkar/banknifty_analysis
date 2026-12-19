from datetime import date

from src.isoquant.instrument_ingestion import (
    InstrumentRecordError,
    validate_instrument_record,
    validate_instrument_records,
)


def _index_record():
    return {
        "provider": "fyers",
        "exchange": "nse",
        "symbol": "banknifty",
        "provider_symbol": "NSE:NIFTYBANK-INDEX",
        "instrument_type": "INDEX",
    }


def test_normalizes_index_and_preserves_unknown_metadata():
    result = validate_instrument_record(_index_record())
    assert result["provider"] == "FYERS"
    assert result["exchange"] == "NSE"
    assert result["symbol"] == "BANKNIFTY"
    assert result["lot_size"] is None
    assert result["strike_step"] is None


def test_accepts_valid_option_metadata():
    record = {
        "provider": "fyers",
        "exchange": "nse",
        "symbol": "BANKNIFTY",
        "provider_symbol": "NSE:BANKNIFTY26OCT55000CE",
        "instrument_type": "option",
        "underlying_symbol": "banknifty",
        "expiry_date": "2026-10-29",
        "strike_price": "55000",
        "option_type": "ce",
        "lot_size": 35,
    }
    result = validate_instrument_record(record)
    assert result["option_type"] == "CE"
    assert result["underlying_symbol"] == "BANKNIFTY"
    assert result["expiry_date"] == date(2026, 10, 29)
    assert result["strike_price"] == 55000
    assert result["lot_size"] == 35


def test_rejects_non_positive_lot_size():
    record = _index_record()
    record["lot_size"] = 0
    try:
        validate_instrument_record(record)
    except InstrumentRecordError:
        return
    raise AssertionError("Expected invalid lot size to be rejected")


def test_rejects_option_missing_expiry():
    record = _index_record()
    record.update({
        "instrument_type": "OPTION",
        "underlying_symbol": "BANKNIFTY",
        "strike_price": 55000,
        "option_type": "CE",
    })
    try:
        validate_instrument_record(record)
    except InstrumentRecordError:
        return
    raise AssertionError("Expected option without expiry to be rejected")


def test_rejects_verified_metadata_without_source():
    record = _index_record()
    record["metadata_verified"] = True
    try:
        validate_instrument_record(record)
    except InstrumentRecordError:
        return
    raise AssertionError("Expected missing metadata source to be rejected")


def test_rejects_duplicate_provider_exchange_symbol():
    record = _index_record()
    try:
        validate_instrument_records([record, record.copy()])
    except InstrumentRecordError:
        return
    raise AssertionError("Expected duplicate instruments to be rejected")


def test_allows_distinct_provider_symbols():
    first = _index_record()
    second = _index_record()
    second["symbol"] = "NIFTY"
    second["provider_symbol"] = "NSE:NIFTY50-INDEX"
    result = validate_instrument_records([first, second])
    assert len(result) == 2
