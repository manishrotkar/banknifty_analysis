
from datetime import timezone

from isoquant.fyers_candle_adapter import adapt_fyers_candles


def test_adapts_valid_six_field_fyers_candle():
    result = adapt_fyers_candles(
        {
            "s": "ok",
            "candles": [[1792401300, 55000, 55100, 54900, 55050, 1000]],
        },
        provider_symbol="NSE:NIFTYBANK-INDEX",
        timeframe="1",
    )

    assert len(result) == 1
    assert result[0]["open_price"] == 55000
    assert result[0]["high_price"] == 55100
    assert result[0]["low_price"] == 54900
    assert result[0]["close_price"] == 55050
    assert result[0]["volume"] == 1000
    assert result[0]["open_interest"] is None
    assert result[0]["timestamp"].tzinfo == timezone.utc


def test_adapts_seven_field_fyers_candle_with_open_interest():
    result = adapt_fyers_candles(
        {
            "s": "ok",
            "candles": [[1792401300, 55000, 55100, 54900, 55050, 1000, 725000]],
        },
        provider_symbol="NSE:NIFTYBANK-INDEX",
        timeframe="1",
    )

    assert len(result) == 1
    assert result[0]["volume"] == 1000
    assert result[0]["open_interest"] == 725000


def test_rejects_invalid_fyers_response():
    try:
        adapt_fyers_candles(
            {"s": "error", "candles": []},
            provider_symbol="NSE:NIFTYBANK-INDEX",
            timeframe="1",
        )
    except ValueError:
        return

    raise AssertionError("Expected invalid response to be rejected")


def test_rejects_invalid_candle_length():
    try:
        adapt_fyers_candles(
            {
                "s": "ok",
                "candles": [[1792401300, 55000, 55100, 54900, 55050]],
            },
            provider_symbol="NSE:NIFTYBANK-INDEX",
            timeframe="1",
        )
    except ValueError:
        return

    raise AssertionError("Expected invalid candle length to be rejected")


def test_rejects_duplicate_candle_timestamps():
    candle = [1792401300, 55000, 55100, 54900, 55050, 1000]

    try:
        adapt_fyers_candles(
            {"s": "ok", "candles": [candle, candle]},
            provider_symbol="NSE:NIFTYBANK-INDEX",
            timeframe="1",
        )
    except ValueError:
        return

    raise AssertionError("Expected duplicate timestamps to be rejected")

def test_skips_invalid_candle_when_skip_mode_enabled():
    rejected = []

    result = adapt_fyers_candles(
        {
            "s": "ok",
            "candles": [
                [1792401300, 55000, 55100, 54900, 55050, 1000],
                # Invalid: low is greater than open.
                [1792401360, 55000, 55100, 55050, 55075, 1000],
            ],
        },
        provider_symbol="NSE:NIFTYBANK-INDEX",
        timeframe="1",
        skip_invalid_candles=True,
        rejected_candles=rejected,
    )

    assert len(result) == 1
    assert len(rejected) == 1
    assert rejected[0]["index"] == 1
    assert "low_price" in rejected[0]["reason"]


def test_strict_mode_still_rejects_invalid_candle():
    try:
        adapt_fyers_candles(
            {
                "s": "ok",
                "candles": [
                    [1792401300, 55000, 55100, 55050, 55075, 1000],
                ],
            },
            provider_symbol="NSE:NIFTYBANK-INDEX",
            timeframe="1",
        )
    except Exception as exc:
        assert "low_price" in str(exc)
        return

    raise AssertionError("Expected invalid candle to be rejected")