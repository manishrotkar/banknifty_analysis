
from datetime import datetime, timedelta

from webapp.chain.timeframe_aggregation import IST, aggregate_candles


def test_daily_candle_uses_385_minutes_until_1540():
    start = datetime(2026, 10, 20, 9, 15, tzinfo=IST)

    candles = []
    for minute in range(385):
        timestamp = start + timedelta(minutes=minute)
        candles.append({
            "timestamp": timestamp,
            "open": 55000,
            "high": 55100,
            "low": 54900,
            "close": 55050,
            "volume": 100,
            "open_interest": 725000,
        })

    # A candle stamped 15:40 is outside the regular session.
    candles.append({
        "timestamp": datetime(2026, 10, 20, 15, 40, tzinfo=IST),
        "open": 55000,
        "high": 55100,
        "low": 54900,
        "close": 55050,
        "volume": 100,
        "open_interest": 725000,
    })

    result = aggregate_candles(candles, "1d")

    assert len(result) == 1
    assert result[0]["expected_minutes"] == 385
    assert result[0]["observed_minutes"] == 385
    assert result[0]["complete"] is True
