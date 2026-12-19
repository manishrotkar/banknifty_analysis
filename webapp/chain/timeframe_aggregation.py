"""Read-only aggregation of 1-minute candles into NSE market timeframes."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

TIMEFRAME_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "1d": 375,
}

SESSION_OPEN_MINUTE = 9 * 60 + 15
SESSION_CLOSE_MINUTE = 15 * 60 + 40


def aggregate_candles(candles, timeframe):
    """Aggregate chronological 1-minute candles for one futures contract.

    Intraday buckets are anchored at 09:15 IST. Daily bars use the
    local trading date. Returned timestamps are timezone-aware IST.

    A candle is complete only when its expected interval has ended
    and every expected minute is present.
    """
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError("Unsupported timeframe")

    rows = sorted(candles, key=lambda row: row["timestamp"])

    for row in rows:
        timestamp = row["timestamp"]
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Candle timestamps must be timezone-aware")

    now = datetime.now(IST)

    # Preserve raw 1-minute records, adding consistent metadata.
    if timeframe == "1m":
        result = []

        for row in rows:
            candle = dict(row)
            timestamp = row["timestamp"].astimezone(IST)
            candle["timestamp"] = timestamp
            candle["expected_minutes"] = 1
            candle["observed_minutes"] = 1
            candle["complete"] = timestamp + timedelta(minutes=1) <= now
            result.append(candle)

        return result

    buckets = {}

    for row in rows:
        timestamp = row["timestamp"].astimezone(IST)
        minute_of_day = timestamp.hour * 60 + timestamp.minute

        # Aggregated bars include only the regular NSE trading session.
        if not SESSION_OPEN_MINUTE <= minute_of_day < SESSION_CLOSE_MINUTE:
            continue

        elapsed = minute_of_day - SESSION_OPEN_MINUTE

        if timeframe == "1d":
            key = timestamp.date()
            bucket_start = timestamp.replace(
                hour=9, minute=15, second=0, microsecond=0
            )
        else:
            width = TIMEFRAME_MINUTES[timeframe]
            bucket_index = elapsed // width
            key = (timestamp.date(), bucket_index)
            bucket_start = timestamp.replace(
                hour=9, minute=15, second=0, microsecond=0
            ) + timedelta(minutes=bucket_index * width)

        if key not in buckets:
            buckets[key] = {
                "timestamp": bucket_start,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": 0,
                "_has_volume": False,
                "open_interest": row.get("open_interest"),
                "_minutes": set(),
            }

        bucket = buckets[key]
        bucket["high"] = max(bucket["high"], float(row["high"]))
        bucket["low"] = min(bucket["low"], float(row["low"]))
        bucket["close"] = float(row["close"])
        bucket["open_interest"] = row.get("open_interest")

        volume = row.get("volume")
        if volume is not None:
            bucket["volume"] += volume
            bucket["_has_volume"] = True

        # Minute-of-day positions let us detect gaps within each bucket.
        bucket["_minutes"].add(minute_of_day)

    result = []

    for bucket in sorted(buckets.values(), key=lambda item: item["timestamp"]):
        start = bucket["timestamp"]
        start_minute = start.hour * 60 + start.minute

        if timeframe == "1d":
            expected = SESSION_CLOSE_MINUTE - SESSION_OPEN_MINUTE
            bucket_end = start.replace(
                hour=15, minute=40, second=0, microsecond=0
            )
            expected_start = SESSION_OPEN_MINUTE
        else:
            width = TIMEFRAME_MINUTES[timeframe]
            expected = min(width, SESSION_CLOSE_MINUTE - start_minute)
            bucket_end = start + timedelta(minutes=expected)
            expected_start = start_minute

        expected_minutes = set(
            range(expected_start, expected_start + expected)
        )
        observed_minutes = bucket["_minutes"]

        bucket["expected_minutes"] = expected
        bucket["observed_minutes"] = len(observed_minutes)
        bucket["complete"] = (
            observed_minutes == expected_minutes and bucket_end <= now
        )

        if not bucket["_has_volume"]:
            bucket["volume"] = None

        bucket.pop("_minutes")
        bucket.pop("_has_volume")
        result.append(bucket)

    return result
