import math
import unittest
from datetime import date, datetime, timezone
from decimal import Decimal

from scripts.import_futures_history import (
    integer_or_none, parse_expiry, parse_timestamp, validate_row,
)


def good_row(**overrides):
    row = {
        "underlying": "SBIN",
        "symbol": "NSE:SBIN26OCTFUT",
        "expiry": "2026-10-27",
        "datetime": "2026-10-12T09:15:00+05:30",
        "open": 963.9,
        "high": 965.0,
        "low": 960.85,
        "close": 960.9,
        "volume": 22500.0,
        "open_interest": 99440250.0,
    }
    row.update(overrides)
    return row


class ImportValidationTests(unittest.TestCase):
    def test_valid_row_normalizes_timestamp_to_utc(self):
        result = validate_row(good_row())
        self.assertEqual(result["underlying"], "SBIN")
        self.assertEqual(result["expiry"], date(2026, 10, 27))
        self.assertEqual(result["timestamp"].tzinfo, timezone.utc)
        self.assertEqual(result["volume"], 22500)

    def test_rejects_invalid_ohlc(self):
        with self.assertRaisesRegex(ValueError, "invalid OHLC"):
            validate_row(good_row(high=962.7, open=963.9))

    def test_rejects_malformed_expiry(self):
        with self.assertRaisesRegex(ValueError, "expiry is not"):
            validate_row(good_row(expiry="2026-10-05T09:20:00+05:30"))

    def test_rejects_non_finite_price(self):
        with self.assertRaisesRegex(ValueError, "not finite"):
            validate_row(good_row(close=float("nan")))

    def test_rejects_fractional_volume(self):
        with self.assertRaisesRegex(ValueError, "fractional"):
            validate_row(good_row(volume=12.5))

    def test_rejects_negative_oi(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            validate_row(good_row(open_interest=-1))

    def test_rejects_non_target(self):
        with self.assertRaisesRegex(ValueError, "unsupported underlying"):
            validate_row(good_row(underlying="RELIANCE"))

    def test_integer_or_none(self):
        self.assertIsNone(integer_or_none(None, "volume"))
        self.assertEqual(integer_or_none(12.0, "volume"), 12)
        with self.assertRaises(ValueError):
            integer_or_none(12.1, "volume")

    def test_naive_timestamp_is_assumed_india_time(self):
        value = parse_timestamp("2026-10-12T09:15:00")
        self.assertEqual(value.hour, 3)
        self.assertEqual(value.minute, 45)
        self.assertEqual(value.tzinfo, timezone.utc)


if __name__ == "__main__":
    unittest.main()
