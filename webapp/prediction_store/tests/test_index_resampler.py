from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
from django.test import SimpleTestCase

from prediction_store.management.commands.resample_prediction_candles import (
    build_index_rows,
)
from prediction_store.models import PredictionInstrument


IST = ZoneInfo("Asia/Kolkata")


class IndexResamplerTests(SimpleTestCase):

    def setUp(self):
        self.instrument = PredictionInstrument(
            symbol="BANKNIFTY",
            exchange="NSE",
            instrument_type=PredictionInstrument.INDEX,
            provider_symbol="NSE:NIFTYBANK-INDEX",
        )

    def make_session(self, missing_timestamp=None):
        timestamps = pd.date_range(
            "2026-11-16 09:15",
            periods=75,
            freq="5min",
            tz=IST,
        )

        if missing_timestamp is not None:
            timestamps = timestamps.delete(missing_timestamp)

        values = range(100, 100 + len(timestamps))

        return pd.DataFrame(
            {
                "open": [float(v) for v in values],
                "high": [float(v + 5) for v in values],
                "low": [float(v - 5) for v in values],
                "close": [float(v + 2) for v in values],
                "volume": [100] * len(timestamps),
            },
            index=timestamps,
        )

    def test_complete_session_aggregation(self):
        df = self.make_session()
        rows = build_index_rows(self.instrument, df)

        counts = {}
        for row in rows:
            counts[row.timeframe] = counts.get(row.timeframe, 0) + 1

        self.assertEqual(counts["5m"], 75)
        self.assertEqual(counts["15m"], 25)
        self.assertEqual(counts["1h"], 7)
        self.assertEqual(counts["1d"], 1)

        self.assertTrue(all(row.is_complete for row in rows))
        self.assertTrue(all(row.open_interest is None for row in rows))

        final_hour = next(
            row for row in rows
            if row.timeframe == "1h"
            and row.timestamp.astimezone(IST).hour == 15
        )
        self.assertEqual(final_hour.source_candle_count, 3)
        self.assertTrue(final_hour.is_complete)

        daily = next(row for row in rows if row.timeframe == "1d")
        self.assertEqual(daily.source_candle_count, 75)
        self.assertTrue(daily.is_complete)

    def test_missing_source_candle_marks_aggregates_incomplete(self):
        # Remove the 15:20 IST candle.
        df = self.make_session(missing_timestamp=73)
        rows = build_index_rows(self.instrument, df)

        final_15m = next(
            row for row in rows
            if row.timeframe == "15m"
            and row.timestamp.astimezone(IST).hour == 15
            and row.timestamp.astimezone(IST).minute == 15
        )
        final_hour = next(
            row for row in rows
            if row.timeframe == "1h"
            and row.timestamp.astimezone(IST).hour == 15
        )
        daily = next(row for row in rows if row.timeframe == "1d")

        self.assertEqual(final_15m.source_candle_count, 2)
        self.assertFalse(final_15m.is_complete)

        self.assertEqual(final_hour.source_candle_count, 2)
        self.assertFalse(final_hour.is_complete)

        self.assertEqual(daily.source_candle_count, 74)
        self.assertFalse(daily.is_complete)

        # Existing 5m source candles still form complete individual bars.
        five_minute_rows = [
            row for row in rows if row.timeframe == "5m"
        ]
        self.assertTrue(all(row.is_complete for row in five_minute_rows))
