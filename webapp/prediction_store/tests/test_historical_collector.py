from datetime import date, datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from prediction_store.services import historical_collector as collector


IST = ZoneInfo("Asia/Kolkata")


def make_record(timestamp, timeframe="5"):
    return {
        "provider_symbol": "NSE:BANKNIFTY26NOVFUT",
        "timeframe": timeframe,
        "timestamp": timestamp,
        "open_price": 100,
        "high_price": 105,
        "low_price": 98,
        "close_price": 103,
        "volume": 1000,
        "open_interest": 5000,
        "source": "FYERS",
    }


# Keep a reference to the real validator for dedicated regression tests.
_REAL_SESSION_VALIDATOR = collector.validate_completed_session_coverage


class HistoricalCollectorTests(TestCase):

    def setUp(self):
        # Existing tests use deliberately small synthetic candle fixtures.
        # Their purpose is unrelated to full-session coverage.
        self._coverage_patcher = patch.object(
            collector,
            "validate_completed_session_coverage",
        )
        self._coverage_patcher.start()
        self.addCleanup(self._coverage_patcher.stop)

    def test_muhurat_session_boundaries_and_expected_counts(self):
        future_open = datetime(2026, 11, 8, 14, 20, tzinfo=IST)
        future_last = datetime(2026, 11, 8, 15, 35, tzinfo=IST)
        index_last = datetime(2026, 11, 8, 15, 25, tzinfo=IST)

        self.assertTrue(collector.is_session_candle(future_open, "future", "1m"))
        self.assertTrue(collector.is_session_candle(future_last, "future", "5m"))
        self.assertTrue(collector.is_session_candle(index_last, "index", "5m"))

        self.assertEqual(
            len(collector.expected_session_timestamps(
                date(2026, 11, 8), "future", "1m"
            )),
            80,
        )
        self.assertEqual(
            len(collector.expected_session_timestamps(
                date(2026, 11, 8), "future", "5m"
            )),
            16,
        )
        self.assertEqual(
            len(collector.expected_session_timestamps(
                date(2026, 11, 8), "index", "5m"
            )),
            14,
        )

    def test_regular_session_expected_counts(self):
        trading_date = date(2026, 10, 29)

        self.assertEqual(
            len(collector.expected_session_timestamps(
                trading_date, "future", "1m"
            )),
            385,
        )
        self.assertEqual(
            len(collector.expected_session_timestamps(
                trading_date, "future", "5m"
            )),
            77,
        )
        self.assertEqual(
            len(collector.expected_session_timestamps(
                trading_date, "index", "5m"
            )),
            75,
        )

    def test_validator_rejects_partial_completed_session(self):
        timestamp = datetime(2026, 10, 29, 9, 15, tzinfo=IST)

        with self.assertRaisesRegex(RuntimeError, "received 1/77 candles"):
            _REAL_SESSION_VALIDATOR(
                [timestamp],
                "future",
                "5m",
                datetime(2026, 10, 29, 16, 0, tzinfo=IST),
                "NSE:BANKNIFTY26NOVFUT",
            )

    def test_collector_rejects_partial_session_before_persistence(self):
        # Temporarily restore the real validator for this integration test.
        self._coverage_patcher.stop()
        self.addCleanup(self._coverage_patcher.start)

        client = Mock()
        timestamp = datetime(2026, 10, 29, 9, 15, tzinfo=IST)
        persist_fn = Mock()

        with patch.object(
            collector,
            "adapt_fyers_candles",
            return_value=[make_record(timestamp)],
        ):
            with self.assertRaisesRegex(RuntimeError, "received 1/77 candles"):
                collector.collect_historical_stream(
                    client,
                    stream_type="future",
                    provider_symbol="NSE:BANKNIFTY26NOVFUT",
                    start_date=date(2026, 10, 29),
                    end_date=date(2026, 10, 29),
                    now=datetime(2026, 10, 29, 16, 0, tzinfo=IST),
                    persist_fn=persist_fn,
                )

        persist_fn.assert_not_called()

    def test_date_chunks_are_non_overlapping(self):
        chunks = list(
            collector.date_chunks(
                date(2026, 9, 1),
                date(2026, 10, 30),
                30,
            )
        )

        self.assertEqual(
            chunks,
            [
                (date(2026, 9, 1), date(2026, 9, 30)),
                (date(2026, 10, 1), date(2026, 10, 30)),
            ],
        )

    def test_invalid_date_range_is_rejected(self):
        with self.assertRaises(ValueError):
            list(
                collector.date_chunks(
                    date(2026, 10, 2),
                    date(2026, 10, 1),
                )
            )

    def test_invalid_chunk_size_is_rejected(self):
        with self.assertRaises(ValueError):
            list(
                collector.date_chunks(
                    date(2026, 10, 1),
                    date(2026, 10, 2),
                    0,
                )
            )

    def test_index_session_boundaries(self):
        self.assertTrue(
            collector.is_session_candle(
                datetime(2026, 10, 29, 9, 15, tzinfo=IST),
                "index",
            )
        )

        self.assertTrue(
            collector.is_session_candle(
                datetime(2026, 10, 29, 15, 25, tzinfo=IST),
                "index",
            )
        )

        self.assertFalse(
            collector.is_session_candle(
                datetime(2026, 10, 29, 15, 30, tzinfo=IST),
                "index",
            )
        )

    def test_futures_session_boundaries(self):
        self.assertTrue(
            collector.is_session_candle(
                datetime(2026, 10, 29, 15, 35, tzinfo=IST),
                "future",
            )
        )

        self.assertFalse(
            collector.is_session_candle(
                datetime(2026, 10, 29, 15, 40, tzinfo=IST),
                "future",
            )
        )

    def test_weekend_is_rejected(self):
        self.assertFalse(
            collector.is_session_candle(
                datetime(2026, 10, 31, 10, 0, tzinfo=IST),
                "index",
            )
        )

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            collector.is_session_candle(
                datetime(2026, 10, 29, 9, 15),
                "index",
            )

    def test_current_candle_is_not_complete_until_interval_ends(self):
        timestamp = datetime(2026, 10, 30, 9, 15, tzinfo=IST)

        before_close = datetime(2026, 10, 30, 9, 19, tzinfo=IST)
        at_close = datetime(2026, 10, 30, 9, 20, tzinfo=IST)

        self.assertFalse(
            collector.candle_is_complete(
                timestamp, "index", before_close
            )
        )

        self.assertTrue(
            collector.candle_is_complete(
                timestamp, "index", at_close
            )
        )

    def test_previous_day_candle_is_complete(self):
        timestamp = datetime(2026, 10, 29, 15, 25, tzinfo=IST)
        now = datetime(2026, 10, 30, 9, 15, tzinfo=IST)

        self.assertTrue(
            collector.candle_is_complete(timestamp, "index", now)
        )

    def test_collector_separates_complete_and_incomplete_candles(self):
        client = Mock()
        client.history.return_value = {"s": "ok", "candles": []}

        timestamps = [
            datetime(2026, 10, 30, 9, 15, tzinfo=IST),
            datetime(2026, 10, 30, 9, 20, tzinfo=IST),
            datetime(2026, 10, 30, 15, 40, tzinfo=IST),
        ]

        records = [make_record(ts) for ts in timestamps]

        persist_fn = Mock(
            side_effect=lambda batch, **kwargs: SimpleNamespace(
                inserted=len(batch),
                updated=0,
                skipped=0,
            )
        )

        now = datetime(2026, 10, 30, 9, 20, tzinfo=IST)

        with self.subTest("mock adapter and collect"):
            from unittest.mock import patch

            with patch.object(
                collector,
                "adapt_fyers_candles",
                return_value=records,
            ):
                report = collector.collect_historical_stream(
                    client,
                    stream_type="future",
                    provider_symbol="NSE:BANKNIFTY26NOVFUT",
                    start_date=date(2026, 10, 30),
                    end_date=date(2026, 10, 30),
                    now=now,
                    persist_fn=persist_fn,
                )

        self.assertEqual(report.candles_received, 3)
        self.assertEqual(report.rejected_out_of_session, 1)
        self.assertEqual(report.inserted, 2)

        self.assertEqual(persist_fn.call_count, 2)

        completeness = {
            call.kwargs["is_complete"]
            for call in persist_fn.call_args_list
        }

        self.assertEqual(completeness, {True, False})

        client.history.assert_called_once_with(
            symbol="NSE:BANKNIFTY26NOVFUT",
            resolution="5",
            range_from="2026-10-30",
            range_to="2026-10-30",
            date_format="1",
            cont_flag="0",
        )

    def test_muhurat_futures_1m_uses_continuous_flag_only_for_muhurat_date(self):
        client = Mock()

        dates = [
            datetime(2026, 11, 6, 9, 15, tzinfo=IST),
            *[
                datetime(2026, 11, 8, 14, 20, tzinfo=IST)
                + __import__("datetime").timedelta(minutes=i)
                for i in range(80)
            ],
            datetime(2026, 11, 9, 9, 15, tzinfo=IST),
        ]

        records_by_chunk = [
            [make_record(dates[0], "1")],
            [make_record(timestamp, "1") for timestamp in dates[1:81]],
            [make_record(dates[81], "1")],
        ]

        persist_fn = Mock(
            return_value=SimpleNamespace(
                inserted=0,
                updated=0,
                skipped=0,
            )
        )

        with patch.object(
            collector,
            "adapt_fyers_candles",
            side_effect=records_by_chunk,
        ):
            collector.collect_historical_stream(
                client,
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26DECFUT",
                start_date=date(2026, 11, 6),
                end_date=date(2026, 11, 9),
                now=datetime(2026, 11, 10, 16, 0, tzinfo=IST),
                chunk_days=30,
                timeframe="1m",
                persist_fn=persist_fn,
            )

        self.assertEqual(
            [
                call.kwargs["cont_flag"]
                for call in client.history.call_args_list
            ],
            ["0", "1", "0"],
        )

        self.assertEqual(
            [
                (
                    call.kwargs["range_from"],
                    call.kwargs["range_to"],
                )
                for call in client.history.call_args_list
            ],
            [
                ("2026-11-06", "2026-11-07"),
                ("2026-11-08", "2026-11-08"),
                ("2026-11-09", "2026-11-09"),
            ],
        )

    def test_index_uses_continuous_flag_one(self):
        client = Mock()
        client.history.return_value = {"s": "ok", "candles": [[1793338500, 100, 105, 98, 103, 1000]]}

        with __import__("unittest.mock", fromlist=["patch"]).patch.object(
            collector,
            "adapt_fyers_candles",
            return_value=[make_record(datetime(2026, 10, 30, 9, 15, tzinfo=IST))],
        ):
            collector.collect_historical_stream(
                client,
                stream_type="index",
                provider_symbol="NSE:NIFTYBANK-INDEX",
                start_date=date(2026, 10, 30),
                end_date=date(2026, 10, 30),
                now=datetime(2026, 10, 30, 16, 0, tzinfo=IST),
                persist_fn=Mock(
                    return_value=SimpleNamespace(
                        inserted=0,
                        updated=0,
                        skipped=0,
                    )
                ),
            )

        self.assertEqual(
            client.history.call_args.kwargs["cont_flag"],
            "1",
        )

    def test_api_error_is_propagated(self):
        client = Mock()
        client.history.side_effect = RuntimeError("Simulated API failure")

        persist_fn = Mock()

        with self.assertRaisesRegex(RuntimeError, "Simulated API failure"):
            collector.collect_historical_stream(
                client,
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
                start_date=date(2026, 10, 30),
                end_date=date(2026, 10, 30),
                now=datetime(2026, 10, 30, 16, 0, tzinfo=IST),
                persist_fn=persist_fn,
            )

        persist_fn.assert_not_called()

    def test_detects_missing_five_minute_interval(self):
        timestamps = [
            datetime(2026, 10, 29, 9, 15, tzinfo=IST),
            datetime(2026, 10, 29, 9, 20, tzinfo=IST),
            datetime(2026, 10, 29, 9, 30, tzinfo=IST),
        ]

        missing = collector.find_candidate_missing_candles(
            timestamps, "future"
        )

        self.assertEqual(
            missing,
            [datetime(2026, 10, 29, 9, 25, tzinfo=IST)],
        )

    def test_no_gap_when_candles_are_consecutive(self):
        timestamps = [
            datetime(2026, 10, 29, 9, 15, tzinfo=IST),
            datetime(2026, 10, 29, 9, 20, tzinfo=IST),
            datetime(2026, 10, 29, 9, 25, tzinfo=IST),
        ]

        self.assertEqual(
            collector.find_candidate_missing_candles(
                timestamps, "index"
            ),
            [],
        )

    def test_does_not_create_gaps_between_trading_dates(self):
        timestamps = [
            datetime(2026, 10, 29, 15, 25, tzinfo=IST),
            datetime(2026, 10, 30, 9, 15, tzinfo=IST),
        ]

        self.assertEqual(
            collector.find_candidate_missing_candles(
                timestamps, "index"
            ),
            [],
        )

    def test_gap_detection_rejects_naive_timestamps(self):
        with self.assertRaises(ValueError):
            collector.find_candidate_missing_candles(
                [datetime(2026, 10, 29, 9, 15)],
                "index",
            )


    def test_report_includes_candidate_missing_candles(self):
        from unittest.mock import patch

        client = Mock()
        client.history.return_value = {"s": "ok", "candles": []}

        timestamps = [
            datetime(2026, 10, 29, 9, 15, tzinfo=IST),
            datetime(2026, 10, 29, 9, 20, tzinfo=IST),
            datetime(2026, 10, 29, 9, 30, tzinfo=IST),
        ]
        records = [make_record(ts) for ts in timestamps]

        persist_fn = Mock(
            side_effect=lambda batch, **kwargs: SimpleNamespace(
                inserted=len(batch),
                updated=0,
                skipped=0,
            )
        )

        with patch.object(
            collector,
            "adapt_fyers_candles",
            return_value=records,
        ):
            report = collector.collect_historical_stream(
                client,
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
                start_date=date(2026, 10, 29),
                end_date=date(2026, 10, 29),
                now=datetime(2026, 10, 30, 9, 15, tzinfo=IST),
                persist_fn=persist_fn,
            )

        self.assertEqual(report.candidate_missing_count, 1)
        self.assertEqual(
            report.candidate_missing_timestamps,
            (datetime(2026, 10, 29, 9, 25, tzinfo=IST),),
        )


    def test_empty_response_does_not_advance_checkpoint(self):
        from unittest.mock import patch

        client = Mock()
        client.history.return_value = {"s": "ok", "candles": []}

        checkpoint_service = Mock()
        checkpoint_service.make_stream_key.return_value = "future:test"
        checkpoint_service.get_checkpoint.return_value = None
        checkpoint_service.get_resume_date.return_value = date(2026, 10, 30)

        persist_fn = Mock()

        with patch.object(collector, "adapt_fyers_candles", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "No valid candles"):
                collector.collect_historical_stream(
                    client,
                    stream_type="future",
                    provider_symbol="NSE:BANKNIFTY26NOVFUT",
                    start_date=date(2026, 10, 30),
                    end_date=date(2026, 10, 30),
                    now=datetime(2026, 10, 30, 16, 0, tzinfo=IST),
                    persist_fn=persist_fn,
                    checkpoint_service=checkpoint_service,
                )

        persist_fn.assert_not_called()
        checkpoint_service.mark_chunk_succeeded.assert_not_called()
        checkpoint_service.mark_completed.assert_not_called()
        checkpoint_service.mark_failed.assert_called_once()

    def test_checkpoint_resume_date_controls_api_request(self):
        from unittest.mock import patch

        client = Mock()
        client.history.return_value = {"s": "ok", "candles": [[1793245500, 100, 105, 98, 103, 1000]]}

        checkpoint_service = Mock()
        checkpoint_service.make_stream_key.return_value = "future:test"
        checkpoint_service.get_checkpoint.return_value = Mock()
        checkpoint_service.get_resume_date.return_value = date(2026, 10, 29)

        with patch.object(collector, "adapt_fyers_candles", return_value=[make_record(datetime(2026, 10, 29, 9, 15, tzinfo=IST))]):
            collector.collect_historical_stream(
                client,
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
                start_date=date(2026, 10, 1),
                end_date=date(2026, 10, 30),
                now=datetime(2026, 10, 30, 16, 0, tzinfo=IST),
                checkpoint_service=checkpoint_service,
            )

        self.assertEqual(
            client.history.call_args.kwargs["range_from"],
            "2026-10-29",
        )

    def test_completed_range_makes_no_api_request(self):
        client = Mock()

        checkpoint_service = Mock()
        checkpoint_service.make_stream_key.return_value = "future:test"
        checkpoint_service.get_checkpoint.return_value = Mock()
        checkpoint_service.get_resume_date.return_value = date(2026, 10, 31)

        report = collector.collect_historical_stream(
            client,
            stream_type="future",
            provider_symbol="NSE:BANKNIFTY26NOVFUT",
            start_date=date(2026, 10, 1),
            end_date=date(2026, 10, 30),
            now=datetime(2026, 10, 30, 16, 0, tzinfo=IST),
            checkpoint_service=checkpoint_service,
        )

        client.history.assert_not_called()
        checkpoint_service.mark_chunk_succeeded.assert_not_called()
        checkpoint_service.mark_completed.assert_called_once_with("future:test")
        self.assertEqual(report.chunks_requested, 0)

    def test_api_failure_marks_checkpoint_failed(self):
        client = Mock()
        client.history.side_effect = RuntimeError("Simulated API failure")

        checkpoint_service = Mock()
        checkpoint_service.make_stream_key.return_value = "future:test"
        checkpoint_service.get_checkpoint.return_value = None
        checkpoint_service.get_resume_date.return_value = date(2026, 10, 30)

        with self.assertRaisesRegex(RuntimeError, "Simulated API failure"):
            collector.collect_historical_stream(
                client,
                stream_type="future",
                provider_symbol="NSE:BANKNIFTY26NOVFUT",
                start_date=date(2026, 10, 30),
                end_date=date(2026, 10, 30),
                now=datetime(2026, 10, 30, 16, 0, tzinfo=IST),
                checkpoint_service=checkpoint_service,
            )

        checkpoint_service.mark_failed.assert_called_once()
        checkpoint_service.mark_chunk_succeeded.assert_not_called()
        checkpoint_service.mark_completed.assert_not_called()


    def test_persistence_failure_does_not_advance_checkpoint(self):
        from unittest.mock import patch

        client = Mock()
        client.history.return_value = {"s": "ok", "candles": []}

        checkpoint_service = Mock()
        checkpoint_service.make_stream_key.return_value = "future:test"
        checkpoint_service.get_checkpoint.return_value = None
        checkpoint_service.get_resume_date.return_value = date(2026, 10, 29)

        timestamp = datetime(2026, 10, 29, 9, 15, tzinfo=IST)
        persist_fn = Mock(side_effect=RuntimeError("Simulated persistence failure"))

        with patch.object(
            collector,
            "adapt_fyers_candles",
            return_value=[make_record(timestamp)],
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Simulated persistence failure",
            ):
                collector.collect_historical_stream(
                    client,
                    stream_type="future",
                    provider_symbol="NSE:BANKNIFTY26NOVFUT",
                    start_date=date(2026, 10, 29),
                    end_date=date(2026, 10, 29),
                    now=datetime(2026, 10, 29, 16, 0, tzinfo=IST),
                    persist_fn=persist_fn,
                    checkpoint_service=checkpoint_service,
                )

        persist_fn.assert_called_once()
        checkpoint_service.mark_failed.assert_called_once()
        checkpoint_service.mark_chunk_succeeded.assert_not_called()
        checkpoint_service.mark_completed.assert_not_called()
