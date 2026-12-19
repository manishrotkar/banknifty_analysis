from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from prediction_store.services import collection_checkpoint as checkpoint


class CheckpointDatabaseTests(TestCase):

    def setUp(self):
        self.manager = Mock()
        self.manager_using_patch = patch.object(
            checkpoint.PredictionCollectionCheckpoint.objects,
            "using",
            return_value=self.manager,
        )
        self.manager_using = self.manager_using_patch.start()
        self.addCleanup(self.manager_using_patch.stop)

    def make_checkpoint(self):
        return SimpleNamespace(
            stream_key="future:NSE:BANKNIFTY26NOVFUT",
            metadata={},
            status="PENDING",
            last_error="",
            last_completed_at=None,
            last_reconciled_at=None,
            save=Mock(),
        )

    def test_get_checkpoint_uses_prediction_database(self):
        expected = self.make_checkpoint()
        query = Mock()
        query.first.return_value = expected
        self.manager.filter.return_value = query

        result = checkpoint.get_checkpoint(
            "future:NSE:BANKNIFTY26NOVFUT"
        )

        self.assertIs(result, expected)
        self.manager_using.assert_called_once_with("prediction")
        self.manager.filter.assert_called_once_with(
            stream_key="future:NSE:BANKNIFTY26NOVFUT"
        )
        query.first.assert_called_once()

    def test_mark_running_uses_prediction_database(self):
        expected = self.make_checkpoint()
        self.manager.get_or_create.return_value = (expected, False)

        result = checkpoint.mark_running(
            "future:NSE:BANKNIFTY26NOVFUT"
        )

        self.assertIs(result, expected)
        self.manager_using.assert_called_once_with("prediction")
        self.assertEqual(expected.status, "RUNNING")
        self.assertEqual(expected.last_error, "")
        expected.save.assert_called_once()
        self.assertEqual(
            expected.save.call_args.kwargs["using"],
            "prediction",
        )

    def test_successful_chunk_saves_dates_and_counts(self):
        expected = self.make_checkpoint()
        self.manager.get_or_create.return_value = (expected, True)

        with patch.object(
            checkpoint.transaction,
            "atomic",
        ) as atomic:
            result = checkpoint.mark_chunk_succeeded(
                "future:NSE:BANKNIFTY26NOVFUT",
                date(2026, 10, 1),
                date(2026, 10, 30),
                candles_received=100,
                inserted=80,
                updated=15,
                skipped=5,
            )

        self.assertIs(result, expected)
        atomic.assert_called_once_with(using="prediction")
        self.manager_using.assert_called_once_with("prediction")

        self.assertEqual(
            expected.metadata["last_successful_chunk_start"],
            "2026-10-01",
        )
        self.assertEqual(
            expected.metadata["last_successful_chunk_end"],
            "2026-10-30",
        )
        self.assertEqual(
            expected.metadata["last_chunk_candles_received"],
            100,
        )
        self.assertEqual(expected.metadata["last_chunk_inserted"], 80)
        self.assertEqual(expected.metadata["last_chunk_updated"], 15)
        self.assertEqual(expected.metadata["last_chunk_skipped"], 5)
        self.assertEqual(expected.status, "RUNNING")
        self.assertIsNotNone(expected.last_completed_at)
        self.assertIsNotNone(expected.last_reconciled_at)
        expected.save.assert_called_once()

    def test_mark_completed_preserves_successful_metadata(self):
        expected = self.make_checkpoint()
        expected.metadata = {
            "last_successful_chunk_end": "2026-10-30"
        }
        self.manager.get.return_value = expected

        result = checkpoint.mark_completed(
            "future:NSE:BANKNIFTY26NOVFUT"
        )

        self.assertIs(result, expected)
        self.manager_using.assert_called_once_with("prediction")
        self.assertEqual(expected.status, "COMPLETED")
        self.assertEqual(
            expected.metadata["last_successful_chunk_end"],
            "2026-10-30",
        )
        expected.save.assert_called_once()
        self.assertEqual(
            expected.save.call_args.kwargs["using"],
            "prediction",
        )

    def test_mark_failed_preserves_last_successful_chunk(self):
        expected = self.make_checkpoint()
        expected.metadata = {
            "last_successful_chunk_end": "2026-10-30"
        }
        self.manager.get_or_create.return_value = (expected, False)

        result = checkpoint.mark_failed(
            "future:NSE:BANKNIFTY26NOVFUT",
            RuntimeError("Simulated collection failure"),
        )

        self.assertIs(result, expected)
        self.manager_using.assert_called_once_with("prediction")
        self.assertEqual(expected.status, "FAILED")
        self.assertEqual(
            expected.last_error,
            "Simulated collection failure",
        )
        self.assertEqual(
            expected.metadata["last_successful_chunk_end"],
            "2026-10-30",
        )
        expected.save.assert_called_once()
        self.assertEqual(
            expected.save.call_args.kwargs["using"],
            "prediction",
        )

    def test_invalid_chunk_range_is_rejected_before_database_access(self):
        with self.assertRaises(ValueError):
            checkpoint.mark_chunk_succeeded(
                "future:NSE:BANKNIFTY26NOVFUT",
                date(2026, 10, 30),
                date(2026, 10, 1),
                candles_received=0,
                inserted=0,
                updated=0,
                skipped=0,
            )

        self.manager_using.assert_not_called()

    def test_negative_counts_are_rejected_before_database_access(self):
        with self.assertRaises(ValueError):
            checkpoint.mark_chunk_succeeded(
                "future:NSE:BANKNIFTY26NOVFUT",
                date(2026, 10, 1),
                date(2026, 10, 30),
                candles_received=-1,
                inserted=0,
                updated=0,
                skipped=0,
            )

        self.manager_using.assert_not_called()
