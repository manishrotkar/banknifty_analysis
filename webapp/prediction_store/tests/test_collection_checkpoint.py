from datetime import date
from types import SimpleNamespace
from unittest import TestCase

from prediction_store.services import collection_checkpoint as checkpoint


class CollectionCheckpointTests(TestCase):

    def test_index_stream_key(self):
        self.assertEqual(
            checkpoint.make_stream_key(
                "index", "NSE:NIFTYBANK-INDEX"
            ),
            "index:NSE:NIFTYBANK-INDEX",
        )

    def test_future_stream_key_is_contract_specific(self):
        current = checkpoint.make_stream_key(
            "future", "NSE:BANKNIFTY26NOVFUT"
        )
        next_contract = checkpoint.make_stream_key(
            "future", "NSE:BANKNIFTY26DECFUT"
        )

        self.assertNotEqual(current, next_contract)

    def test_invalid_stream_type_is_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint.make_stream_key(
                "option", "NSE:BANKNIFTY"
            )

    def test_empty_provider_symbol_is_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint.make_stream_key("index", " ")

    def test_new_stream_starts_at_requested_start(self):
        result = checkpoint.get_resume_date(
            date(2026, 10, 1),
            date(2026, 10, 30),
        )

        self.assertEqual(result, date(2026, 10, 1))

    def test_resume_uses_one_day_overlap(self):
        saved = SimpleNamespace(
            metadata={
                "last_successful_chunk_end": "2026-10-30"
            }
        )

        result = checkpoint.get_resume_date(
            date(2026, 10, 1),
            date(2026, 11, 30),
            saved,
        )

        self.assertEqual(result, date(2026, 10, 29))

    def test_resume_does_not_go_before_requested_start(self):
        saved = SimpleNamespace(
            metadata={
                "last_successful_chunk_end": "2026-10-02"
            }
        )

        result = checkpoint.get_resume_date(
            date(2026, 10, 1),
            date(2026, 10, 30),
            saved,
        )

        self.assertEqual(result, date(2026, 10, 1))

    def test_resume_handles_checkpoint_without_successful_chunk(self):
        saved = SimpleNamespace(metadata={})

        result = checkpoint.get_resume_date(
            date(2026, 10, 1),
            date(2026, 10, 30),
            saved,
        )

        self.assertEqual(result, date(2026, 10, 1))

    def test_negative_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint.get_resume_date(
                date(2026, 10, 1),
                date(2026, 10, 30),
                overlap_days=-1,
            )

    def test_invalid_checkpoint_date_is_rejected(self):
        saved = SimpleNamespace(
            metadata={
                "last_successful_chunk_end": "not-a-date"
            }
        )

        with self.assertRaises(ValueError):
            checkpoint.get_resume_date(
                date(2026, 10, 1),
                date(2026, 10, 30),
                saved,
            )

    def test_invalid_requested_date_range_is_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint.get_resume_date(
                date(2026, 10, 30),
                date(2026, 10, 1),
            )

    def test_resume_skips_range_already_covered(self):
        saved = SimpleNamespace(
            metadata={
                "last_successful_chunk_end": "2026-10-30"
            }
        )

        result = checkpoint.get_resume_date(
            date(2026, 10, 1),
            date(2026, 10, 30),
            saved,
        )

        self.assertEqual(result, date(2026, 10, 29))

