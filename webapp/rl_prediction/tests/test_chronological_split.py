import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from rl_prediction.trainer import split_contract_datasets


def make_dataset(symbol, start, count):
    timestamps = [
        start + timedelta(minutes=5 * i)
        for i in range(count)
    ]

    candles = np.zeros((count, 13), dtype=np.float64)
    candles[:, 0:4] = 100.0
    candles[:, 4] = 1000.0

    return SimpleNamespace(
        symbol=symbol,
        provider_symbol=f"{symbol}_FUT",
        timeframe="5m",
        timestamps=timestamps,
        candles=candles,
    )


class ChronologicalSplitTests(unittest.TestCase):

    def setUp(self):
        self.start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def test_contracts_use_shared_global_cutoff(self):
        datasets = [
            make_dataset("A", self.start, 100),
            make_dataset("B", self.start + timedelta(minutes=50), 100),
            make_dataset("C", self.start + timedelta(minutes=100), 100),
        ]

        result = split_contract_datasets(datasets)

        self.assertEqual(len(result), 3)
        cutoffs = {item["cutoff"] for item in result}
        self.assertEqual(len(cutoffs), 1)

    def test_no_timestamp_overlap_between_train_and_validation(self):
        datasets = [
            make_dataset("A", self.start, 100),
            make_dataset("B", self.start + timedelta(minutes=100), 100),
        ]

        result = split_contract_datasets(datasets)

        for item in result:
            train_times = set(
                item["dataset"].timestamps[:len(item["train_data"])]
            )
            validation_times = set(
                item["dataset"].timestamps[len(item["train_data"]):]
            )

            self.assertTrue(train_times.isdisjoint(validation_times))

    def test_validation_context_contains_exactly_25_candles(self):
        datasets = [make_dataset("A", self.start, 100)]

        result = split_contract_datasets(datasets)

        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["validation_context"]), 25)

    def test_train_and_validation_arrays_are_separate(self):
        datasets = [make_dataset("A", self.start, 100)]

        result = split_contract_datasets(datasets)

        item = result[0]
        self.assertFalse(np.shares_memory(
            item["train_data"], item["dataset"].candles
        ))
        self.assertFalse(np.shares_memory(
            item["validation_data"], item["dataset"].candles
        ))

    def test_empty_input_returns_empty_result(self):
        self.assertEqual(split_contract_datasets([]), [])

    def test_mismatched_timestamp_count_is_rejected(self):
        dataset = make_dataset("A", self.start, 40)
        dataset.timestamps.pop()

        with self.assertRaises(ValueError):
            split_contract_datasets([dataset])

    def test_duplicate_timestamps_are_rejected(self):
        dataset = make_dataset("A", self.start, 40)
        dataset.timestamps[10] = dataset.timestamps[9]

        with self.assertRaises(ValueError):
            split_contract_datasets([dataset])

    def test_unsorted_timestamps_are_rejected(self):
        dataset = make_dataset("A", self.start, 40)
        dataset.timestamps[10], dataset.timestamps[11] = (
            dataset.timestamps[11],
            dataset.timestamps[10],
        )

        with self.assertRaises(ValueError):
            split_contract_datasets([dataset])

    def test_invalid_train_fraction_is_rejected(self):
        dataset = make_dataset("A", self.start, 100)

        with self.assertRaises(ValueError):
            split_contract_datasets([dataset], train_fraction=1.0)

    def test_insufficient_global_timestamps_returns_empty(self):
        dataset = make_dataset("A", self.start, 5)

        self.assertEqual(split_contract_datasets([dataset]), [])


if __name__ == "__main__":
    unittest.main()
