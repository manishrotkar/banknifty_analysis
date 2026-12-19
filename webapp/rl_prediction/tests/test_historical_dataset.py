import unittest

import numpy as np

from rl_prediction.data.historical_dataset import (
    _build_index_feature_map,
)


class IndexFeatureMapTests(unittest.TestCase):

    def setUp(self):
        self.rows = [
            ("t0", 100, 102, 99, 101, 100),
            ("t1", 101, 104, 100, 103, 200),
            ("t2", 103, 105, 102, 104, None),
            ("t3", 104, 106, 103, 105, 300),
        ]

    def test_feature_count_and_first_candle_defaults(self):
        result = _build_index_feature_map(self.rows)

        self.assertEqual(len(result), 4)
        self.assertEqual(len(result["t0"]), 6)

        np.testing.assert_allclose(
            result["t0"],
            [0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        )

    def test_return_range_and_body_calculations(self):
        result = _build_index_feature_map(self.rows)

        expected_return = (103 / 101 - 1) * 100
        expected_range = (104 - 100) / 101 * 100
        expected_body = (103 - 101) / 101 * 100

        np.testing.assert_allclose(
            result["t1"][:3],
            [expected_return, expected_range, expected_body],
        )

    def test_volume_ratio_uses_previous_observations(self):
        result = _build_index_feature_map(self.rows)

        self.assertAlmostEqual(result["t1"][3], 2.0)

        # Missing volume does not enter the baseline.
        self.assertAlmostEqual(result["t3"][3], 2.0)

    def test_missing_volume_sets_availability_flags(self):
        result = _build_index_feature_map(self.rows)

        self.assertEqual(result["t2"][3], 0.0)
        self.assertEqual(result["t2"][4], 1.0)
        self.assertEqual(result["t2"][5], 0.0)

    def test_features_do_not_use_future_candles(self):
        earlier = _build_index_feature_map(self.rows[:2])
        extended = _build_index_feature_map(self.rows)

        for timestamp in ("t0", "t1"):
            np.testing.assert_allclose(
                earlier[timestamp],
                extended[timestamp],
            )

    def test_invalid_ohlc_is_rejected(self):
        invalid_rows = [
            ("bad", 100, 99, 98, 101, 100),
        ]

        with self.assertRaises(ValueError):
            _build_index_feature_map(invalid_rows)

    def test_negative_volume_is_rejected(self):
        invalid_rows = [
            ("bad", 100, 102, 99, 101, -10),
        ]

        with self.assertRaises(ValueError):
            _build_index_feature_map(invalid_rows)

    def test_non_finite_ohlc_is_rejected(self):
        invalid_rows = [
            ("bad", 100, np.nan, 99, 101, 100),
        ]

        with self.assertRaises(ValueError):
            _build_index_feature_map(invalid_rows)


if __name__ == "__main__":
    unittest.main()
