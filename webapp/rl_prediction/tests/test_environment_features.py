import unittest

import numpy as np

from rl_prediction.environment import PaperTradingEnv


def make_candles(columns, count=40):
    data = np.zeros((count, columns), dtype=np.float64)

    for i in range(count):
        price = 100.0 + i * 0.1
        data[i, 0] = price
        data[i, 1] = price + 0.5
        data[i, 2] = price - 0.5
        data[i, 3] = price + 0.1
        data[i, 4] = 1000.0
        data[i, 5] = 0.0

    if columns >= 7:
        data[:, 6] = 0.0

    if columns == 13:
        data[:, 11] = 1.0
        data[:, 12] = 1.0

    return data


class EnvironmentFeatureTests(unittest.TestCase):

    def test_legacy_six_column_observation_shape(self):
        env = PaperTradingEnv(make_candles(6))
        observation, _ = env.reset()

        self.assertEqual(observation.shape, (14,))
        self.assertEqual(env.observation_space.shape, (14,))

    def test_legacy_seven_column_observation_shape(self):
        env = PaperTradingEnv(make_candles(7))
        observation, _ = env.reset()

        self.assertEqual(observation.shape, (14,))
        self.assertEqual(env.observation_space.shape, (14,))

    def test_thirteen_column_observation_shape(self):
        env = PaperTradingEnv(make_candles(13))
        observation, _ = env.reset()

        self.assertEqual(observation.shape, (20,))
        self.assertEqual(env.observation_space.shape, (20,))

    def test_observation_is_inside_gymnasium_space(self):
        env = PaperTradingEnv(make_candles(13))
        observation, _ = env.reset()

        self.assertTrue(env.observation_space.contains(observation))

    def test_missing_index_flags_are_supported(self):
        data = make_candles(13)
        data[:, 11:13] = 0.0

        env = PaperTradingEnv(data)
        observation, _ = env.reset()

        np.testing.assert_array_equal(observation[18:20], [0.0, 0.0])

    def test_partial_index_feature_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            PaperTradingEnv(make_candles(10))

    def test_invalid_index_availability_flag_is_rejected(self):
        data = make_candles(13)
        data[5, 11] = 2.0

        with self.assertRaises(ValueError):
            PaperTradingEnv(data)

    def test_negative_index_volume_ratio_is_rejected(self):
        data = make_candles(13)
        data[5, 10] = -1.0

        with self.assertRaises(ValueError):
            PaperTradingEnv(data)

    def test_non_finite_index_feature_is_rejected(self):
        data = make_candles(13)
        data[5, 7] = np.nan

        with self.assertRaises(ValueError):
            PaperTradingEnv(data)


if __name__ == "__main__":
    unittest.main()
