import unittest
from types import SimpleNamespace

import numpy as np

from rl_prediction.trainer import evaluate_model


def make_dataset(count=40):
    candles = np.zeros((count, 13), dtype=np.float64)

    for i in range(count):
        price = 100.0 + i * 0.1
        candles[i, 0] = price
        candles[i, 1] = price + 0.5
        candles[i, 2] = price - 0.5
        candles[i, 3] = price + 0.1
        candles[i, 4] = 1000.0

    return SimpleNamespace(
        symbol="TEST",
        provider_symbol="TEST_FUT",
        timeframe="5m",
        candles=candles,
        sample_count=count,
    )


class HoldModel:

    def __init__(self):
        self.calls = 0

    def predict(self, observation, deterministic=True):
        self.calls += 1
        if deterministic is not True:
            raise AssertionError("Evaluation must be deterministic.")
        return 0, None


class EvaluationTests(unittest.TestCase):

    def test_context_and_unseen_validation_counts(self):
        model = HoldModel()
        result = evaluate_model(model, [make_dataset(40)])

        episode = result["contracts"][0]

        self.assertEqual(episode["validation_candles"], 15)
        self.assertEqual(episode["validation_context_candles"], 25)
        self.assertEqual(
            episode["validation_candles"]
            + episode["validation_context_candles"],
            40,
        )

    def test_evaluation_uses_deterministic_predictions(self):
        model = HoldModel()

        evaluate_model(model, [make_dataset(40)])

        self.assertGreater(model.calls, 0)

    def test_evaluation_returns_expected_metrics(self):
        result = evaluate_model(HoldModel(), [make_dataset(40)])

        expected = {
            "episodes",
            "total_reward",
            "mean_episode_reward",
            "mean_return_pct",
            "median_return_pct",
            "worst_return_pct",
            "mean_max_drawdown_pct",
            "profitable_episode_fraction",
            "contracts",
        }

        self.assertTrue(expected.issubset(result))
        self.assertEqual(result["episodes"], 1)

    def test_empty_validation_input_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_model(HoldModel(), [])


if __name__ == "__main__":
    unittest.main()
