import unittest

import numpy as np
import pandas as pd

from stock_market_analysis.machine_learning.evaluation import (
    evaluate_model_predictions,
)


def deterministic_predictions():
    """Test-only classifier outcomes; never used for model training."""
    return pd.DataFrame(
        [
            ("TST_A", 0, 0, 0.1),
            ("TST_A", 0, 1, 0.4),
            ("TST_A", 1, 1, 0.8),
            ("TST_A", 1, 0, 0.35),
            ("TST_B", 0, 0, 0.2),
            ("TST_B", 0, 0, 0.3),
        ],
        columns=["Stock", "label", "prediction", "score"],
    )


class ModelEvaluationTests(unittest.TestCase):
    def test_metrics_include_pooled_and_per_stock_rates_in_fraction_units(self):
        metrics = evaluate_model_predictions(
            deterministic_predictions(), "Test Model"
        )
        pooled = metrics.loc[metrics["scope"] == "pooled"].iloc[0]
        stock_a = metrics.loc[metrics["Stock"] == "TST_A"].iloc[0]
        stock_b = metrics.loc[metrics["Stock"] == "TST_B"].iloc[0]

        self.assertEqual(len(metrics), 3)
        self.assertEqual(pooled["test_rows"], 6)
        self.assertEqual(pooled["accuracy"], 4 / 6)
        self.assertEqual(pooled["test_up_rate"], 2 / 6)
        self.assertEqual(pooled["predicted_up_rate"], 2 / 6)
        self.assertEqual(stock_a["accuracy"], 0.5)
        self.assertEqual(pooled["true_positive"], 1)
        self.assertEqual(pooled["true_negative"], 3)
        self.assertEqual(pooled["false_positive"], 1)
        self.assertEqual(pooled["false_negative"], 1)
        self.assertEqual(pooled["balanced_accuracy"], 0.625)
        self.assertTrue(np.isnan(stock_b["roc_auc"]))
        self.assertTrue(0 <= pooled["roc_auc"] <= 1)

    def test_auc_uses_average_ranks_for_tied_scores(self):
        frame = pd.DataFrame(
            [
                ("TST_A", 0, 0, 0.5),
                ("TST_A", 1, 1, 0.5),
            ],
            columns=["Stock", "label", "prediction", "score"],
        )

        metrics = evaluate_model_predictions(frame, "Test Model")

        self.assertEqual(metrics.iloc[0]["roc_auc"], 0.5)

    def test_invalid_predictions_are_rejected(self):
        frame = deterministic_predictions()
        frame.loc[0, "score"] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite score"):
            evaluate_model_predictions(frame, "Test Model")


if __name__ == "__main__":
    unittest.main()
