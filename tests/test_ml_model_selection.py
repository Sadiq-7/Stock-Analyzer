import unittest

import pandas as pd

from stock_market_analysis.machine_learning.model_selection import (
    select_best_candidate,
)


class ModelSelectionTests(unittest.TestCase):
    def test_selects_by_validation_auc_then_balanced_accuracy(self):
        metrics = pd.DataFrame(
            [
                ("Logistic Regression", "base", "pooled", 0.52, 0.50),
                ("Logistic Regression", "l2", "pooled", 0.54, 0.49),
                ("Random Forest", "base", "pooled", 0.60, 0.58),
                ("Random Forest", "deep", "pooled", 0.60, 0.61),
            ],
            columns=[
                "family",
                "candidate_id",
                "scope",
                "roc_auc",
                "balanced_accuracy",
            ],
        )

        self.assertEqual(
            select_best_candidate(metrics, "Logistic Regression"), "l2"
        )
        self.assertEqual(select_best_candidate(metrics, "Random Forest"), "deep")

    def test_missing_validation_candidates_fail_explicitly(self):
        metrics = pd.DataFrame(
            columns=[
                "family",
                "candidate_id",
                "scope",
                "roc_auc",
                "balanced_accuracy",
            ]
        )

        with self.assertRaisesRegex(ValueError, "No pooled validation metrics"):
            select_best_candidate(metrics, "Logistic Regression")


if __name__ == "__main__":
    unittest.main()
