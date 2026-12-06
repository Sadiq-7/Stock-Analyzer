import unittest

import pandas as pd

from stock_market_analysis.machine_learning.artifacts import ModelArtifactError
from stock_market_analysis.machine_learning.verification import (
    compare_prediction_frames,
)


def predictions(score=0.75):
    return pd.DataFrame(
        [
            {
                "Stock": "TCS",
                "Date": "2020-01-02",
                "target_date": "2020-01-30",
                "label": 1,
                "prediction": 1,
                "score": score,
            }
        ]
    )


class ModelPersistenceVerificationTests(unittest.TestCase):
    def test_exact_native_reload_predictions_pass(self):
        self.assertEqual(
            compare_prediction_frames(predictions(), predictions(), "Test"), 1
        )

    def test_probability_changes_fail_verification(self):
        with self.assertRaisesRegex(ModelArtifactError, "probabilities changed"):
            compare_prediction_frames(
                predictions(), predictions(0.7), "Test"
            )

    def test_missing_holdout_rows_fail_verification(self):
        with self.assertRaisesRegex(ModelArtifactError, "do not cover"):
            compare_prediction_frames(
                predictions(),
                pd.DataFrame(
                    columns=[
                        "Stock",
                        "Date",
                        "target_date",
                        "label",
                        "prediction",
                        "score",
                    ]
                ),
                "Test",
            )


if __name__ == "__main__":
    unittest.main()
