import unittest

import numpy as np
import pandas as pd

from stock_market_analysis.config import get_settings
from stock_market_analysis.machine_learning.features import (
    TARGET_HORIZON,
    WARMUP_OBSERVATIONS,
    build_features_and_target,
)


def deterministic_test_fixture():
    """Return small test-only values; never used by the training workflow."""
    closes = [100.0 + index for index in range(70)] + [200.0, 100.0]
    volumes = [1000.0 + 10 * index for index in range(72)]
    return pd.DataFrame(
        {
            "Stock": ["TEST_ONLY"] * 72,
            "Date": pd.date_range("2020-01-01", periods=72, freq="B"),
            "AdjClose": closes,
            "AdjVolume": volumes,
            "ret": pd.Series(closes).pct_change().to_numpy(),
        }
    )


class FeatureConstructionUnitTests(unittest.TestCase):
    def setUp(self):
        self.history = deterministic_test_fixture()
        self.result = build_features_and_target(self.history)

    def test_all_features_and_up_target_use_twenty_observations(self):
        index = WARMUP_OBSERVATIONS
        current = self.history.iloc[index]
        future = self.history.iloc[index + TARGET_HORIZON]
        window20 = self.history.iloc[index - 19 : index + 1]
        window50 = self.history.iloc[index - 49 : index + 1]
        row = self.result.loc[self.result["Date"] == current["Date"]].iloc[0]
        expected = [
            current["ret"],
            current["AdjClose"] / self.history.iloc[index - 5]["AdjClose"] - 1,
            current["AdjClose"] / self.history.iloc[index - 20]["AdjClose"] - 1,
            current["AdjClose"] / window20["AdjClose"].mean() - 1,
            window20["AdjClose"].mean() / window50["AdjClose"].mean() - 1,
            window20["ret"].std(ddof=1),
            current["AdjVolume"] / window20["AdjVolume"].mean(),
            future["AdjClose"] / current["AdjClose"] - 1,
        ]
        actual = [
            row["f_ret1"],
            row["f_ret5"],
            row["f_ret20"],
            row["f_px_vs_sma20"],
            row["f_sma20_vs_sma50"],
            row["f_vol20"],
            row["f_volume_ratio"],
            row["fwd20"],
        ]

        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        self.assertEqual(row["target_date"], future["Date"])
        self.assertEqual(row["label"], 1.0)

    def test_warmup_boundary_down_label_and_incomplete_targets(self):
        first_valid = self.history.iloc[WARMUP_OBSERVATIONS]
        down_index = WARMUP_OBSERVATIONS + 1
        down_row = self.result.loc[
            self.result["Date"] == self.history.iloc[down_index]["Date"]
        ].iloc[0]

        self.assertEqual(self.result.iloc[0]["Date"], first_valid["Date"])
        self.assertEqual(len(self.result), 2)
        self.assertEqual(
            down_row["target_date"],
            self.history.iloc[down_index + TARGET_HORIZON]["Date"],
        )
        self.assertLess(down_row["fwd20"], 0)
        self.assertEqual(down_row["label"], 0.0)
        self.assertFalse(
            self.result["Date"].isin(
                self.history.iloc[-TARGET_HORIZON:]["Date"]
            ).any()
        )


@unittest.skipUnless(
    get_settings().clean_parquet_path.is_file(),
    "Requires the local genuine clean_stocks.parquet dataset",
)
class FeatureConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_parquet(
            get_settings().clean_parquet_path,
            columns=["Stock", "Date", "AdjClose", "AdjVolume", "ret"],
        )
        cls.history = (
            cls.history.loc[cls.history["Stock"] == "TCS"]
            .sort_values("Date")
            .reset_index(drop=True)
        )

    def test_features_and_target_match_genuine_stock_history(self):
        result = build_features_and_target(self.history)
        index = 100
        current = self.history.iloc[index]
        future = self.history.iloc[index + TARGET_HORIZON]
        window20 = self.history.iloc[index - 19 : index + 1]
        window50 = self.history.iloc[index - 49 : index + 1]
        expected_forward_return = future["AdjClose"] / current["AdjClose"] - 1

        row = result.loc[result["Date"] == current["Date"]].iloc[0]

        self.assertEqual(row["target_date"], future["Date"])
        self.assertEqual(row["label"], float(expected_forward_return > 0))
        np.testing.assert_allclose(
            [
                row["f_ret1"],
                row["f_ret5"],
                row["f_ret20"],
                row["f_px_vs_sma20"],
                row["f_sma20_vs_sma50"],
                row["f_vol20"],
                row["f_volume_ratio"],
                row["fwd20"],
            ],
            [
                current["ret"],
                current["AdjClose"] / self.history.iloc[index - 5]["AdjClose"] - 1,
                current["AdjClose"] / self.history.iloc[index - 20]["AdjClose"] - 1,
                current["AdjClose"] / window20["AdjClose"].mean() - 1,
                window20["AdjClose"].mean() / window50["AdjClose"].mean() - 1,
                window20["ret"].std(ddof=1),
                current["AdjVolume"] / window20["AdjVolume"].mean(),
                expected_forward_return,
            ],
            rtol=1e-10,
            atol=1e-12,
        )

    def test_feature_rows_keep_warmup_and_forward_target_boundaries(self):
        result = build_features_and_target(self.history)

        self.assertEqual(
            len(result),
            len(self.history) - WARMUP_OBSERVATIONS - TARGET_HORIZON,
        )
        self.assertEqual(
            result.iloc[0]["Date"],
            self.history.iloc[WARMUP_OBSERVATIONS]["Date"],
        )
        self.assertEqual(
            result.iloc[-1]["Date"],
            self.history.iloc[-TARGET_HORIZON - 1]["Date"],
        )


if __name__ == "__main__":
    unittest.main()
