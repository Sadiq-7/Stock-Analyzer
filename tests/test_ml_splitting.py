import unittest

import numpy as np
import pandas as pd

from stock_market_analysis.machine_learning.features import FEATURE_COLUMNS
from stock_market_analysis.machine_learning.splitting import (
    split_temporal_dataset,
)


def deterministic_split_fixture():
    """Create test-only split rows; never use these values for model training."""
    rows = [
        ("2016-12-01", "2016-12-21", 0.0),
        ("2016-12-02", "2016-12-22", 1.0),
        ("2017-02-01", "2017-02-21", 0.0),
        ("2017-02-02", "2017-02-22", 1.0),
    ]
    records = []
    for index, (feature_date, target_date, label) in enumerate(rows):
        record = {
            "Stock": "TEST_ONLY",
            "Date": feature_date,
            "target_date": target_date,
            "AdjClose": 100.0 + index,
            "AdjVolume": 1000.0 + index,
            "ret": 0.01 * (index + 1),
            "fwd20": 0.02 if label == 1 else -0.02,
            "label": label,
        }
        record.update(
            {feature: 0.1 * (index + 1) for feature in FEATURE_COLUMNS}
        )
        records.append(record)
    return pd.DataFrame(records).iloc[::-1].reset_index(drop=True)


class TemporalSplitTests(unittest.TestCase):
    def test_split_is_chronological_and_purges_training_target_overlap(self):
        train, test = split_temporal_dataset(deterministic_split_fixture())

        self.assertEqual(len(train), 2)
        self.assertEqual(len(test), 2)
        self.assertLess(train["Date"].max(), test["Date"].min())
        self.assertLess(train["target_date"].max(), test["Date"].min())
        self.assertEqual(set(train["label"]), {0.0, 1.0})
        self.assertEqual(set(test["label"]), {0.0, 1.0})

    def test_empty_dataset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            split_temporal_dataset(pd.DataFrame())

    def test_missing_column_and_missing_value_are_rejected(self):
        frame = deterministic_split_fixture()
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            split_temporal_dataset(frame.drop(columns=["f_ret1"]))

        frame.loc[0, "f_ret1"] = np.nan
        with self.assertRaisesRegex(ValueError, "contains missing values"):
            split_temporal_dataset(frame)

    def test_infinite_feature_is_rejected(self):
        frame = deterministic_split_fixture()
        frame.loc[0, "f_vol20"] = np.inf

        with self.assertRaisesRegex(ValueError, "infinite or non-finite"):
            split_temporal_dataset(frame)

    def test_each_split_requires_both_binary_classes(self):
        frame = deterministic_split_fixture()
        train_mask = pd.to_datetime(frame["Date"]) < pd.Timestamp("2017-01-01")
        frame.loc[train_mask, ["label", "fwd20"]] = [1.0, 0.02]
        with self.assertRaisesRegex(ValueError, "Training split must contain both"):
            split_temporal_dataset(frame)

        frame = deterministic_split_fixture()
        test_mask = pd.to_datetime(frame["Date"]) >= pd.Timestamp("2017-02-01")
        frame.loc[test_mask, ["label", "fwd20"]] = [0.0, -0.02]
        with self.assertRaisesRegex(ValueError, "Test split must contain both"):
            split_temporal_dataset(frame)

    def test_training_target_reaching_test_period_is_rejected(self):
        frame = deterministic_split_fixture()
        train_mask = pd.to_datetime(frame["Date"]) < pd.Timestamp("2017-01-01")
        frame.loc[train_mask, "target_date"] = pd.Timestamp("2017-02-01")

        with self.assertRaisesRegex(ValueError, "target dates overlap"):
            split_temporal_dataset(frame)

    def test_empty_or_overlapping_cutoffs_are_rejected(self):
        frame = deterministic_split_fixture()
        with self.assertRaisesRegex(ValueError, "Training split is empty"):
            split_temporal_dataset(frame, train_end="2016-01-01")
        with self.assertRaisesRegex(ValueError, "Test split is empty"):
            split_temporal_dataset(frame, test_start="2018-01-01")
        with self.assertRaisesRegex(ValueError, "must be on or before"):
            split_temporal_dataset(
                frame,
                train_end="2017-03-01",
                test_start="2017-02-01",
            )


if __name__ == "__main__":
    unittest.main()
