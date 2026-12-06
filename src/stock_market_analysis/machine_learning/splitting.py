"""Validation and chronological splitting for ML feature rows."""

import numpy as np
import pandas as pd

from stock_market_analysis.machine_learning.features import FEATURE_COLUMNS

TRAIN_END = "2017-01-01"
TEST_START = "2017-02-01"

REQUIRED_COLUMNS = [
    "Stock",
    "Date",
    "target_date",
    "AdjClose",
    "AdjVolume",
    "ret",
    "fwd20",
    "label",
    *FEATURE_COLUMNS,
]
NUMERIC_COLUMNS = [
    "AdjClose",
    "AdjVolume",
    "ret",
    "fwd20",
    "label",
    *FEATURE_COLUMNS,
]


def validate_feature_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate feature rows before splitting or fitting a classifier."""
    if frame.empty:
        raise ValueError("ML feature dataset is empty.")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "ML feature dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    data = frame.copy()
    missing_values = data[REQUIRED_COLUMNS].isna().sum()
    missing_values = missing_values[missing_values > 0]
    if not missing_values.empty:
        detail = ", ".join(
            f"{column}={count}" for column, count in missing_values.items()
        )
        raise ValueError(f"ML feature dataset contains missing values: {detail}")

    if data["Stock"].astype(str).str.strip().eq("").any():
        raise ValueError("ML feature dataset contains blank stock symbols.")

    for column in ("Date", "target_date"):
        data[column] = pd.to_datetime(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(
                f"ML feature dataset contains invalid {column} values."
            )
        if data[column].dt.tz is not None:
            raise ValueError(
                f"ML {column} values must be timezone-naive exchange dates."
            )

    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any():
            raise ValueError(
                f"ML feature dataset contains non-numeric values in {column}."
            )
        if not np.isfinite(values.to_numpy(dtype="float64")).all():
            raise ValueError(
                f"ML feature dataset contains infinite or non-finite values in {column}."
            )
        data[column] = values

    invalid_labels = ~data["label"].isin([0.0, 1.0])
    if invalid_labels.any():
        raise ValueError("ML labels must be binary values 0 or 1.")

    invalid_target_dates = data["target_date"] <= data["Date"]
    if invalid_target_dates.any():
        raise ValueError("ML target dates must be after their feature dates.")

    return data


def _validate_class_coverage(frame: pd.DataFrame, split_name: str) -> None:
    observed = set(frame["label"].unique())
    missing = {0.0, 1.0} - observed
    if missing:
        missing_labels = ", ".join(str(int(label)) for label in sorted(missing))
        raise ValueError(
            f"{split_name} split must contain both classes 0 and 1; "
            f"missing class(es): {missing_labels}."
        )


def split_temporal_dataset(
    frame: pd.DataFrame,
    train_end: str = TRAIN_END,
    test_start: str = TEST_START,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and split rows without target-date overlap into the test period."""
    data = validate_feature_rows(frame)
    train_end_date = pd.Timestamp(train_end)
    test_start_date = pd.Timestamp(test_start)
    if train_end_date > test_start_date:
        raise ValueError("Exclusive train_end must be on or before test_start.")

    train = data.loc[data["Date"] < train_end_date].copy()
    test = data.loc[data["Date"] >= test_start_date].copy()
    if train.empty:
        raise ValueError(
            f"Training split is empty before exclusive cutoff {train_end_date.date()}."
        )
    if test.empty:
        raise ValueError(
            f"Test split is empty on or after start date {test_start_date.date()}."
        )

    train_feature_end = train["Date"].max()
    test_feature_start = test["Date"].min()
    if train_feature_end >= test_feature_start:
        raise ValueError(
            "Training feature dates must be strictly earlier than test feature dates."
        )

    train_target_end = train["target_date"].max()
    if train_target_end >= test_feature_start:
        raise ValueError(
            "Training target dates overlap the test feature-date period: "
            f"latest training target is {train_target_end.date()}, while test "
            f"features begin {test_feature_start.date()}."
        )

    _validate_class_coverage(train, "Training")
    _validate_class_coverage(test, "Test")
    return (
        train.sort_values(["Stock", "Date"]).reset_index(drop=True),
        test.sort_values(["Stock", "Date"]).reset_index(drop=True),
    )
