"""Feature and target construction for the historical direction baseline."""

import pandas as pd

TARGET_HORIZON = 20
WARMUP_OBSERVATIONS = 50

FEATURE_COLUMNS = [
    "f_ret1",
    "f_ret5",
    "f_ret20",
    "f_px_vs_sma20",
    "f_sma20_vs_sma50",
    "f_vol20",
    "f_volume_ratio",
]

INPUT_COLUMNS = ["Stock", "Date", "AdjClose", "AdjVolume", "ret"]


def build_features_and_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal rolling features and the 20-observation direction target."""
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            "ML input is missing required columns: " + ", ".join(sorted(missing))
        )

    data = frame[INPUT_COLUMNS].copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Stock", "Date"]).reset_index(drop=True)
    grouped = data.groupby("Stock", sort=False)

    data["row_number"] = grouped.cumcount() + 1
    data["sma20"] = grouped["AdjClose"].transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )
    data["sma50"] = grouped["AdjClose"].transform(
        lambda values: values.rolling(50, min_periods=50).mean()
    )
    data["avgvol20"] = grouped["AdjVolume"].transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )
    data["f_ret1"] = data["ret"]
    data["f_ret5"] = data["AdjClose"] / grouped["AdjClose"].shift(5) - 1
    data["f_ret20"] = data["AdjClose"] / grouped["AdjClose"].shift(20) - 1
    data["f_px_vs_sma20"] = data["AdjClose"] / data["sma20"] - 1
    data["f_sma20_vs_sma50"] = data["sma20"] / data["sma50"] - 1
    data["f_vol20"] = grouped["ret"].transform(
        lambda values: values.rolling(20, min_periods=20).std()
    )
    data["f_volume_ratio"] = data["AdjVolume"] / data["avgvol20"]
    data["fwd20"] = (
        grouped["AdjClose"].shift(-TARGET_HORIZON) / data["AdjClose"] - 1
    )
    data["target_date"] = grouped["Date"].shift(-TARGET_HORIZON)
    data["label"] = (data["fwd20"] > 0).astype(float).where(data["fwd20"].notna())

    eligible = data["row_number"] > WARMUP_OBSERVATIONS
    data = data.loc[eligible].dropna(
        subset=[*FEATURE_COLUMNS, "label", "target_date"]
    )
    output_columns = [
        "Stock",
        "Date",
        "AdjClose",
        "AdjVolume",
        "ret",
        *FEATURE_COLUMNS,
        "fwd20",
        "target_date",
        "label",
    ]
    return data[output_columns].reset_index(drop=True)
