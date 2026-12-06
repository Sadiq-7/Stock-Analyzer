"""Pooled and per-stock evaluation for binary direction predictions."""

import numpy as np
import pandas as pd

PREDICTION_COLUMNS = ["Stock", "label", "prediction", "score"]


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = labels == 1
    negative = labels == 0
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")

    ranks = pd.Series(scores).rank(method="average").to_numpy()
    positive_rank_sum = ranks[positive].sum()
    return float(
        (positive_rank_sum - positive_count * (positive_count + 1) / 2)
        / (positive_count * negative_count)
    )


def _binary_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    labels = frame["label"].to_numpy(dtype="int64")
    predictions = frame["prediction"].to_numpy(dtype="int64")
    scores = frame["score"].to_numpy(dtype="float64")

    true_positive = int(((labels == 1) & (predictions == 1)).sum())
    true_negative = int(((labels == 0) & (predictions == 0)).sum())
    false_positive = int(((labels == 0) & (predictions == 1)).sum())
    false_negative = int(((labels == 1) & (predictions == 0)).sum())
    positive_rate = float(labels.mean())
    predicted_up_rate = float(predictions.mean())
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    specificity = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive
        else 0.0
    )
    return {
        "test_rows": len(frame),
        "test_up_rate": positive_rate,
        "predicted_up_rate": predicted_up_rate,
        "majority_baseline_accuracy": max(positive_rate, 1 - positive_rate),
        "accuracy": (true_positive + true_negative) / len(frame),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "roc_auc": _roc_auc(labels, scores),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def evaluate_model_predictions(
    predictions: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    """Return pooled and per-stock metrics, with all rates in 0-to-1 units."""
    missing_columns = sorted(set(PREDICTION_COLUMNS) - set(predictions.columns))
    if missing_columns:
        raise ValueError(
            "Predictions are missing required columns: "
            + ", ".join(missing_columns)
        )
    if predictions.empty:
        raise ValueError("Cannot evaluate an empty prediction dataset.")

    data = predictions[PREDICTION_COLUMNS].copy()
    if data["Stock"].isna().any() or data["Stock"].astype(str).str.strip().eq("").any():
        raise ValueError("Predictions contain missing or blank stock symbols.")

    for column in ("label", "prediction", "score"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        values = data[column].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"Predictions contain non-finite {column} values.")

    if not data["label"].isin([0, 1]).all():
        raise ValueError("Actual labels must contain only binary values 0 or 1.")
    if not data["prediction"].isin([0, 1]).all():
        raise ValueError("Predictions must contain only binary values 0 or 1.")
    if not data["score"].between(0, 1).all():
        raise ValueError("Prediction scores must be probabilities between 0 and 1.")

    rows = [
        {
            "model": model_name,
            "scope": "pooled",
            "Stock": "ALL",
            **_binary_metrics(data),
        }
    ]
    for stock, stock_predictions in data.groupby("Stock", sort=True):
        rows.append(
            {
                "model": model_name,
                "scope": "stock",
                "Stock": stock,
                **_binary_metrics(stock_predictions),
            }
        )
    return pd.DataFrame(rows)
