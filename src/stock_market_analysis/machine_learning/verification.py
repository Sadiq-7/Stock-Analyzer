"""Verify Spark-native model artifacts against their saved holdout outputs."""

import numpy as np
import pandas as pd

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.machine_learning.artifacts import (
    ModelArtifactError,
    latest_complete_ml_run,
    load_model_artifact,
    read_ml_metadata,
)
from stock_market_analysis.machine_learning.evaluation import evaluate_model_predictions
from stock_market_analysis.machine_learning.features import (
    FEATURE_COLUMNS,
    build_features_and_target,
)
from stock_market_analysis.machine_learning.splitting import (
    split_temporal_dataset,
)
from stock_market_analysis.runtime import create_spark


def compare_prediction_frames(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    model_name: str,
) -> int:
    """Require rowwise labels, classes, and probabilities to survive persistence."""
    required = {"Stock", "Date", "target_date", "label", "prediction", "score"}
    for label, frame in (("saved", expected), ("reloaded", actual)):
        missing = required - set(frame.columns)
        if missing:
            raise ModelArtifactError(
                f"{label} predictions for {model_name} are missing: "
                + ", ".join(sorted(missing))
            )
        if frame.duplicated(["Stock", "Date"]).any():
            raise ModelArtifactError(
                f"{label} predictions for {model_name} have duplicate Stock/Date keys."
            )

    left = expected[list(required)].copy()
    right = actual[list(required)].copy()
    for frame in (left, right):
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame["target_date"] = pd.to_datetime(
            frame["target_date"], errors="coerce"
        )
        if frame[["Date", "target_date"]].isna().any().any():
            raise ModelArtifactError(
                f"{model_name} predictions contain invalid dates."
            )

    merged = left.merge(
        right,
        on=["Stock", "Date"],
        how="outer",
        suffixes=("_saved", "_reloaded"),
        validate="one_to_one",
        indicator=True,
    )
    if len(merged) != len(expected) or not merged["_merge"].eq("both").all():
        raise ModelArtifactError(
            f"{model_name} reloaded predictions do not cover the saved holdout rows."
        )
    for column in ("target_date", "label", "prediction"):
        if not merged[f"{column}_saved"].equals(merged[f"{column}_reloaded"]):
            raise ModelArtifactError(
                f"{model_name} {column} differs after model reload."
            )
    try:
        saved_scores = pd.to_numeric(
            merged["score_saved"], errors="raise"
        ).to_numpy(dtype="float64")
        reloaded_scores = pd.to_numeric(
            merged["score_reloaded"], errors="raise"
        ).to_numpy(dtype="float64")
    except (TypeError, ValueError) as exc:
        raise ModelArtifactError(
            f"{model_name} probabilities are not numeric."
        ) from exc
    if not np.isfinite(saved_scores).all() or not np.isfinite(reloaded_scores).all():
        raise ModelArtifactError(f"{model_name} probabilities are non-finite.")
    if not np.allclose(saved_scores, reloaded_scores, rtol=1e-8, atol=1e-10):
        maximum_difference = float(np.max(np.abs(saved_scores - reloaded_scores)))
        raise ModelArtifactError(
            f"{model_name} probabilities changed after reload "
            f"(max absolute difference {maximum_difference:.3g})."
        )
    return len(merged)


def verify_latest_model_artifacts(settings: Settings | None = None) -> dict[str, int]:
    """Reload both native models and compare predictions without fitting."""
    settings = settings or get_settings()
    if not settings.clean_parquet_path.is_file():
        raise FileNotFoundError(
            f"Cleaned Parquet data is missing: {settings.clean_parquet_path}"
        )
    run_dir = latest_complete_ml_run(settings.results_dir / "ml_runs")
    if run_dir is None:
        raise FileNotFoundError("No complete ML run is available for verification.")
    metadata = read_ml_metadata(run_dir)
    if metadata.get("model_artifacts_status") != "saved":
        raise ModelArtifactError(
            f"Run {run_dir.name} does not report successful model persistence."
        )
    prediction_path = run_dir / "predictions.csv"
    if not prediction_path.is_file():
        raise ModelArtifactError(f"Saved predictions are missing: {prediction_path}.")
    expected = pd.read_csv(prediction_path)
    required = {"model", "Stock", "Date", "target_date", "label", "prediction", "score"}
    if required - set(expected.columns):
        raise ModelArtifactError("Saved prediction CSV has an incompatible schema.")

    source = pd.read_parquet(
        settings.clean_parquet_path,
        columns=["Stock", "Date", "AdjClose", "AdjVolume", "ret"],
    )
    _, test_frame = split_temporal_dataset(
        build_features_and_target(source)
    )
    spark = create_spark("MLArtifactVerification")
    try:
        from pyspark.ml.feature import VectorAssembler
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import functions as F

        vectorized = VectorAssembler(
            inputCols=FEATURE_COLUMNS,
            outputCol="features",
            handleInvalid="error",
        ).transform(spark.createDataFrame(test_frame))
        verified = {}
        for model_name in ("Logistic Regression", "Random Forest"):
            model_expected = expected.loc[
                expected["model"] == model_name,
                [
                    "Stock",
                    "Date",
                    "target_date",
                    "label",
                    "prediction",
                    "score",
                ],
            ]
            model = load_model_artifact(spark, run_dir, model_name)
            actual = model.transform(vectorized).select(
                "Stock",
                "Date",
                "target_date",
                F.col("label").cast("int").alias("label"),
                F.col("prediction").cast("int").alias("prediction"),
                vector_to_array("probability")[1].alias("score"),
            ).toPandas()
            verified[model_name] = compare_prediction_frames(
                model_expected, actual, model_name
            )
            metrics = evaluate_model_predictions(actual, model_name)
            pooled = metrics.loc[metrics["scope"] == "pooled"].iloc[0]
            print(
                f"{model_name}: native save/reload parity verified for "
                f"{verified[model_name]:,} rows; holdout AUC={pooled['roc_auc']:.4f}"
            )
        return verified
    finally:
        spark.stop()
