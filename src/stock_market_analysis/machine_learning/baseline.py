"""Validation-selected chronological direction models and holdout evaluation."""

from datetime import datetime, timezone
import json
import logging

import pandas as pd

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.machine_learning.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    ModelArtifactError,
    reserve_ml_run,
)
from stock_market_analysis.machine_learning.evaluation import (
    evaluate_model_predictions,
)
from stock_market_analysis.machine_learning.features import (
    FEATURE_COLUMNS,
    TARGET_HORIZON,
    build_features_and_target,
)
from stock_market_analysis.machine_learning.model_selection import (
    select_best_candidate,
)
from stock_market_analysis.machine_learning.splitting import (
    split_temporal_dataset,
)
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)

TRAIN_END = "2017-01-01"
TEST_START = "2017-02-01"
VALIDATION_FIT_END = "2015-12-01"
VALIDATION_START = "2016-01-04"

MODEL_CANDIDATES = [
    {
        "family": "Logistic Regression",
        "candidate_id": "lr-unregularized",
        "class_name": "LogisticRegressionModel",
        "parameters": {
            "maxIter": 50,
            "regParam": 0.0,
            "elasticNetParam": 0.0,
            "threshold": 0.5,
        },
    },
    {
        "family": "Logistic Regression",
        "candidate_id": "lr-l2-0.01",
        "class_name": "LogisticRegressionModel",
        "parameters": {
            "maxIter": 50,
            "regParam": 0.01,
            "elasticNetParam": 0.0,
            "threshold": 0.5,
        },
    },
    {
        "family": "Logistic Regression",
        "candidate_id": "lr-l2-0.1",
        "class_name": "LogisticRegressionModel",
        "parameters": {
            "maxIter": 50,
            "regParam": 0.1,
            "elasticNetParam": 0.0,
            "threshold": 0.5,
        },
    },
    {
        "family": "Random Forest",
        "candidate_id": "rf-100-depth-6",
        "class_name": "RandomForestClassificationModel",
        "parameters": {"numTrees": 100, "maxDepth": 6, "seed": 42},
    },
    {
        "family": "Random Forest",
        "candidate_id": "rf-100-depth-4",
        "class_name": "RandomForestClassificationModel",
        "parameters": {"numTrees": 100, "maxDepth": 4, "seed": 42},
    },
    {
        "family": "Random Forest",
        "candidate_id": "rf-100-depth-8",
        "class_name": "RandomForestClassificationModel",
        "parameters": {"numTrees": 100, "maxDepth": 8, "seed": 42},
    },
]


def _date_range(frame: pd.DataFrame, column: str) -> dict[str, str]:
    return {
        "start": frame[column].min().date().isoformat(),
        "end": frame[column].max().date().isoformat(),
    }


def _split_metadata(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "stocks": sorted(frame["Stock"].unique().tolist()),
        "feature_date_range": _date_range(frame, "Date"),
        "target_date_range": _date_range(frame, "target_date"),
        "up_fraction": float(frame["label"].mean()),
    }


def _make_estimator(family: str, parameters: dict):
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier

    if family == "Logistic Regression":
        return LogisticRegression(
            labelCol="label",
            featuresCol="features",
            **{
                key: value
                for key, value in parameters.items()
                if key != "threshold"
            },
        ).setThreshold(parameters["threshold"])
    if family == "Random Forest":
        return RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            **parameters,
        )
    raise ValueError(f"Unsupported model family: {family}")


def _model_outputs(model, vectorized, model_name: str, split_name: str) -> pd.DataFrame:
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    predictions = model.transform(vectorized).select(
        "Stock",
        "Date",
        "target_date",
        F.col("label").cast("int").alias("label"),
        F.col("prediction").cast("int").alias("prediction"),
        vector_to_array("probability")[1].alias("score"),
    ).toPandas()
    predictions["model"] = model_name
    predictions["split"] = split_name
    return predictions


def _feature_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_COLUMNS:
        values = frame[feature].astype("float64")
        rows.append(
            {
                "feature": feature,
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "median": float(values.median()),
                "max": float(values.max()),
                "correlation_with_label": float(
                    values.corr(frame["label"].astype("float64"))
                ),
            }
        )
    return pd.DataFrame(rows)


def _class_balance(split_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for split_name, frame in split_frames.items():
        counts = (
            frame["label"]
            .astype(int)
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )
        for label, count in counts.items():
            rows.append(
                {
                    "split": split_name,
                    "label": int(label),
                    "observations": int(count),
                    "fraction": float(count / len(frame)),
                }
            )
    return pd.DataFrame(rows)


def _probability_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split_name, model_name, label), group in predictions.groupby(
        ["split", "model", "label"], sort=True
    ):
        scores = group["score"].astype("float64")
        rows.append(
            {
                "split": split_name,
                "model": model_name,
                "actual_label": int(label),
                "observations": len(scores),
                "mean": float(scores.mean()),
                "median": float(scores.median()),
                "q10": float(scores.quantile(0.1)),
                "q90": float(scores.quantile(0.9)),
                "min": float(scores.min()),
                "max": float(scores.max()),
            }
        )
    return pd.DataFrame(rows)


def _configured_parameters(family: str, parameters: dict) -> dict:
    if family == "Random Forest":
        return {
            **parameters,
            "featureSubsetStrategy": "auto",
            "subsamplingRate": 1.0,
        }
    return {**parameters, "standardization": True}


def _validation_metrics_for(
    metrics: pd.DataFrame, family: str, candidate_id: str
) -> dict[str, float]:
    row = metrics.loc[
        (metrics["family"] == family)
        & (metrics["candidate_id"] == candidate_id)
        & (metrics["scope"] == "pooled")
    ].iloc[0]
    return {
        key: float(row[key])
        for key in ("roc_auc", "balanced_accuracy", "accuracy", "f1")
    }


def run_baseline_model(settings: Settings | None = None) -> None:
    """Select parameters on a purged historical validation period, then test once."""
    settings = settings or get_settings()
    if not settings.clean_parquet_path.is_file():
        raise FileNotFoundError(
            f"Cleaned Parquet data is missing: {settings.clean_parquet_path}"
        )

    spark = create_spark("ML")
    fit = validation = train = test = None
    try:
        from pyspark.ml.feature import VectorAssembler

        source = pd.read_parquet(
            settings.clean_parquet_path,
            columns=["Stock", "Date", "AdjClose", "AdjVolume", "ret"],
        )
        feature_frame = build_features_and_target(source)
        historical_training = feature_frame.loc[
            feature_frame["Date"] < pd.Timestamp(TRAIN_END)
        ].copy()
        fit_frame, validation_frame = split_temporal_dataset(
            historical_training,
            train_end=VALIDATION_FIT_END,
            test_start=VALIDATION_START,
        )
        if fit_frame["target_date"].max() >= validation_frame["Date"].min():
            raise ValueError(
                "Validation target-date embargo failed: fitting labels reach "
                "the validation feature-date period."
            )

        run_id, run_dir = reserve_ml_run(settings.results_dir / "ml_runs")
        (run_dir / "models").mkdir(exist_ok=False)
        model_paths = {
            "Logistic Regression": run_dir / "models" / "logistic_regression",
            "Random Forest": run_dir / "models" / "random_forest",
        }
        output_paths = [
            run_dir / name
            for name in (
                "validation_predictions.csv",
                "validation_metrics.csv",
                "predictions.csv",
                "metrics.csv",
                "confusion_matrix.csv",
                "feature_importance.csv",
                "feature_diagnostics.csv",
                "class_balance.csv",
                "probability_summary.csv",
                "metadata.json",
            )
        ] + list(model_paths.values())
        existing_paths = [path for path in output_paths if path.exists()]
        if existing_paths:
            raise FileExistsError(
                "Refusing to overwrite existing ML artifacts: "
                + ", ".join(str(path) for path in existing_paths)
            )
        logger.info("Reserved ML run %s under %s", run_id, run_dir)

        assembler = VectorAssembler(
            inputCols=FEATURE_COLUMNS,
            outputCol="features",
            handleInvalid="error",
        )
        fit = spark.createDataFrame(fit_frame).cache()
        validation = spark.createDataFrame(validation_frame).cache()
        fit_vector = assembler.transform(fit)
        validation_vector = assembler.transform(validation)

        candidate_prediction_frames = []
        candidate_metric_frames = []
        for candidate in MODEL_CANDIDATES:
            model_name = f"{candidate['family']} / {candidate['candidate_id']}"
            model = _make_estimator(
                candidate["family"], candidate["parameters"]
            ).fit(fit_vector)
            predictions = _model_outputs(
                model, validation_vector, model_name, "validation"
            )
            metrics = evaluate_model_predictions(predictions, model_name)
            metrics["family"] = candidate["family"]
            metrics["candidate_id"] = candidate["candidate_id"]
            metrics["parameters"] = json.dumps(
                candidate["parameters"], sort_keys=True
            )
            candidate_prediction_frames.append(predictions)
            candidate_metric_frames.append(metrics)
            pooled = metrics.loc[metrics["scope"] == "pooled"].iloc[0]
            print(
                f"Validation {model_name}: ROC AUC={pooled['roc_auc']:.3f}, "
                f"balanced accuracy={pooled['balanced_accuracy']:.3f}"
            )

        validation_predictions = pd.concat(
            candidate_prediction_frames, ignore_index=True
        )
        validation_metrics = pd.concat(candidate_metric_frames, ignore_index=True)
        selected_ids = {
            family: select_best_candidate(validation_metrics, family)
            for family in ("Logistic Regression", "Random Forest")
        }
        selected_candidates = {
            family: next(
                candidate
                for candidate in MODEL_CANDIDATES
                if candidate["family"] == family
                and candidate["candidate_id"] == selected_ids[family]
            )
            for family in selected_ids
        }

        # The final holdout is not scored until validation selection is fixed.
        train_frame, test_frame = split_temporal_dataset(feature_frame)
        if train_frame["target_date"].max() >= test_frame["Date"].min():
            raise ValueError(
                "Final test target-date embargo failed: training labels reach "
                "the test feature-date period."
            )
        train = spark.createDataFrame(train_frame).cache()
        test = spark.createDataFrame(test_frame).cache()
        train_vector = assembler.transform(train)
        test_vector = assembler.transform(test)
        print(
            f"Selected by validation ROC AUC: "
            f"Logistic Regression={selected_ids['Logistic Regression']}, "
            f"Random Forest={selected_ids['Random Forest']}"
        )
        print(
            f"Final chronological holdout: {train.count():,} train rows, "
            f"{test.count():,} test rows; test UP rate="
            f"{test_frame['label'].mean():.4f}"
        )

        test_prediction_frames = []
        metric_frames = []
        importance_rows = []
        fitted_models = {}
        model_metadata = {}
        for family, candidate in selected_candidates.items():
            model = _make_estimator(
                family, candidate["parameters"]
            ).fit(train_vector)
            predictions = _model_outputs(model, test_vector, family, "test")
            model_metrics = evaluate_model_predictions(predictions, family)
            metric_frames.append(model_metrics)
            pooled = model_metrics.loc[
                model_metrics["scope"] == "pooled"
            ].iloc[0]
            print(
                f"Final holdout {family}: accuracy={pooled['accuracy']:.4f}, "
                f"precision={pooled['precision']:.4f}, "
                f"recall={pooled['recall']:.4f}, f1={pooled['f1']:.4f}, "
                f"ROC AUC={pooled['roc_auc']:.4f}, "
                f"confusion TN/FP/FN/TP="
                f"{pooled['true_negative']}/{pooled['false_positive']}/"
                f"{pooled['false_negative']}/{pooled['true_positive']}"
            )
            test_prediction_frames.append(predictions)
            fitted_models[family] = model
            model_metadata[family] = {
                "class_name": candidate["class_name"],
                "artifact": model_paths[family].relative_to(run_dir).as_posix(),
                "selected_candidate": candidate["candidate_id"],
                "parameters": {
                    "configured": _configured_parameters(
                        family, candidate["parameters"]
                    ),
                    "effective": {
                        parameter.name: value
                        for parameter, value in model.extractParamMap().items()
                    },
                },
                "validation_metrics": _validation_metrics_for(
                    validation_metrics, family, candidate["candidate_id"]
                ),
                "artifact_status": "pending",
            }
            if family == "Random Forest":
                importance = sorted(
                    zip(FEATURE_COLUMNS, model.featureImportances.toArray()),
                    key=lambda item: -item[1],
                )
                importance_rows.extend(
                    {
                        "model": family,
                        "rank": rank,
                        "feature": feature,
                        "importance": float(value),
                    }
                    for rank, (feature, value) in enumerate(importance, start=1)
                )

        test_predictions = pd.concat(test_prediction_frames, ignore_index=True)
        test_metrics = pd.concat(metric_frames, ignore_index=True)
        confusion_columns = [
            "model",
            "scope",
            "Stock",
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
        ]
        validation_predictions.to_csv(
            run_dir / "validation_predictions.csv", index=False
        )
        validation_metrics.to_csv(run_dir / "validation_metrics.csv", index=False)
        test_predictions.to_csv(run_dir / "predictions.csv", index=False)
        test_metrics.to_csv(run_dir / "metrics.csv", index=False)
        test_metrics[confusion_columns].to_csv(
            run_dir / "confusion_matrix.csv", index=False
        )
        pd.DataFrame(importance_rows).to_csv(
            run_dir / "feature_importance.csv", index=False
        )
        _feature_diagnostics(fit_frame).to_csv(
            run_dir / "feature_diagnostics.csv", index=False
        )
        _class_balance(
            {
                "validation_fit": fit_frame,
                "validation": validation_frame,
                "final_train": train_frame,
                "final_test": test_frame,
            }
        ).to_csv(run_dir / "class_balance.csv", index=False)
        _probability_summary(
            pd.concat(
                [validation_predictions, test_predictions],
                ignore_index=True,
            )
        ).to_csv(run_dir / "probability_summary.csv", index=False)

        model_artifact_errors = {}
        for family, model in fitted_models.items():
            try:
                model.write().save(str(model_paths[family]))
            except Exception as exc:
                lines = str(exc).splitlines()
                detail = next(
                    (line.strip() for line in lines if "HADOOP_HOME" in line),
                    lines[0] if lines else repr(exc),
                )
                error = f"{type(exc).__name__}: {detail}"[:500]
                model_metadata[family]["artifact_status"] = "failed"
                model_metadata[family]["artifact_error"] = error
                model_artifact_errors[family] = error
                logger.exception("Could not persist the %s model artifact", family)
            else:
                model_metadata[family]["artifact_status"] = "saved"

        metadata = {
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "spark_version": spark.version,
            "input_dataset": settings.clean_parquet_path.name,
            "feature_columns": FEATURE_COLUMNS,
            "target_horizon_observations": TARGET_HORIZON,
            "target_definition": (
                "1 when adjusted close after 20 stock observations is higher "
                "than the feature-date adjusted close; otherwise 0."
            ),
            "validation": {
                "selection_metric": "pooled ROC AUC, then balanced accuracy",
                "fit_end_exclusive": VALIDATION_FIT_END,
                "validation_start_inclusive": VALIDATION_START,
                "fit": _split_metadata(fit_frame),
                "validation": _split_metadata(validation_frame),
                "fit_target_dates_precede_validation_features": bool(
                    fit_frame["target_date"].max()
                    < validation_frame["Date"].min()
                ),
                "selected_candidates": selected_ids,
                "candidate_metrics_file": "validation_metrics.csv",
            },
            "temporal_split": {
                "train_end_exclusive": TRAIN_END,
                "test_start_inclusive": TEST_START,
                "train": _split_metadata(train_frame),
                "test": _split_metadata(test_frame),
                "training_target_dates_precede_test_features": bool(
                    train_frame["target_date"].max() < test_frame["Date"].min()
                ),
                "test_scored_after_validation_selection": True,
            },
            "models": model_metadata,
            "model_artifacts_status": (
                "failed" if model_artifact_errors else "saved"
            ),
            "model_artifact_errors": model_artifact_errors,
            "metric_units": {
                "test_rows": "observation count",
                "accuracy": "fraction from 0 to 1",
                "precision": "fraction from 0 to 1",
                "recall": "fraction from 0 to 1",
                "specificity": "fraction from 0 to 1",
                "balanced_accuracy": "fraction from 0 to 1",
                "f1": "fraction from 0 to 1",
                "roc_auc": "fraction from 0 to 1; null when a stock has one class",
                "confusion_counts": "observation counts",
            },
            "outputs": {
                "validation_predictions": "validation_predictions.csv",
                "validation_metrics": "validation_metrics.csv",
                "predictions": "predictions.csv",
                "metrics": "metrics.csv",
                "confusion_matrix": "confusion_matrix.csv",
                "feature_importance": "feature_importance.csv",
                "feature_diagnostics": "feature_diagnostics.csv",
                "class_balance": "class_balance.csv",
                "probability_summary": "probability_summary.csv",
            },
        }
        temporary_metadata_path = run_dir / "metadata.json.tmp"
        with temporary_metadata_path.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, allow_nan=False)
            file.write("\n")
        temporary_metadata_path.replace(run_dir / "metadata.json")
        if model_artifact_errors:
            raise ModelArtifactError(
                "Validation-selected holdout metrics were saved, but Spark-native "
                "model persistence failed: "
                + "; ".join(
                    f"{family}: {error}"
                    for family, error in model_artifact_errors.items()
                )
            )
        print(f"Saved validation and final holdout outputs under: {run_dir}")
    except Exception:
        logger.exception("Machine-learning workflow failed")
        raise
    finally:
        for frame in (fit, validation, train, test):
            if frame is not None:
                frame.unpersist()
        spark.stop()
