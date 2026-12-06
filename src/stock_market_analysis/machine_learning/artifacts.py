"""Non-overwriting model-run artifacts and guarded Spark model loading."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from uuid import uuid4

from stock_market_analysis.machine_learning.features import (
    FEATURE_COLUMNS,
    TARGET_HORIZON,
)

logger = logging.getLogger(__name__)

ARTIFACT_SCHEMA_VERSION = 1
METADATA_FILENAME = "metadata.json"
RUN_OUTPUT_FILENAMES = (
    "predictions.csv",
    "metrics.csv",
    "feature_importance.csv",
    METADATA_FILENAME,
)
MODEL_ARTIFACTS = {
    "Logistic Regression": ("logistic_regression", "LogisticRegressionModel"),
    "Random Forest": ("random_forest", "RandomForestClassificationModel"),
}


class ModelArtifactError(RuntimeError):
    """Raised when an ML model artifact is missing or incompatible."""


def reserve_ml_run(runs_root: Path, run_id: str | None = None) -> tuple[str, Path]:
    """Create a unique run directory without replacing any existing path."""
    runs_root = Path(runs_root).expanduser().resolve()
    if run_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"run-{timestamp}-{uuid4().hex[:8]}"
    if not re.fullmatch(r"run-[A-Za-z0-9_-]+", run_id):
        raise ValueError("ML run IDs must use the 'run-' prefix and safe characters.")

    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / run_id
    run_dir.mkdir(exist_ok=False)
    return run_id, run_dir


def read_ml_metadata(run_dir: Path) -> dict:
    """Read and validate metadata needed to interpret a persisted ML run."""
    metadata_path = Path(run_dir) / METADATA_FILENAME
    if not metadata_path.is_file():
        raise ModelArtifactError(f"ML metadata is missing: {metadata_path}.")
    try:
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactError(
            f"ML metadata cannot be read from {metadata_path}: {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise ModelArtifactError("ML metadata must be a JSON object.")
    if metadata.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ModelArtifactError(
            "ML artifact schema version is unsupported: "
            f"{metadata.get('artifact_schema_version')!r}."
        )
    if metadata.get("feature_columns") != FEATURE_COLUMNS:
        raise ModelArtifactError(
            "ML artifact feature names do not match the current feature schema."
        )
    if metadata.get("target_horizon_observations") != TARGET_HORIZON:
        raise ModelArtifactError(
            "ML artifact target horizon does not match the current target definition."
        )
    if not isinstance(metadata.get("models"), dict):
        raise ModelArtifactError("ML metadata does not list saved models.")
    for model_name, (directory_name, class_name) in MODEL_ARTIFACTS.items():
        model_info = metadata["models"].get(model_name)
        if not isinstance(model_info, dict):
            raise ModelArtifactError(f"ML metadata does not describe {model_name}.")
        if model_info.get("class_name") != class_name:
            raise ModelArtifactError(
                f"ML metadata class does not match the expected {class_name}."
            )
        if model_info.get("artifact") != f"models/{directory_name}":
            raise ModelArtifactError(
                f"ML metadata contains an invalid artifact path for {model_name}."
            )
        if model_info.get("artifact_status") not in {"saved", "failed"}:
            raise ModelArtifactError(
                f"ML metadata contains an invalid artifact status for {model_name}."
            )
    return metadata


def latest_complete_ml_run(runs_root: Path) -> Path | None:
    """Find the newest run with complete evaluation outputs and readable metadata."""
    runs_root = Path(runs_root)
    if not runs_root.is_dir():
        return None

    candidates = sorted(
        (
            path
            for path in runs_root.iterdir()
            if path.is_dir() and path.name.startswith("run-")
        ),
        key=lambda path: path.name,
        reverse=True,
    )
    for run_dir in candidates:
        if any(not (run_dir / name).is_file() for name in RUN_OUTPUT_FILENAMES):
            continue
        try:
            read_ml_metadata(run_dir)
        except ModelArtifactError as exc:
            logger.warning("Ignoring invalid ML output run %s: %s", run_dir, exc)
            continue
        return run_dir
    return None


def load_model_artifact(spark, run_dir: Path, model_name: str):
    """Load a trusted native Spark model after checking its schema and version."""
    metadata = read_ml_metadata(run_dir)
    if model_name not in MODEL_ARTIFACTS:
        raise ModelArtifactError(f"Unsupported ML model name: {model_name}.")
    if metadata.get("spark_version") != spark.version:
        raise ModelArtifactError(
            "Spark model artifact version mismatch: saved with "
            f"{metadata.get('spark_version')!r}, current runtime is {spark.version!r}."
        )

    directory_name, class_name = MODEL_ARTIFACTS[model_name]
    model_info = metadata["models"].get(model_name)
    if not isinstance(model_info, dict):
        raise ModelArtifactError(f"ML metadata does not describe {model_name}.")
    if model_info.get("artifact_status") != "saved":
        detail = model_info.get("artifact_error", "model artifact was not saved")
        raise ModelArtifactError(
            f"Cannot load {model_name} artifact: {detail}."
        )
    if model_info.get("class_name") != class_name:
        raise ModelArtifactError(
            f"ML artifact class does not match the expected {class_name}."
        )

    relative_path = Path(model_info.get("artifact", ""))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ModelArtifactError("ML artifact path must remain inside its run folder.")
    if relative_path != Path("models") / directory_name:
        raise ModelArtifactError(
            f"ML artifact path does not match the expected {model_name} location."
        )
    run_root = Path(run_dir).resolve()
    artifact_path = (run_root / relative_path).resolve()
    if not artifact_path.is_relative_to(run_root):
        raise ModelArtifactError("ML artifact path escapes its run folder.")
    if not artifact_path.is_dir():
        raise ModelArtifactError(
            f"Saved model artifact is missing for {model_name}: {artifact_path}."
        )

    try:
        from pyspark.ml.classification import (
            LogisticRegressionModel,
            RandomForestClassificationModel,
        )
    except ImportError as exc:
        raise ModelArtifactError(
            "PySpark is required to load the saved ML model artifact."
        ) from exc

    model_classes = {
        "Logistic Regression": LogisticRegressionModel,
        "Random Forest": RandomForestClassificationModel,
    }
    try:
        return model_classes[model_name].load(str(artifact_path))
    except Exception as exc:
        raise ModelArtifactError(
            f"Could not load {model_name} artifact from {artifact_path}: {exc}"
        ) from exc
