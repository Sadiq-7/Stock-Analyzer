import json
import tempfile
import unittest
from pathlib import Path

from stock_market_analysis.machine_learning.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    MODEL_ARTIFACTS,
    ModelArtifactError,
    latest_complete_ml_run,
    load_model_artifact,
    read_ml_metadata,
    reserve_ml_run,
)
from stock_market_analysis.machine_learning.features import (
    FEATURE_COLUMNS,
    TARGET_HORIZON,
)


def valid_metadata():
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "target_horizon_observations": TARGET_HORIZON,
        "spark_version": "4.2.0",
        "models": {
            name: {
                "class_name": class_name,
                "artifact": f"models/{directory_name}",
                "artifact_status": "saved",
            }
            for name, (directory_name, class_name) in MODEL_ARTIFACTS.items()
        },
    }


class MLArtifactTests(unittest.TestCase):
    def test_run_reservation_never_replaces_existing_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_root = Path(temporary_directory)
            existing_run = runs_root / "run-reserved"
            existing_run.mkdir()
            marker = existing_run / "keep.txt"
            marker.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                reserve_ml_run(runs_root, "run-reserved")

            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_run_id_cannot_escape_the_configured_root(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "safe characters"):
                reserve_ml_run(Path(temporary_directory), "run-../outside")

    def test_missing_and_incompatible_metadata_raise_clear_errors(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory) / "run-test"
            run_dir.mkdir()
            with self.assertRaisesRegex(ModelArtifactError, "metadata is missing"):
                read_ml_metadata(run_dir)

            metadata = valid_metadata()
            metadata["target_horizon_observations"] = TARGET_HORIZON + 1
            (run_dir / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ModelArtifactError, "target horizon"):
                read_ml_metadata(run_dir)

    def test_latest_run_skips_incomplete_output_bundles(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_root = Path(temporary_directory)
            _, run_dir = reserve_ml_run(runs_root, "run-incomplete")
            (run_dir / "metrics.csv").write_text("model\n", encoding="utf-8")

            self.assertIsNone(latest_complete_ml_run(runs_root))

    def test_latest_run_selects_a_complete_bundle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_root = Path(temporary_directory)
            _, run_dir = reserve_ml_run(runs_root, "run-complete")
            for filename in (
                "predictions.csv",
                "metrics.csv",
                "feature_importance.csv",
            ):
                (run_dir / filename).write_text("header\n", encoding="utf-8")
            for directory_name, _ in MODEL_ARTIFACTS.values():
                (run_dir / "models" / directory_name).mkdir(parents=True)
            (run_dir / "metadata.json").write_text(
                json.dumps(valid_metadata()), encoding="utf-8"
            )

            self.assertEqual(
                latest_complete_ml_run(runs_root).resolve(), run_dir.resolve()
            )

    def test_latest_run_keeps_evaluation_outputs_when_model_save_failed(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_root = Path(temporary_directory)
            _, run_dir = reserve_ml_run(runs_root, "run-evaluated")
            for filename in (
                "predictions.csv",
                "metrics.csv",
                "feature_importance.csv",
            ):
                (run_dir / filename).write_text("header\n", encoding="utf-8")
            metadata = valid_metadata()
            metadata["models"]["Logistic Regression"]["artifact_status"] = "failed"
            metadata["models"]["Logistic Regression"]["artifact_error"] = (
                "Missing Windows Hadoop utilities."
            )
            (run_dir / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )

            self.assertEqual(
                latest_complete_ml_run(runs_root).resolve(), run_dir.resolve()
            )

    def test_missing_and_incompatible_model_artifacts_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            (run_dir / "metadata.json").write_text(
                json.dumps(valid_metadata()), encoding="utf-8"
            )
            spark = type("SparkVersion", (), {"version": "4.2.0"})()
            with self.assertRaisesRegex(ModelArtifactError, "artifact is missing"):
                load_model_artifact(spark, run_dir, "Logistic Regression")

            metadata = valid_metadata()
            metadata["spark_version"] = "3.5.0"
            (run_dir / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ModelArtifactError, "version mismatch"):
                load_model_artifact(spark, run_dir, "Logistic Regression")

            metadata["spark_version"] = "4.2.0"
            metadata["models"]["Logistic Regression"]["artifact_status"] = "failed"
            metadata["models"]["Logistic Regression"]["artifact_error"] = (
                "Native persistence was unavailable."
            )
            (run_dir / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ModelArtifactError, "persistence was unavailable"):
                load_model_artifact(spark, run_dir, "Logistic Regression")


if __name__ == "__main__":
    unittest.main()
