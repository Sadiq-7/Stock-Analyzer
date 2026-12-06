"""Shared paths and runtime settings for the stock analysis project."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _configured_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    raw_stocks_dir: Path
    yahoo_actions_dir: Path
    validation_report_path: Path
    metadata_path: Path
    clean_parquet_path: Path
    results_dir: Path
    charts_dir: Path
    results_10y_path: Path
    correlation_matrix_path: Path
    sector_summary_path: Path
    sector_yearly_path: Path
    ml_predictions_path: Path
    ml_metrics_path: Path
    feature_importance_path: Path
    hadoop_results_path: Path
    mongo_uri: str
    mongo_database: str
    mongo_collection: str
    mongo_metadata_collection: str
    spark_master: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return settings, allowing paths and service addresses to be overridden."""
    project_root = _configured_path("STOCK_ANALYSIS_ROOT", PROJECT_ROOT)
    data_dir = _configured_path("STOCK_ANALYSIS_DATA_DIR", project_root / "data")
    results_dir = _configured_path("STOCK_ANALYSIS_RESULTS_DIR", project_root)
    charts_dir = _configured_path("STOCK_ANALYSIS_CHARTS_DIR", project_root / "charts")
    return Settings(
        project_root=project_root,
        data_dir=data_dir,
        raw_stocks_dir=_configured_path(
            "STOCK_ANALYSIS_STOCKS_DIR", data_dir / "stocks"
        ),
        yahoo_actions_dir=_configured_path(
            "STOCK_ANALYSIS_YAHOO_ACTIONS", data_dir / "yahoo_actions"
        ),
        validation_report_path=_configured_path(
            "STOCK_ANALYSIS_VALIDATION_REPORT",
            data_dir / "validation_report.csv",
        ),
        metadata_path=_configured_path(
            "STOCK_ANALYSIS_METADATA", data_dir / "stock_metadata.csv"
        ),
        clean_parquet_path=_configured_path(
            "STOCK_ANALYSIS_PARQUET", data_dir / "clean_stocks.parquet"
        ),
        results_dir=results_dir,
        charts_dir=charts_dir,
        results_10y_path=_configured_path(
            "STOCK_ANALYSIS_RESULTS_CSV", results_dir / "results_10y.csv"
        ),
        correlation_matrix_path=_configured_path(
            "STOCK_ANALYSIS_CORRELATION_CSV", results_dir / "corr_matrix.csv"
        ),
        sector_summary_path=_configured_path(
            "STOCK_ANALYSIS_SECTOR_SUMMARY_CSV", results_dir / "sector_summary.csv"
        ),
        sector_yearly_path=_configured_path(
            "STOCK_ANALYSIS_SECTOR_YEARLY_CSV", results_dir / "sector_yearly.csv"
        ),
        ml_predictions_path=_configured_path(
            "STOCK_ANALYSIS_ML_PREDICTIONS_CSV",
            results_dir / "ml_predictions.csv",
        ),
        ml_metrics_path=_configured_path(
            "STOCK_ANALYSIS_ML_METRICS_CSV", results_dir / "ml_metrics.csv"
        ),
        feature_importance_path=_configured_path(
            "STOCK_ANALYSIS_FEATURE_IMPORTANCE_CSV",
            results_dir / "feature_importance.csv",
        ),
        hadoop_results_path=_configured_path(
            "STOCK_ANALYSIS_HADOOP_RESULTS",
            results_dir / "hadoop_stock_ranges.tsv",
        ),
        mongo_uri=os.environ.get(
            "STOCK_ANALYSIS_MONGO_URI", "mongodb://localhost:27017"
        ),
        mongo_database=os.environ.get("STOCK_ANALYSIS_MONGO_DATABASE", "stockdb"),
        mongo_collection=os.environ.get("STOCK_ANALYSIS_MONGO_COLLECTION", "prices"),
        mongo_metadata_collection=os.environ.get(
            "STOCK_ANALYSIS_MONGO_METADATA_COLLECTION", "stock_metadata"
        ),
        spark_master=os.environ.get("STOCK_ANALYSIS_SPARK_MASTER", "local[*]"),
    )
