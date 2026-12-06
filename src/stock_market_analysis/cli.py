"""Command-line entry point for project workflows."""

import argparse
import importlib
import logging
from collections.abc import Sequence

from stock_market_analysis.logging_config import configure_logging

logger = logging.getLogger(__name__)

COMMANDS = {
    "inspect": ("Inspect source CSV data", "ingestion.raw_data", "inspect_data"),
    "explore": ("Explore source coverage and quality", "ingestion.raw_data", "explore_source"),
    "explore-returns": ("Inspect raw daily returns", "ingestion.raw_data", "explore_returns"),
    "inspect-metadata": ("Inspect stock metadata", "ingestion.raw_data", "inspect_metadata"),
    "build-clean": ("Build adjusted Parquet data", "preprocessing.cleaning", "build_clean_data"),
    "download-data": ("Download genuine Yahoo historical stock data", "ingestion.downloader", "download_historical_data"),
    "build-clean-yahoo": ("Build Parquet from raw Yahoo data", "preprocessing.cleaning", "build_yahoo_clean_data"),
    "split-candidates": ("Find candidate split events", "preprocessing.corporate_actions", "find_split_candidates"),
    "review-splits": ("Review split-ratio candidates", "preprocessing.corporate_actions", "review_split_smoothing"),
    "summary": ("Create the ten-year stock summary", "analytics.returns", "run_ten_year_summary"),
    "sectors": ("Create sector performance summaries", "analytics.sectors", "run_sector_analysis"),
    "correlations": ("Create the return correlation matrix", "analytics.correlation", "run_correlation_analysis"),
    "moving-average": ("Analyze moving-average crossovers", "analytics.moving_average", "run_moving_average_analysis"),
    "isolated-drops": ("Inspect isolated daily stock drops", "analytics.diagnostics", "inspect_isolated_drops"),
    "model": ("Run the existing ML baseline", "machine_learning.baseline", "run_baseline_model"),
    "load-mongo": ("Validate and upsert MongoDB data from Parquet", "mongodb.loader", "load_clean_data"),
    "mongo": ("Open the MongoDB analysis menu", "mongodb.app", "run_mongo_app"),
    "mongo-index-crud": ("Inspect MongoDB indexes and query plans", "mongodb.index_crud", "run_index_crud_demo"),
    "compare-timing": ("Compare MongoDB and Spark query timing", "mongodb.benchmark", "compare_query_timing"),
    "charts": ("Generate project charts", "dashboard.charts", "generate_charts"),
    "test-spark": ("Run a Spark startup smoke test", "runtime", "run_spark_smoke_test"),
    "hadoop-analytics": ("Run Hadoop Streaming stock and industry analytics", "hadoop.streaming", "run_hadoop_analytics"),
    "verify-models": ("Verify native Spark model save and reload parity", "machine_learning.verification", "verify_latest_model_artifacts"),
}

LEGACY_COMMANDS = {
    "load_data.py": "inspect",
    "explore.py": "explore",
    "explore2.py": "explore-returns",
    "meta.py": "inspect-metadata",
    "build_clean.py": "build-clean",
    "splits.py": "split-candidates",
    "splits2.py": "review-splits",
    "analysis1.py": "summary",
    "sectors.py": "sectors",
    "correlation.py": "correlations",
    "moving_avg.py": "moving-average",
    "check_drops.py": "isolated-drops",
    "ml_model.py": "model",
    "load_mongo.py": "load-mongo",
    "mongo_app.py": "mongo",
    "mongo_index_crud.py": "mongo-index-crud",
    "compare_timing.py": "compare-timing",
    "charts.py": "charts",
    "test_spark.py": "test-spark",
}


def _run(command: str, arguments: argparse.Namespace | None = None) -> None:
    if command not in COMMANDS:
        raise ValueError(f"Unknown command: {command}")
    _, module_name, function_name = COMMANDS[command]
    module = importlib.import_module(f"stock_market_analysis.{module_name}")
    function = getattr(module, function_name)
    if command == "download-data":
        function(
            symbols=arguments.symbols if arguments else None,
            start=arguments.start if arguments else "2011-05-02",
            end=arguments.end if arguments else "2021-04-30",
        )
        return
    function()


def run_legacy_script(script_name: str) -> int:
    """Execute a legacy root script through the new package command."""
    command = LEGACY_COMMANDS.get(script_name)
    if command is None:
        raise ValueError(f"No package command is registered for {script_name}")
    return run_command(command)


def run_command(command: str) -> int:
    configure_logging()
    try:
        _run(command)
    except Exception:
        logger.exception("Command '%s' failed", command)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stock-analysis",
        description="Stock market analysis workflows",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, (help_text, _, _) in COMMANDS.items():
        command_parser = subparsers.add_parser(command, help=help_text)
        if command == "download-data":
            command_parser.add_argument(
                "--symbols",
                nargs="+",
                help="Project symbols or Yahoo tickers to download",
            )
            command_parser.add_argument(
                "--start",
                default="2011-05-02",
                help="Inclusive historical start date (YYYY-MM-DD)",
            )
            command_parser.add_argument(
                "--end",
                default="2021-04-30",
                help="Exclusive historical end date (YYYY-MM-DD)",
            )
    arguments = parser.parse_args(argv)
    configure_logging()
    try:
        _run(arguments.command, arguments)
    except Exception:
        logger.exception("Command '%s' failed", arguments.command)
        return 1
    return 0
