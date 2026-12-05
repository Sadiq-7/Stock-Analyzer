"""Optional runtime integrations loaded only when a workflow needs them."""

import logging

from stock_market_analysis.config import get_settings

logger = logging.getLogger(__name__)


def create_spark(app_name: str):
    """Create the configured Spark session or raise a clear dependency error."""
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:
        raise RuntimeError(
            "PySpark is required for this workflow. Install requirements.txt first."
        ) from exc

    settings = get_settings()
    spark = (
        SparkSession.builder.appName(app_name)
        .master(settings.spark_master)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    logger.info("Started Spark application %s", app_name)
    return spark


def run_spark_smoke_test() -> None:
    """Run the original two-row Spark startup check."""
    spark = create_spark("SparkSmokeTest")
    try:
        frame = spark.createDataFrame([(1, "TCS"), (2, "INFY")], ["id", "stock"])
        frame.show()
    except Exception:
        logger.exception("Spark smoke test failed")
        raise
    finally:
        spark.stop()
