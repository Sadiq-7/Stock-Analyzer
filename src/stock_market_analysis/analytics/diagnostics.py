"""Additional data-quality diagnostics on the cleaned dataset."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def inspect_isolated_drops(settings: Settings | None = None) -> None:
    """Show isolated daily declines and their implied adjustment ratios."""
    settings = settings or get_settings()
    spark = create_spark("CheckDrops")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = spark.read.parquet(str(settings.clean_parquet_path))
        drops = df.filter(F.col("ret") < -0.15)
        drops = drops.withColumn(
            "n_same_day", F.count("*").over(Window.partitionBy("Date"))
        )
        lone = drops.filter(F.col("n_same_day") == 1).withColumn(
            "implied_ratio", F.round(1 / (1 + F.col("ret")), 2)
        )
        print("Isolated drops (only one stock fell >15% that day):")
        (
            lone.select(
                "Stock",
                "Date",
                "Close",
                F.round("ret", 3).alias("ret"),
                "implied_ratio",
            )
            .orderBy("Date")
            .show(60)
        )
    except Exception:
        logger.exception("Isolated-drop diagnostics failed")
        raise
    finally:
        spark.stop()
