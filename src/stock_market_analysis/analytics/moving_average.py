"""Moving-average crossover analysis."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def run_moving_average_analysis(settings: Settings | None = None) -> None:
    """Report SMA crossovers and next-20-day returns."""
    settings = settings or get_settings()
    spark = create_spark("MovingAvg")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = spark.read.parquet(str(settings.clean_parquet_path)).select(
            "Stock", "Date", "AdjClose"
        )
        window = Window.partitionBy("Stock").orderBy("Date")
        df = (
            df.withColumn("sma20", F.avg("AdjClose").over(window.rowsBetween(-19, 0)))
            .withColumn("sma50", F.avg("AdjClose").over(window.rowsBetween(-49, 0)))
            .withColumn("rn", F.row_number().over(window))
            .withColumn(
                "fwd20",
                F.lead("AdjClose", 20).over(window) / F.col("AdjClose") - 1,
            )
        )
        signals = df.filter(F.col("rn") >= 50)
        signals = (
            signals.withColumn(
                "trend", F.when(F.col("sma20") > F.col("sma50"), 1).otherwise(0)
            )
            .withColumn("prev_trend", F.lag("trend").over(window))
            .withColumn(
                "cross",
                F.when(
                    (F.col("trend") == 1) & (F.col("prev_trend") == 0), "golden"
                ).when((F.col("trend") == 0) & (F.col("prev_trend") == 1), "death"),
            )
        )
        print("TCS, last 5 days:")
        (
            signals.filter(F.col("Stock") == "TCS")
            .orderBy(F.desc("Date"))
            .select(
                "Date",
                F.round("AdjClose", 1).alias("close"),
                F.round("sma20", 1).alias("sma20"),
                F.round("sma50", 1).alias("sma50"),
                "trend",
            )
            .show(5)
        )
        print("Number of crossovers:")
        signals.filter(F.col("cross").isNotNull()).groupBy("cross").count().show()
        print("Average next-20-day return after each signal:")
        (
            signals.filter(
                F.col("cross").isNotNull() & F.col("fwd20").isNotNull()
            )
            .groupBy("cross")
            .agg(
                F.count("*").alias("n"),
                F.round(F.avg("fwd20") * 100, 2).alias("avg_fwd20_pct"),
                F.round(
                    F.avg((F.col("fwd20") > 0).cast("int")) * 100, 1
                ).alias("pct_positive"),
            )
            .show()
        )
        print("Baseline: average next-20-day return on all days:")
        (
            signals.filter(F.col("fwd20").isNotNull())
            .agg(
                F.round(F.avg("fwd20") * 100, 2).alias("avg_fwd20_pct"),
                F.round(
                    F.avg((F.col("fwd20") > 0).cast("int")) * 100, 1
                ).alias("pct_positive"),
            )
            .show()
        )
    except Exception:
        logger.exception("Moving-average analysis failed")
        raise
    finally:
        spark.stop()
