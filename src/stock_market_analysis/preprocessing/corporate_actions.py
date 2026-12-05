"""Diagnostics for candidate split and bonus-adjustment events."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.ingestion.raw_data import (
    load_stock_csvs,
    with_stock_filename,
)
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)
STANDARD_SPLIT_RATIOS = [1.5, 2, 2.5, 3, 4, 5, 10, 20]


def find_split_candidates(settings: Settings | None = None) -> None:
    """Run the original large-drop and nearest-standard-ratio diagnostic."""
    spark = create_spark("Splits")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = load_stock_csvs(spark, settings)
        df = with_stock_filename(df).select(
            "Stock", "Date", "Open", "High", "Low", "Close", "Volume"
        )
        window = Window.partitionBy("Stock").orderBy("Date")
        df = (
            df.withColumn("prev_close", F.lag("Close").over(window))
            .withColumn("prev_date", F.lag("Date").over(window))
            .withColumn("gap_days", F.datediff("Date", "prev_date"))
            .withColumn("ratio", F.try_divide(F.col("Close"), F.col("prev_close")))
        )
        print("A) Data gaps longer than 10 days:")
        (
            df.filter(F.col("gap_days") > 10)
            .select("Stock", "prev_date", "Date", "gap_days", "prev_close", "Close")
            .orderBy(F.desc("gap_days"))
            .show(30)
        )
        candidates = (
            df.filter((F.col("gap_days") <= 10) & (F.col("ratio") < 0.70))
            .withColumn("implied", 1 / F.col("ratio"))
        )
        nearest = F.least(
            *[
                F.struct(
                    F.abs(F.log(F.col("implied") / ratio)).alias("err"),
                    F.lit(ratio).alias("std"),
                )
                for ratio in STANDARD_SPLIT_RATIOS
            ]
        )
        candidates = (
            candidates.withColumn("best", nearest)
            .withColumn("std_ratio", F.col("best.std"))
            .withColumn(
                "err_pct",
                F.round((F.col("implied") / F.col("best.std") - 1) * 100, 1),
            )
            .withColumn(
                "status", F.when(F.col("best.err") <= 0.08, "OK").otherwise("REVIEW")
            )
        )
        print("B) Candidate events by status:")
        candidates.groupBy("status").count().show()
        print("C) All candidate events:")
        (
            candidates.select(
                "Stock",
                "Date",
                "prev_close",
                "Close",
                F.round("implied", 2).alias("implied"),
                "std_ratio",
                "err_pct",
                "status",
            )
            .orderBy("Stock", "Date")
            .show(120, truncate=False)
        )
    except Exception:
        logger.exception("Split-candidate analysis failed")
        raise
    finally:
        spark.stop()


def review_split_smoothing(settings: Settings | None = None) -> None:
    """Compare single-day and smoothed implied split ratios."""
    spark = create_spark("Splits2")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = load_stock_csvs(spark, settings)
        df = with_stock_filename(df).select("Stock", "Date", "Close")
        window = Window.partitionBy("Stock").orderBy("Date")
        df = (
            df.withColumn("prev_close", F.lag("Close").over(window))
            .withColumn("prev_date", F.lag("Date").over(window))
            .withColumn("gap_days", F.datediff("Date", "prev_date"))
            .withColumn("single", F.try_divide(F.col("prev_close"), F.col("Close")))
            .withColumn("avg_before", F.avg("Close").over(window.rowsBetween(-5, -1)))
            .withColumn("avg_after", F.avg("Close").over(window.rowsBetween(0, 4)))
            .withColumn("smooth", F.try_divide(F.col("avg_before"), F.col("avg_after")))
        )

        def nearest_ratio(column):
            return F.least(
                *[
                    F.struct(
                        F.abs(F.log(column / ratio)).alias("err"),
                        F.lit(ratio).alias("std"),
                    )
                    for ratio in STANDARD_SPLIT_RATIOS
                ]
            )

        events = (
            df.filter(
                (F.col("gap_days") <= 10)
                & (F.col("Close") < 0.70 * F.col("prev_close"))
            )
            .withColumn("n1", nearest_ratio(F.col("single")))
            .withColumn("n2", nearest_ratio(F.col("smooth")))
        )
        events = (
            events.withColumn("std_single", F.col("n1.std"))
            .withColumn("std_smooth", F.col("n2.std"))
            .withColumn(
                "smooth_off_pct",
                F.round((F.col("smooth") / F.col("n2.std") - 1) * 100, 1),
            )
        )
        attention = events.filter(
            (F.col("std_single") != F.col("std_smooth"))
            | (F.abs(F.col("smooth_off_pct")) > 6)
        )
        print(f"Events checked: {events.count()} | needing attention: {attention.count()}")
        (
            attention.select(
                "Stock",
                "Date",
                F.round("single", 2).alias("single_day"),
                F.round("smooth", 2).alias("smoothed"),
                "std_single",
                "std_smooth",
                "smooth_off_pct",
            )
            .orderBy("Stock", "Date")
            .show(60, truncate=False)
        )
    except Exception:
        logger.exception("Split-ratio smoothing review failed")
        raise
    finally:
        spark.stop()
