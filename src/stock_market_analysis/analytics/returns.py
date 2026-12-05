"""Cross-stock return and volatility summaries."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def run_ten_year_summary(settings: Settings | None = None) -> None:
    """Create the existing common-window return summary CSV."""
    settings = settings or get_settings()
    spark = create_spark("Analysis1")
    try:
        from pyspark.sql import functions as F

        df = spark.read.parquet(str(settings.clean_parquet_path))
        windowed = df.filter(F.col("Date") >= F.lit("2011-05-02").cast("date"))
        summary = (
            windowed.groupBy("Stock")
            .agg(
                F.min_by("AdjClose", "Date").alias("start_price"),
                F.max_by("AdjClose", "Date").alias("end_price"),
                F.count("*").alias("days"),
                (F.stddev("ret") * F.sqrt(F.lit(252.0))).alias("ann_vol"),
            )
            .withColumn(
                "growth_pct",
                (F.col("end_price") / F.col("start_price") - 1) * 100,
            )
            .withColumn(
                "cagr_pct",
                (F.pow(F.col("end_price") / F.col("start_price"), 1 / 10.0) - 1)
                * 100,
            )
        )
        view = summary.select(
            "Stock",
            "days",
            F.round("start_price", 1).alias("start"),
            F.round("end_price", 1).alias("end"),
            F.round("cagr_pct", 1).alias("cagr_pct"),
            F.round(F.col("ann_vol") * 100, 1).alias("vol_pct"),
        )
        print("Top 10 by 10-year CAGR:")
        view.orderBy(F.desc("cagr_pct")).show(10)
        print("Bottom 10 by 10-year CAGR:")
        view.orderBy("cagr_pct").show(10)
        print("Top 10 most volatile:")
        view.orderBy(F.desc("vol_pct")).show(10)
        print("Stocks in the analysis:", summary.count())
        settings.results_10y_path.parent.mkdir(parents=True, exist_ok=True)
        summary.toPandas().to_csv(settings.results_10y_path, index=False)
        logger.info("Wrote summary to %s", settings.results_10y_path)
    except Exception:
        logger.exception("Ten-year return analysis failed")
        raise
    finally:
        spark.stop()
