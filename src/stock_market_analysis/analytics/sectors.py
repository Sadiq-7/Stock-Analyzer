"""Sector-level performance summaries."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def run_sector_analysis(settings: Settings | None = None) -> None:
    """Write sector performance and yearly return summaries."""
    settings = settings or get_settings()
    if not settings.metadata_path.is_file():
        raise FileNotFoundError(f"Stock metadata file not found: {settings.metadata_path}")
    spark = create_spark("Sectors")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = spark.read.parquet(str(settings.clean_parquet_path))
        meta = (
            spark.read.csv(str(settings.metadata_path), header=True, inferSchema=True)
            .withColumn("Stock", F.regexp_replace("Symbol", "&", ""))
            .select("Stock", F.col("Company Name").alias("Company"), "Industry")
        )
        common_window = df.filter(
            F.col("Date") >= F.lit("2011-05-02").cast("date")
        )
        stock = (
            common_window.groupBy("Stock")
            .agg(
                F.min_by("AdjClose", "Date").alias("p0"),
                F.max_by("AdjClose", "Date").alias("p1"),
                (F.stddev("ret") * F.sqrt(F.lit(252.0)) * 100).alias("vol"),
            )
            .withColumn(
                "cagr", (F.pow(F.col("p1") / F.col("p0"), 0.1) - 1) * 100
            )
            .join(meta, "Stock")
        )
        sector = (
            stock.groupBy("Industry")
            .agg(
                F.count("*").alias("n"),
                F.round(F.avg("cagr"), 1).alias("avg_cagr"),
                F.round(F.avg("vol"), 1).alias("avg_vol"),
                F.max_by("Stock", "cagr").alias("best"),
                F.min_by("Stock", "cagr").alias("worst"),
            )
            .orderBy(F.desc("avg_cagr"))
        )
        print("Sector summary (10-year CAGR % and annualized volatility %):")
        sector.show(truncate=False)

        yearly = (
            df.withColumn("Year", F.year("Date"))
            .groupBy("Stock", "Year")
            .agg(F.max_by("AdjClose", "Date").alias("year_end"))
        )
        window = Window.partitionBy("Stock").orderBy("Year")
        yearly = yearly.withColumn(
            "yret",
            (F.col("year_end") / F.lag("year_end").over(window) - 1) * 100,
        )
        heat = (
            yearly.filter(F.col("Year").between(2012, 2020))
            .join(meta, "Stock")
            .groupBy("Industry")
            .pivot("Year", list(range(2012, 2021)))
            .agg(F.round(F.avg("yret"), 1))
        )
        print("Average yearly return by sector (%):")
        heat.orderBy("Industry").show(truncate=False)
        settings.sector_summary_path.parent.mkdir(parents=True, exist_ok=True)
        settings.sector_yearly_path.parent.mkdir(parents=True, exist_ok=True)
        sector.toPandas().to_csv(settings.sector_summary_path, index=False)
        heat.toPandas().to_csv(settings.sector_yearly_path, index=False)
        logger.info("Wrote sector summaries to %s", settings.results_dir)
    except Exception:
        logger.exception("Sector analysis failed")
        raise
    finally:
        spark.stop()
