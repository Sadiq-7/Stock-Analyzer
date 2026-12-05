"""Build the adjusted, stock-partitioned Parquet dataset."""

import logging
from pathlib import Path

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.ingestion.raw_data import (
    load_stock_csvs,
    with_stock_filename,
)
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def build_clean_data(settings: Settings | None = None) -> Path:
    """Run the original cleaning and corporate-action adjustment workflow."""
    settings = settings or get_settings()
    spark = create_spark("BuildClean")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = load_stock_csvs(spark, settings)
        df = with_stock_filename(df)
        df = df.select(
            "Stock", "Date", "Open", "High", "Low", "Close", "VWAP", "Volume", "Turnover"
        )

        holey = ["GAIL", "INDUSINDBK", "KOTAKBANK", "SHREECEM"]
        df = df.filter(
            ~(
                F.col("Stock").isin(holey)
                & (F.col("Date") < F.lit("2001-07-02").cast("date"))
            )
        )

        manual = spark.createDataFrame(
            [
                ("GAIL", "2017-03-09", 4 / 3),
                ("GAIL", "2018-03-27", 4 / 3),
                ("WIPRO", "2019-03-06", 4 / 3),
            ],
            ["m_stock", "m_date", "m_factor"],
        ).withColumn("m_date", F.to_date("m_date"))

        df = df.join(
            manual,
            (df["Stock"] == manual["m_stock"]) & (df["Date"] == manual["m_date"]),
            "left",
        )
        window = Window.partitionBy("Stock").orderBy("Date")
        df = (
            df.withColumn("prev_close", F.lag("Close").over(window))
            .withColumn("gap_days", F.datediff("Date", F.lag("Date").over(window)))
            .withColumn(
                "auto_event",
                (F.col("gap_days") <= 10) & (F.col("Close") < 0.70 * F.col("prev_close")),
            )
            .withColumn(
                "is_event", F.col("auto_event") | F.col("m_factor").isNotNull()
            )
            .withColumn(
                "event_factor",
                F.when(F.col("m_factor").isNotNull(), F.col("m_factor"))
                .when(
                    F.col("auto_event"),
                    F.try_divide(F.col("prev_close"), F.col("Close")),
                )
                .otherwise(F.lit(1.0)),
            )
        )

        df = df.withColumn(
            "log_after",
            F.sum(F.log("event_factor")).over(
                window.rowsBetween(1, Window.unboundedFollowing)
            ),
        )
        df = df.withColumn(
            "adj_factor", F.exp(F.coalesce("log_after", F.lit(0.0)))
        )
        for column in ["Open", "High", "Low", "Close", "VWAP"]:
            df = df.withColumn("Adj" + column, F.col(column) / F.col("adj_factor"))
        df = df.withColumn("AdjVolume", F.col("Volume") * F.col("adj_factor"))
        df = df.withColumn(
            "ret",
            F.try_divide(F.col("AdjClose"), F.lag("AdjClose").over(window)) - 1,
        )

        clean = df.select(
            "Stock",
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "AdjOpen",
            "AdjHigh",
            "AdjLow",
            "AdjClose",
            "AdjVWAP",
            "AdjVolume",
            "Turnover",
            "is_event",
            "adj_factor",
            "ret",
        )
        settings.clean_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        clean.write.mode("overwrite").partitionBy("Stock").parquet(
            str(settings.clean_parquet_path)
        )

        print("Events:", clean.filter("is_event").count())
        print("Rows:", clean.count())
        print("Infosys: raw vs adjusted close, first and last day")
        (
            clean.filter(F.col("Stock") == "INFY")
            .orderBy("Date")
            .select("Date", "Close", "AdjClose", "adj_factor")
            .limit(1)
            .show()
        )
        (
            clean.filter(F.col("Stock") == "INFY")
            .orderBy(F.desc("Date"))
            .select("Date", "Close", "AdjClose", "adj_factor")
            .limit(1)
            .show()
        )
        print("Largest remaining daily moves (should be real market moves, not splits):")
        (
            clean.filter(F.col("ret").isNotNull())
            .orderBy(F.desc(F.abs("ret")))
            .select("Stock", "Date", "Close", F.round("ret", 3).alias("ret"))
            .show(12)
        )
        logger.info("Wrote cleaned Parquet dataset to %s", settings.clean_parquet_path)
        return settings.clean_parquet_path
    except Exception:
        logger.exception("Failed to build the cleaned stock dataset")
        raise
    finally:
        spark.stop()
