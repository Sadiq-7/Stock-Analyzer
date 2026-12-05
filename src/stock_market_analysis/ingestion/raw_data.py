"""Read and inspect the downloaded per-stock CSV files."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def load_stock_csvs(spark, settings: Settings | None = None):
    """Load per-stock files using the original CSV schema inference behavior."""
    settings = settings or get_settings()
    if not settings.raw_stocks_dir.is_dir():
        raise FileNotFoundError(f"Stock CSV directory not found: {settings.raw_stocks_dir}")
    if not any(settings.raw_stocks_dir.glob("*.csv")):
        raise FileNotFoundError(f"No stock CSV files found in {settings.raw_stocks_dir}")
    return spark.read.csv(
        str(settings.raw_stocks_dir / "*.csv"), header=True, inferSchema=True
    )


def with_stock_filename(df):
    """Add the stock symbol derived from the source CSV filename."""
    from pyspark.sql import functions as F

    return df.withColumn(
        "Stock", F.regexp_extract(F.input_file_name(), r"([^/]+)\.csv$", 1)
    )


def _rename_source_columns(df):
    return (
        df.withColumnRenamed("Prev Close", "PrevClose")
        .withColumnRenamed("Deliverable Volume", "DeliverableVolume")
        .withColumnRenamed("%Deliverble", "PctDeliverable")
    )


def inspect_data(settings: Settings | None = None) -> None:
    """Print the source schema, record count, symbols, and date range."""
    spark = create_spark("StockAnalysis")
    try:
        from pyspark.sql import functions as F

        df = _rename_source_columns(load_stock_csvs(spark, settings))
        df.printSchema()
        logger.info("Rows: %s", df.count())
        logger.info("Stocks: %s", df.select("Symbol").distinct().count())
        df.select(F.min("Date"), F.max("Date")).show()
        df.show(5)
    except Exception:
        logger.exception("Unable to inspect stock CSV files")
        raise
    finally:
        spark.stop()


def explore_source(settings: Settings | None = None) -> None:
    """Run the original schema, coverage, null, and split diagnostics."""
    spark = create_spark("Explore")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = with_stock_filename(
            _rename_source_columns(load_stock_csvs(spark, settings))
        )
        print("1) Files containing more than one ticker symbol:")
        (
            df.groupBy("Stock")
            .agg(F.countDistinct("Symbol").alias("n_symbols"))
            .filter("n_symbols > 1")
            .show(truncate=False)
        )
        print("2) Rows and date range per stock:")
        (
            df.groupBy("Stock")
            .agg(
                F.count("*").alias("rows"),
                F.min("Date").alias("first"),
                F.max("Date").alias("last"),
            )
            .orderBy("rows")
            .show(60)
        )
        print("3) Null count per column:")
        df.select(
            [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
        ).show()
        print("4) Series types:")
        df.groupBy("Series").count().show()
        print("5) Possible splits: previous Close vs current PrevClose")
        window = Window.partitionBy("Stock").orderBy("Date")
        checked = df.withColumn("gap", F.lag("Close").over(window) / F.col("PrevClose"))
        (
            checked.filter((F.col("gap") > 1.3) | (F.col("gap") < 0.77))
            .select("Stock", "Date", "Close", "PrevClose", "gap")
            .orderBy(F.desc("gap"))
            .show(20)
        )
    except Exception:
        logger.exception("Source data exploration failed")
        raise
    finally:
        spark.stop()


def explore_returns(settings: Settings | None = None) -> None:
    """Report extreme daily returns and the original early-history anomaly."""
    spark = create_spark("ExploreReturns")
    try:
        from pyspark.sql import functions as F

        df = with_stock_filename(load_stock_csvs(spark, settings))
        df = df.withColumnRenamed("Prev Close", "PrevClose")
        print("0) Rows where PrevClose is 0 or Close is 0:")
        (
            df.filter((F.col("PrevClose") <= 0) | (F.col("Close") <= 0))
            .select("Stock", "Date", "PrevClose", "Open", "Close")
            .show(20)
        )
        df = df.withColumn(
            "ret", F.try_divide(F.col("Close"), F.col("PrevClose")) - 1
        )
        print("A) Extreme one-day moves:")
        (
            df.filter((F.col("ret") < -0.35) | (F.col("ret") > 0.5))
            .select("Stock", "Date", "PrevClose", "Close", "ret")
            .orderBy("Stock", "Date")
            .show(100, truncate=False)
        )
        print("B) Around the 2001-07-02 data anomaly:")
        (
            df.filter(F.col("Stock").isin("KOTAKBANK", "INDUSINDBK", "EICHERMOT"))
            .filter(F.col("Date").between("2001-06-26", "2001-07-05"))
            .select("Stock", "Date", "PrevClose", "Open", "High", "Low", "Close")
            .orderBy("Stock", "Date")
            .show(40)
        )
    except Exception:
        logger.exception("Return diagnostics failed")
        raise
    finally:
        spark.stop()


def inspect_metadata(settings: Settings | None = None) -> None:
    """Print metadata and identify cleaned symbols missing from its Symbol column."""
    settings = settings or get_settings()
    if not settings.metadata_path.is_file():
        raise FileNotFoundError(f"Stock metadata file not found: {settings.metadata_path}")
    spark = create_spark("Meta")
    try:
        meta = spark.read.csv(str(settings.metadata_path), header=True, inferSchema=True)
        meta.printSchema()
        meta.show(60, truncate=False)
        from pyspark.sql import functions as F

        stocks = spark.read.parquet(str(settings.clean_parquet_path)).select("Stock").distinct()
        symbol_columns = [c for c in meta.columns if c.lower() == "symbol"]
        print("Stocks not found in the metadata Symbol column:")
        if symbol_columns:
            stocks.join(meta, stocks["Stock"] == meta[symbol_columns[0]], "left_anti").show(60)
        else:
            print("No column called Symbol; check the schema above")
    except Exception:
        logger.exception("Metadata inspection failed")
        raise
    finally:
        spark.stop()
