"""Build the adjusted, stock-partitioned Parquet dataset."""

import logging
import platform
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


def _build_yahoo_clean_data_pandas(settings: Settings) -> Path:
    """Windows-compatible fallback for the Yahoo-specific clean dataset."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Pandas is required for the Yahoo cleaning fallback.") from exc

    frames = []
    duplicate_count = 0
    invalid_count = 0
    for csv_path in sorted(settings.raw_stocks_dir.glob("*.csv")):
        stock = csv_path.stem
        frame = pd.read_csv(csv_path)
        required = [
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume",
            "Dividends",
            "Stock Splits",
        ]
        missing = set(required) - set(frame.columns)
        if missing:
            logger.warning(
                "%s: Yahoo clean skipped; missing columns: %s",
                stock,
                ", ".join(sorted(missing)),
            )
            continue

        frame["Stock"] = stock
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        for column in [
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume",
            "Dividends",
            "Stock Splits",
        ]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        before_duplicates = len(frame)
        frame = frame.drop_duplicates(subset=["Stock", "Date"], keep="last")
        duplicate_count += before_duplicates - len(frame)

        valid = (
            frame["Date"].notna()
            & frame[["Open", "High", "Low", "Close", "Adj Close"]].gt(0).all(axis=1)
            & frame["Volume"].ge(0).fillna(False)
            & (frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1))
            & (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1))
        )
        invalid_count += int((~valid).sum())
        frame = frame.loc[valid].sort_values("Date").copy()
        if frame.empty:
            continue

        frame["adj_factor"] = frame["Close"] / frame["Adj Close"]
        frame["AdjOpen"] = frame["Open"] / frame["adj_factor"]
        frame["AdjHigh"] = frame["High"] / frame["adj_factor"]
        frame["AdjLow"] = frame["Low"] / frame["adj_factor"]
        frame["AdjClose"] = frame["Adj Close"]
        frame["AdjVWAP"] = None
        frame["Turnover"] = None
        frame["is_event"] = (
            frame["Dividends"].fillna(0).ne(0)
            | (
                frame["Stock Splits"].fillna(0).ne(0)
                & frame["Stock Splits"].fillna(0).ne(1)
            )
        )

        frame["Stock Splits"] = frame["Stock Splits"].fillna(0)
        split_factors = []
        split_values = frame["Stock Splits"].to_numpy()
        for index in range(len(frame)):
            factor = 1.0
            for split in split_values[index + 1 :]:
                if split > 0 and split != 1:
                    factor *= split
            split_factors.append(factor)
        frame["AdjVolume"] = frame["Volume"] * split_factors
        frame["ret"] = frame["AdjClose"] / frame["AdjClose"].shift(1) - 1

        frames.append(
            frame[
                [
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
                ]
            ]
        )

    if not frames:
        raise ValueError("No valid Yahoo stock records remain for the clean dataset.")

    clean = pd.concat(frames, ignore_index=True)
    clean = clean.sort_values(["Stock", "Date"]).reset_index(drop=True)
    settings.clean_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(
        settings.clean_parquet_path,
        engine="pyarrow",
        index=False,
    )

    print("Yahoo clean dataset rows:", len(clean))
    print("Yahoo clean dataset stocks:", clean["Stock"].nunique())
    print("Duplicate stock/date rows removed:", duplicate_count)
    print("Invalid rows removed:", invalid_count)
    print(
        "Yahoo split/dividend adjustment source:",
        "Yahoo Adj Close for price and split history for volume",
    )
    logger.info(
        "Wrote Yahoo-adjusted Parquet dataset to %s",
        settings.clean_parquet_path,
    )
    return settings.clean_parquet_path


def build_yahoo_clean_data(settings: Settings | None = None) -> Path:
    """Build an adjusted dataset from raw Yahoo data without reapplying events."""
    settings = settings or get_settings()
    if not settings.raw_stocks_dir.is_dir():
        raise FileNotFoundError(
            f"Raw Yahoo stock CSV directory not found: {settings.raw_stocks_dir}"
        )
    if not any(settings.raw_stocks_dir.glob("*.csv")):
        raise FileNotFoundError(
            f"No raw Yahoo stock CSV files found in {settings.raw_stocks_dir}"
        )
    if platform.system() == "Windows":
        print(
            "Using pandas cleaning fallback on Windows; "
            "PySpark local Windows Hadoop native setup is outside the data pipeline."
        )
        return _build_yahoo_clean_data_pandas(settings)

    spark = create_spark("BuildYahooClean")
    try:
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        raw = spark.read.csv(
            str(settings.raw_stocks_dir / "*.csv"),
            header=True,
            inferSchema=True,
        )
        raw = raw.withColumn(
            "Stock",
            F.regexp_extract(F.input_file_name(), r"([^/]+)\.csv$", 1),
        )
        raw = raw.withColumn("Date", F.to_date("Date")).dropDuplicates(["Stock", "Date"])

        missing = [
            column
            for column in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            if column not in raw.columns
        ]
        if missing:
            raise ValueError(
                "Raw Yahoo CSV data is missing required columns: "
                + ", ".join(missing)
            )

        raw = (
            raw.withColumnRenamed("Adj Close", "YahooAdjClose")
            .withColumnRenamed("Stock Splits", "stock_split")
            .withColumnRenamed("Dividends", "dividend")
        )
        if "stock_split" not in raw.columns:
            raw = raw.withColumn("stock_split", F.lit(0.0))
        if "dividend" not in raw.columns:
            raw = raw.withColumn("dividend", F.lit(0.0))

        window = Window.partitionBy("Stock").orderBy("Date")
        raw = (
            raw.withColumn(
                "stock_split",
                F.coalesce(F.col("stock_split"), F.lit(0.0)),
            )
            .withColumn(
                "split_factor",
                F.when(
                    (F.col("stock_split") > 0)
                    & (F.col("stock_split") != 1),
                    F.col("stock_split"),
                ).otherwise(F.lit(1.0)),
            )
        )

        raw = raw.withColumn(
            "cumulative_split_factor",
            F.exp(
                F.sum(F.log("split_factor")).over(
                    window.rowsBetween(1, Window.unboundedFollowing)
                )
            ),
        ).withColumn(
            "cumulative_split_factor",
            F.coalesce("cumulative_split_factor", F.lit(1.0)),
        )

        valid = (
            raw.filter(
                (F.col("Open") > 0)
                & (F.col("High") > 0)
                & (F.col("Low") > 0)
                & (F.col("Close") > 0)
                & (F.col("YahooAdjClose") > 0)
                & (F.col("Volume") >= 0)
                & (F.col("High") >= F.greatest("Open", "Low", "Close"))
                & (F.col("Low") <= F.least("Open", "High", "Close"))
            )
            .withColumn(
                "adj_factor",
                F.col("Close") / F.col("YahooAdjClose"),
            )
            .withColumn("AdjOpen", F.col("Open") / F.col("adj_factor"))
            .withColumn("AdjHigh", F.col("High") / F.col("adj_factor"))
            .withColumn("AdjLow", F.col("Low") / F.col("adj_factor"))
            .withColumn("AdjClose", F.col("YahooAdjClose"))
            .withColumn("AdjVWAP", F.lit(None).cast("double"))
            .withColumn(
                "AdjVolume",
                F.col("Volume") * F.col("cumulative_split_factor"),
            )
            .withColumn(
                "ret",
                F.try_divide(
                    F.col("AdjClose"),
                    F.lag("AdjClose").over(window),
                )
                - 1,
            )
            .withColumn("Turnover", F.lit(None).cast("double"))
            .withColumn(
                "is_event",
                (F.col("dividend") != 0)
                | (
                    (F.col("stock_split") > 0)
                    & (F.col("stock_split") != 1)
                ),
            )
        )

        clean = valid.select(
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

        print("Yahoo clean dataset rows:", clean.count())
        print("Yahoo clean dataset stocks:", clean.select("Stock").distinct().count())
        print(
            "Yahoo split/dividend adjustment source:",
            "Yahoo Adj Close for price and split history for volume",
        )
        logger.info(
            "Wrote Yahoo-adjusted Parquet dataset to %s",
            settings.clean_parquet_path,
        )
        return settings.clean_parquet_path
    except Exception:
        logger.exception("Failed to build the Yahoo-cleaned stock dataset")
        raise
    finally:
        spark.stop()
