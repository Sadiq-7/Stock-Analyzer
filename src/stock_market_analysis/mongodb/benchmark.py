"""Exploratory MongoDB and Spark timing comparison."""

import logging
import time
from datetime import datetime

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import (
    connect_mongo,
    get_prices_collection,
)
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def compare_query_timing(settings: Settings | None = None) -> None:
    """Run the existing top-range query in MongoDB and Spark."""
    settings = settings or get_settings()
    client = connect_mongo(settings)
    spark = None
    try:
        collection = get_prices_collection(client, settings)
        pipeline = [
            {"$match": {"Date": {"$gte": datetime(2011, 5, 2)}, "Close": {"$gt": 0}}},
            {
                "$group": {
                    "_id": "$Stock",
                    "avg_range": {
                        "$avg": {
                            "$multiply": [
                                {
                                    "$divide": [
                                        {"$subtract": ["$High", "$Low"]},
                                        "$Close",
                                    ]
                                },
                                100,
                            ]
                        }
                    },
                }
            },
            {"$sort": {"avg_range": -1}},
            {"$limit": 10},
        ]
        mongo_times = []
        mongo_rows = []
        for _ in range(5):
            started = time.perf_counter()
            mongo_rows = list(collection.aggregate(pipeline, allowDiskUse=True))
            mongo_times.append(time.perf_counter() - started)
        print(
            f"MongoDB: first run {mongo_times[0]:.2f} s | "
            f"best of 5 {min(mongo_times):.2f} s"
        )

        started = time.perf_counter()
        spark = create_spark("Timing")
        startup = time.perf_counter() - started
        from pyspark.sql import functions as F

        def run_spark():
            query_started = time.perf_counter()
            rows = (
                spark.read.parquet(str(settings.clean_parquet_path))
                .filter(
                    (F.col("Date") >= F.lit("2011-05-02").cast("date"))
                    & (F.col("Close") > 0)
                )
                .groupBy("Stock")
                .agg(
                    F.avg(
                        (F.col("High") - F.col("Low"))
                        / F.col("Close")
                        * 100
                    ).alias("avg_range")
                )
                .orderBy(F.desc("avg_range"))
                .limit(10)
                .collect()
            )
            return time.perf_counter() - query_started, rows

        spark_times = []
        spark_rows = []
        for _ in range(5):
            elapsed, spark_rows = run_spark()
            spark_times.append(elapsed)
        print(
            f"Spark:   session start-up {startup:.1f} s | "
            f"first query {spark_times[0]:.2f} s | best of 5 {min(spark_times):.2f} s"
        )
        print(
            "\nTop 3 MongoDB:",
            [(row["_id"], round(row["avg_range"], 3)) for row in mongo_rows[:3]],
        )
        print(
            "Top 3 Spark:  ",
            [(row["Stock"], round(row["avg_range"], 3)) for row in spark_rows[:3]],
        )
    except Exception:
        logger.exception("MongoDB/Spark timing comparison failed")
        raise
    finally:
        if spark is not None:
            spark.stop()
        client.close()
