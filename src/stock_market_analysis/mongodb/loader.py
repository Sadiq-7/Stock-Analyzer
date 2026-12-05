"""Load the cleaned Parquet dataset into MongoDB."""

import logging
import time

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import (
    connect_mongo,
    get_prices_collection,
)

logger = logging.getLogger(__name__)
INSERT_BATCH_SIZE = 10_000


def load_clean_data(settings: Settings | None = None) -> int:
    """Replace the configured collection with cleaned data in bounded batches."""
    settings = settings or get_settings()
    if not settings.clean_parquet_path.exists():
        raise FileNotFoundError(
            f"Cleaned Parquet dataset not found: {settings.clean_parquet_path}"
        )
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Pandas is required to load Parquet data. Install requirements.txt first."
        ) from exc

    client = connect_mongo(settings)
    try:
        collection = get_prices_collection(client, settings)
        frame = pd.read_parquet(settings.clean_parquet_path)
        frame["Stock"] = frame["Stock"].astype(str)
        frame["Date"] = pd.to_datetime(frame["Date"])
        frame = (
            frame[
                [
                    "Stock",
                    "Date",
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume",
                    "AdjClose",
                    "ret",
                ]
            ]
            .rename(columns={"ret": "Return"})
            .sort_values(["Stock", "Date"])
        )
        records = (
            frame.astype(object)
            .where(frame.notna(), None)
            .to_dict("records")
        )

        logger.warning(
            "Replacing all documents in %s.%s",
            settings.mongo_database,
            settings.mongo_collection,
        )
        collection.drop()
        started = time.perf_counter()
        inserted = 0
        for start in range(0, len(records), INSERT_BATCH_SIZE):
            rows = records[start : start + INSERT_BATCH_SIZE]
            if rows:
                collection.insert_many(rows, ordered=False)
                inserted += len(rows)
        elapsed = time.perf_counter() - started
        print(f"Inserted {inserted} documents in {elapsed:.1f} s")
        print("Documents in collection:", collection.count_documents({}))
        print("Sample document:", collection.find_one({"Stock": "TCS"}))
        stats = client[settings.mongo_database].command("dbstats")
        print(
            f"Data size: {stats['dataSize'] / 1e6:.1f} MB | "
            f"storage on disk: {stats['storageSize'] / 1e6:.1f} MB"
        )
        logger.info("Inserted %s documents", inserted)
        return inserted
    except Exception:
        logger.exception("MongoDB load failed")
        raise
    finally:
        client.close()
