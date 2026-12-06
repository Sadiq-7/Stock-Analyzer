"""Idempotently ingest validated cleaned prices and genuine company metadata."""

import logging

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import (
    connect_mongo,
    get_prices_collection,
)
from stock_market_analysis.mongodb.schema import (
    metadata_document,
    prepare_metadata_frame,
    prepare_price_frame,
    price_document,
)

logger = logging.getLogger(__name__)
UPSERT_BATCH_SIZE = 1000


def _upsert_documents(collection, documents: list[dict], key_fields: list[str]) -> int:
    from pymongo import UpdateOne

    for start in range(0, len(documents), UPSERT_BATCH_SIZE):
        batch = documents[start : start + UPSERT_BATCH_SIZE]
        operations = [
            UpdateOne(
                {key: document[key] for key in key_fields},
                {"$set": document},
                upsert=True,
            )
            for document in batch
        ]
        if operations:
            collection.bulk_write(operations, ordered=False)
    return len(documents)


def load_clean_data(settings: Settings | None = None) -> int:
    """Validate before writing; upsert by stock/date without dropping collections."""
    settings = settings or get_settings()
    if not settings.clean_parquet_path.is_file():
        raise FileNotFoundError(
            f"Cleaned Parquet dataset not found: {settings.clean_parquet_path}"
        )
    try:
        import pandas as pd
        from pymongo import ASCENDING
    except ImportError as exc:
        raise RuntimeError(
            "Pandas and PyMongo are required. Install project requirements first."
        ) from exc

    source = pd.read_parquet(settings.clean_parquet_path)
    prices, duplicate_rows = prepare_price_frame(source)
    price_documents = [price_document(row) for row in prices.to_dict("records")]
    metadata_documents = []
    if settings.metadata_path.is_file():
        metadata = prepare_metadata_frame(pd.read_csv(settings.metadata_path))
        metadata_documents = [
            metadata_document(row) for row in metadata.to_dict("records")
        ]

    client = connect_mongo(settings)
    try:
        database = client[settings.mongo_database]
        collection = get_prices_collection(client, settings)
        collection.create_index(
            [("Stock", ASCENDING), ("Date", ASCENDING)],
            unique=True,
            name="stock_date_unique",
        )
        inserted_or_updated = _upsert_documents(
            collection, price_documents, ["Stock", "Date"]
        )
        metadata_count = 0
        if metadata_documents:
            metadata_collection = database[settings.mongo_metadata_collection]
            metadata_collection.create_index(
                [("Stock", ASCENDING)], unique=True, name="stock_unique"
            )
            metadata_count = _upsert_documents(
                metadata_collection, metadata_documents, ["Stock"]
            )
        logger.info(
            "MongoDB upserted %d validated price records (%d exact duplicate rows "
            "collapsed) and %d company metadata records",
            inserted_or_updated,
            duplicate_rows,
            metadata_count,
        )
        print(
            f"Validated {len(source):,} source rows; collapsed "
            f"{duplicate_rows:,} exact duplicate rows; upserted "
            f"{inserted_or_updated:,} prices and {metadata_count:,} metadata records "
            f"into {settings.mongo_database}.{settings.mongo_collection}."
        )
        return inserted_or_updated
    except Exception:
        logger.exception("MongoDB ingestion failed; existing documents were not dropped")
        raise
    finally:
        client.close()
