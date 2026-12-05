"""MongoDB index comparison and CRUD demonstration."""

import logging
import time
from datetime import datetime

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import (
    connect_mongo,
    get_prices_collection,
)

logger = logging.getLogger(__name__)


def _average_milliseconds(function, repeat: int = 20):
    started = time.perf_counter()
    result = None
    for _ in range(repeat):
        result = function()
    return (time.perf_counter() - started) / repeat * 1000, result


def _plan_summary(database, query):
    result = database.command(
        "explain",
        {"find": "prices", "filter": query},
        verbosity="executionStats",
    )
    stats = result["executionStats"]
    stage = result["queryPlanner"]["winningPlan"]
    names = []
    while stage:
        names.append(stage["stage"])
        stage = stage.get("inputStage")
    return " -> ".join(names), stats["totalDocsExamined"], stats["nReturned"]


def run_index_crud_demo(settings: Settings | None = None) -> None:
    """Run the original index experiment and temporary DEMO CRUD operations."""
    settings = settings or get_settings()
    client = connect_mongo(settings)
    try:
        from pymongo import ASCENDING

        database = client[settings.mongo_database]
        collection = get_prices_collection(client, settings)
        query = {
            "Stock": "TCS",
            "Date": {
                "$gte": datetime(2020, 1, 1),
                "$lt": datetime(2020, 4, 1),
            },
        }
        logger.warning("Dropping non-default indexes for the index comparison")
        collection.drop_indexes()
        milliseconds, _ = _average_milliseconds(
            lambda: list(collection.find(query))
        )
        plan, examined, returned = _plan_summary(database, query)
        print(
            f"WITHOUT index: {milliseconds:.2f} ms/query | plan: {plan} | "
            f"examined {examined} docs to return {returned}"
        )

        started = time.perf_counter()
        collection.create_index(
            [("Stock", ASCENDING), ("Date", ASCENDING)], name="stock_date"
        )
        print(f"Index created in {(time.perf_counter() - started) * 1000:.0f} ms")
        indexed_ms, _ = _average_milliseconds(lambda: list(collection.find(query)))
        plan, examined, returned = _plan_summary(database, query)
        print(
            f"WITH index:    {indexed_ms:.2f} ms/query | plan: {plan} | "
            f"examined {examined} docs to return {returned}"
        )
        print(f"Speed-up: {milliseconds / indexed_ms:.1f}x")

        print("\n--- CREATE ---")
        collection.insert_one(
            {
                "Stock": "DEMO",
                "Date": datetime(2021, 5, 3),
                "Close": 100.0,
                "Volume": 5000,
            }
        )
        collection.insert_many(
            [
                {
                    "Stock": "DEMO",
                    "Date": datetime(2021, 5, 4),
                    "Close": 102.5,
                    "Volume": 6000,
                },
                {
                    "Stock": "DEMO",
                    "Date": datetime(2021, 5, 5),
                    "Close": 99.0,
                    "Volume": 4500,
                },
            ]
        )
        print("Inserted DEMO documents:", collection.count_documents({"Stock": "DEMO"}))

        print("\n--- READ ---")
        print("find_one:", collection.find_one({"Stock": "DEMO"}, {"_id": 0}))
        print("Last 3 trading days of INFY:")
        for document in (
            collection.find(
                {"Stock": "INFY"}, {"_id": 0, "Date": 1, "AdjClose": 1}
            )
            .sort("Date", -1)
            .limit(3)
        ):
            print("  ", document)
        print(
            "TCS days with volume above 50 million:",
            collection.count_documents(
                {"Stock": "TCS", "Volume": {"$gt": 50_000_000}}
            ),
        )

        print("\n--- UPDATE ---")
        collection.update_one(
            {"Stock": "DEMO", "Date": datetime(2021, 5, 4)},
            {"$set": {"Close": 103.0}},
        )
        collection.update_many(
            {"Stock": "DEMO"},
            {"$set": {"Note": "test data"}, "$inc": {"Volume": 100}},
        )
        for document in collection.find({"Stock": "DEMO"}, {"_id": 0}).sort(
            "Date", 1
        ):
            print("  ", document)

        print("\n--- DELETE ---")
        collection.delete_one(
            {"Stock": "DEMO", "Date": datetime(2021, 5, 3)}
        )
        deleted = collection.delete_many({"Stock": "DEMO"}).deleted_count
        print("Deleted DEMO documents:", deleted, "more")
        print(
            "Documents left in collection (expected original count):",
            collection.count_documents({}),
        )
    except Exception:
        logger.exception("MongoDB index/CRUD demonstration failed")
        raise
    finally:
        client.close()
