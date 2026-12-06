"""Read-only MongoDB index and query-plan diagnostics."""

import logging
from datetime import datetime

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import (
    connect_mongo,
    get_prices_collection,
)

logger = logging.getLogger(__name__)


def _plan_summary(database, collection_name: str, query: dict) -> tuple[str, int, int]:
    result = database.command(
        "explain",
        {"find": collection_name, "filter": query},
        verbosity="executionStats",
    )
    stats = result["executionStats"]
    plan = result["queryPlanner"]["winningPlan"]
    names = []
    pending = [plan]
    while pending:
        stage = pending.pop()
        names.append(stage.get("stage", "unknown"))
        pending.extend(
            stage[key]
            for key in ("inputStage", "outerStage", "innerStage")
            if isinstance(stage.get(key), dict)
        )
    return " -> ".join(names), stats["totalDocsExamined"], stats["nReturned"]


def run_index_crud_demo(settings: Settings | None = None) -> None:
    """Report existing indexes and a real query plan without mutating MongoDB."""
    settings = settings or get_settings()
    client = connect_mongo(settings)
    try:
        database = client[settings.mongo_database]
        collection = get_prices_collection(client, settings)
        query = {
            "Stock": "TCS",
            "Date": {
                "$gte": datetime(2020, 1, 1),
                "$lt": datetime(2020, 4, 1),
            },
        }
        indexes = collection.index_information()
        print("Existing price collection indexes:")
        for name, definition in indexes.items():
            print(f"  {name}: {definition.get('key')}")
        plan, examined, returned = _plan_summary(
            database, collection.name, query
        )
        print(
            f"Read-only TCS range query: plan={plan}; examined={examined}; "
            f"returned={returned}"
        )
    except Exception:
        logger.exception("MongoDB index diagnostics failed")
        raise
    finally:
        client.close()
