"""MongoDB connection helpers with lazy PyMongo dependency loading."""

from stock_market_analysis.config import Settings, get_settings


def connect_mongo(settings: Settings | None = None):
    """Create a MongoDB client using the configured connection URI."""
    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise RuntimeError(
            "PyMongo is required for MongoDB workflows. Install requirements.txt first."
        ) from exc
    settings = settings or get_settings()
    return MongoClient(
        settings.mongo_uri,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
    )


def get_prices_collection(client, settings: Settings | None = None):
    """Return the configured stock-prices collection."""
    settings = settings or get_settings()
    return client[settings.mongo_database][settings.mongo_collection]
