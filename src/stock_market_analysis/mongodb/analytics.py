"""MongoDB aggregation pipelines for genuine stock and industry analytics."""

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import connect_mongo


def stock_analytics_pipeline() -> list[dict]:
    return [
        {
            "$match": {
                "High": {"$gt": 0},
                "Low": {"$gt": 0},
                "Close": {"$gt": 0},
            }
        },
        {"$sort": {"Stock": 1, "Date": 1}},
        {
            "$group": {
                "_id": "$Stock",
                "observations": {"$sum": 1},
                "average_range_pct": {
                    "$avg": {
                        "$multiply": [
                            {"$divide": [{"$subtract": ["$High", "$Low"]}, "$Close"]},
                            100,
                        ]
                    }
                },
                "average_return_pct": {
                    "$avg": {"$multiply": ["$ret", 100]}
                },
                "first_adj_close": {"$first": "$AdjClose"},
                "last_adj_close": {"$last": "$AdjClose"},
                "start_date": {"$first": "$Date"},
                "end_date": {"$last": "$Date"},
            }
        },
        {
            "$project": {
                "_id": 0,
                "Stock": "$_id",
                "observations": 1,
                "average_range_pct": 1,
                "average_return_pct": 1,
                "period_adjusted_return_pct": {
                    "$multiply": [
                        {
                            "$subtract": [
                                {"$divide": ["$last_adj_close", "$first_adj_close"]},
                                1,
                            ]
                        },
                        100,
                    ]
                },
                "start_date": 1,
                "end_date": 1,
            }
        },
        {"$sort": {"average_range_pct": -1}},
    ]


def industry_analytics_pipeline(metadata_collection: str) -> list[dict]:
    return [
        {
            "$match": {
                "High": {"$gt": 0},
                "Low": {"$gt": 0},
                "Close": {"$gt": 0},
            }
        },
        {
            "$lookup": {
                "from": metadata_collection,
                "localField": "Stock",
                "foreignField": "Stock",
                "as": "company",
            }
        },
        {"$unwind": "$company"},
        {
            "$group": {
                "_id": "$company.Industry",
                "stocks": {"$addToSet": "$Stock"},
                "observations": {"$sum": 1},
                "average_range_pct": {
                    "$avg": {
                        "$multiply": [
                            {"$divide": [{"$subtract": ["$High", "$Low"]}, "$Close"]},
                            100,
                        ]
                    }
                },
                "average_return_pct": {
                    "$avg": {"$multiply": ["$ret", 100]}
                },
            }
        },
        {
            "$project": {
                "_id": 0,
                "Industry": "$_id",
                "stock_count": {"$size": "$stocks"},
                "observations": 1,
                "average_range_pct": 1,
                "average_return_pct": 1,
            }
        },
        {"$sort": {"average_range_pct": -1}},
    ]


def _run_pipeline(pipeline: list[dict], settings: Settings) -> list[dict]:
    with connect_mongo(settings) as client:
        collection = client[settings.mongo_database][settings.mongo_collection]
        return list(collection.aggregate(pipeline, allowDiskUse=True))


def run_stock_analytics(settings: Settings | None = None) -> list[dict]:
    settings = settings or get_settings()
    return _run_pipeline(stock_analytics_pipeline(), settings)


def run_industry_analytics(settings: Settings | None = None) -> list[dict]:
    settings = settings or get_settings()
    return _run_pipeline(
        industry_analytics_pipeline(settings.mongo_metadata_collection), settings
    )
