"""Interactive MongoDB stock analysis menu."""

import logging
from datetime import datetime

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.connection import (
    connect_mongo,
    get_prices_collection,
)

logger = logging.getLogger(__name__)
START = datetime(2011, 5, 2)


def show(rows) -> None:
    if not rows:
        print("  (no results)")
        return
    keys = list(rows[0].keys())
    print("  " + " | ".join(f"{key:>14}" for key in keys))
    for row in rows:
        print("  " + " | ".join(f"{str(row[key]):>14}" for key in keys))


def most_volatile(collection) -> None:
    """Show average daily high-low range by stock."""
    pipeline = [
        {"$match": {"Date": {"$gte": START}, "Close": {"$gt": 0}}},
        {
            "$group": {
                "_id": "$Stock",
                "days": {"$sum": 1},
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
        {
            "$project": {
                "_id": 0,
                "Stock": "$_id",
                "days": 1,
                "avg_range_pct": {"$round": ["$avg_range", 3]},
            }
        },
        {"$sort": {"avg_range_pct": -1}},
        {"$limit": 10},
    ]
    show(list(collection.aggregate(pipeline, allowDiskUse=True)))


def best_growth(collection) -> None:
    """Show the highest-growing stocks over the configured historical window."""
    pipeline = [
        {"$match": {"Date": {"$gte": START}}},
        {"$sort": {"Stock": 1, "Date": 1}},
        {
            "$group": {
                "_id": "$Stock",
                "first": {"$first": "$AdjClose"},
                "last": {"$last": "$AdjClose"},
            }
        },
        {
            "$project": {
                "_id": 0,
                "Stock": "$_id",
                "cagr_raw": {
                    "$multiply": [
                        {
                            "$subtract": [
                                {"$pow": [{"$divide": ["$last", "$first"]}, 0.1]},
                                1,
                            ]
                        },
                        100,
                    ]
                },
            }
        },
        {"$sort": {"cagr_raw": -1}},
        {"$limit": 10},
        {"$project": {"Stock": 1, "cagr_pct": {"$round": ["$cagr_raw", 2]}}},
    ]
    show(list(collection.aggregate(pipeline, allowDiskUse=True)))


def yearly_summary(collection, stock: str) -> None:
    pipeline = [
        {"$match": {"Stock": stock}},
        {
            "$group": {
                "_id": {"$year": "$Date"},
                "trading_days": {"$sum": 1},
                "avg_close": {"$avg": "$AdjClose"},
                "avg_volume": {"$avg": "$Volume"},
            }
        },
        {
            "$project": {
                "_id": 0,
                "year": "$_id",
                "trading_days": 1,
                "avg_adj_close": {"$round": ["$avg_close", 1]},
                "avg_volume": {"$round": ["$avg_volume", 0]},
            }
        },
        {"$sort": {"year": 1}},
    ]
    show(list(collection.aggregate(pipeline)))


def extreme_days(collection, direction: int) -> None:
    pipeline = [
        {"$match": {"Return": {"$ne": None}}},
        {"$sort": {"Return": direction}},
        {"$limit": 5},
        {
            "$project": {
                "_id": 0,
                "Stock": 1,
                "date": {
                    "$dateToString": {"format": "%Y-%m-%d", "date": "$Date"}
                },
                "return_pct": {
                    "$round": [{"$multiply": ["$Return", 100]}, 1]
                },
            }
        },
    ]
    show(list(collection.aggregate(pipeline, allowDiskUse=True)))


def price_history(collection) -> None:
    stock = input("  Stock symbol (e.g. INFY): ").strip().upper()
    try:
        start = datetime.strptime(
            input("  From date (YYYY-MM-DD): ").strip(), "%Y-%m-%d"
        )
        end = datetime.strptime(
            input("  To date   (YYYY-MM-DD): ").strip(), "%Y-%m-%d"
        )
    except ValueError:
        print("  Please use the format YYYY-MM-DD.")
        return
    documents = list(
        collection.find(
            {"Stock": stock, "Date": {"$gte": start, "$lte": end}},
            {"_id": 0, "Date": 1, "Close": 1, "AdjClose": 1, "Volume": 1},
        ).sort("Date", 1)
    )
    print(f"  {len(documents)} trading days found")
    for document in documents[:3] + (
        [] if len(documents) <= 6 else [None]
    ) + documents[-3:]:
        if document is None:
            print("   ...")
        else:
            print(
                "  ",
                document["Date"].date(),
                round(document["Close"], 2),
                round(document["AdjClose"], 2),
                document["Volume"],
            )


MENU = """
===== NIFTY-50 MongoDB analyzer =====
 1. Most volatile stocks (avg daily range, 2011-05 on)
 2. Fastest-growing stocks (10-year CAGR)
 3. Yearly summary for one stock
 4. Biggest single-day gains
 5. Biggest single-day losses
 6. Price history between two dates
 0. Exit"""


def run_mongo_app(settings: Settings | None = None) -> None:
    """Run the menu until the user selects Exit."""
    settings = settings or get_settings()
    client = connect_mongo(settings)
    try:
        collection = get_prices_collection(client, settings)
        while True:
            print(MENU)
            choice = input("Choose: ").strip()
            if choice == "1":
                most_volatile(collection)
            elif choice == "2":
                best_growth(collection)
            elif choice == "3":
                yearly_summary(
                    collection, input("  Stock symbol: ").strip().upper()
                )
            elif choice == "4":
                extreme_days(collection, -1)
            elif choice == "5":
                extreme_days(collection, 1)
            elif choice == "6":
                price_history(collection)
            elif choice == "0":
                break
            else:
                print("  Invalid choice.")
    except Exception:
        logger.exception("MongoDB analysis menu failed")
        raise
    finally:
        client.close()
