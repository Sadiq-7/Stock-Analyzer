"""Cached access to real project datasets for the Streamlit dashboard."""

from pathlib import Path

import pandas as pd
import streamlit as st

from stock_market_analysis.config import Settings, get_settings

PRICE_COLUMNS = [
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
    "AdjVolume",
    "ret",
    "adj_factor",
]


class DashboardDataError(RuntimeError):
    """Raised when a requested dashboard dataset cannot be loaded."""


def resolve_source(source: str, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    if source == "Auto":
        return "Parquet" if settings.clean_parquet_path.exists() else "MongoDB"
    return source


@st.cache_data(show_spinner=False)
def read_csv_data(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise DashboardDataError(f"Analysis output is not available: {file_path.name}")
    try:
        return pd.read_csv(file_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DashboardDataError(f"Could not read {file_path.name}: {exc}") from exc


@st.cache_data(show_spinner=False)
def load_price_data(
    source: str,
    parquet_path: str,
    mongo_uri: str,
    mongo_database: str,
    mongo_collection: str,
    stock: str | None = None,
) -> pd.DataFrame:
    """Load real adjusted-price records from Parquet or the configured MongoDB."""
    columns = PRICE_COLUMNS
    if source == "Parquet":
        path = Path(parquet_path)
        if not path.exists():
            raise DashboardDataError(
                f"Cleaned Parquet data is missing: {path}. Run "
                "`python -m stock_market_analysis build-clean` after placing "
                "the source CSV files under data/stocks/."
            )
        try:
            frame = pd.read_parquet(
                path,
                columns=columns,
                filters=[("Stock", "==", stock)] if stock else None,
            )
        except (OSError, ImportError, ValueError) as exc:
            raise DashboardDataError(
                f"Could not load cleaned Parquet data from {path}: {exc}"
            ) from exc
    elif source == "MongoDB":
        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise DashboardDataError(
                "MongoDB data source requires PyMongo. Install the project "
                "requirements with `python -m pip install -r requirements.txt`."
            ) from exc

        query = {"Stock": stock} if stock else {}
        projection = {column: 1 for column in columns}
        projection["Return"] = 1
        try:
            with MongoClient(mongo_uri, serverSelectionTimeoutMS=3000) as client:
                collection = client[mongo_database][mongo_collection]
                documents = list(
                    collection.find(query, projection).sort(
                        [("Stock", 1), ("Date", 1)]
                    )
                )
        except Exception as exc:
            raise DashboardDataError(
                f"Could not connect to MongoDB at the configured URI or read "
                f"{mongo_database}.{mongo_collection}: {exc}"
            ) from exc
        frame = pd.DataFrame.from_records(documents)
        if "_id" in frame.columns:
            frame = frame.drop(columns="_id")
        if "ret" not in frame.columns and "Return" in frame.columns:
            frame = frame.rename(columns={"Return": "ret"})
    else:
        raise DashboardDataError(f"Unsupported data source: {source}")

    if frame.empty:
        description = f" for {stock}" if stock else ""
        raise DashboardDataError(f"No price records were found{description}.")
    if "Date" not in frame.columns or "Stock" not in frame.columns:
        raise DashboardDataError("The price dataset must include Stock and Date fields.")

    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).sort_values(["Stock", "Date"])
    if frame.empty:
        raise DashboardDataError("The price dataset contains no valid dates.")
    for column in PRICE_COLUMNS:
        if column in frame.columns and column not in {"Stock", "Date"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    price_columns = [
        column
        for column in ["Open", "High", "Low", "Close", "AdjOpen", "AdjHigh", "AdjLow", "AdjClose"]
        if column in frame.columns
    ]
    if price_columns:
        invalid_prices = frame[price_columns].le(0).any(axis=1) | frame[price_columns].isna().any(axis=1)
        if invalid_prices.any():
            frame = frame.loc[~invalid_prices].copy()
    if "Volume" in frame.columns:
        frame = frame.loc[frame["Volume"].isna() | frame["Volume"].ge(0)].copy()
    if "Open" in frame.columns and {"High", "Low", "Close"} <= set(frame.columns):
        invalid_ohlc = (
            (frame["High"] < frame["Open"])
            | (frame["High"] < frame["Low"])
            | (frame["High"] < frame["Close"])
            | (frame["Low"] > frame["Open"])
            | (frame["Low"] > frame["High"])
            | (frame["Low"] > frame["Close"])
        )
        frame = frame.loc[~invalid_ohlc.fillna(False)].copy()
    if frame.empty:
        raise DashboardDataError(
            "No valid positive-price OHLC records remain after data validation."
        )
    return frame.reset_index(drop=True)


def get_price_data(source: str, stock: str | None = None) -> pd.DataFrame:
    settings = get_settings()
    selected_source = resolve_source(source, settings)
    return load_price_data(
        selected_source,
        str(settings.clean_parquet_path),
        settings.mongo_uri,
        settings.mongo_database,
        settings.mongo_collection,
        stock,
    )


def get_stock_symbols(source: str) -> list[str]:
    settings = get_settings()
    selected_source = resolve_source(source, settings)
    if selected_source == "Parquet" and settings.clean_parquet_path.exists():
        try:
            frame = pd.read_parquet(settings.clean_parquet_path, columns=["Stock"])
            return sorted(frame["Stock"].dropna().astype(str).unique().tolist())
        except (OSError, ImportError, ValueError) as exc:
            raise DashboardDataError(
                f"Could not read stock symbols from cleaned Parquet data: {exc}"
            ) from exc
    if selected_source == "MongoDB":
        try:
            from pymongo import MongoClient

            with MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=3000) as client:
                symbols = client[settings.mongo_database][
                    settings.mongo_collection
                ].distinct("Stock")
            return sorted(str(symbol) for symbol in symbols if symbol)
        except ImportError as exc:
            raise DashboardDataError(
                "MongoDB symbol lookup requires PyMongo. Install requirements.txt."
            ) from exc
        except Exception as exc:
            raise DashboardDataError(f"Could not list MongoDB stock symbols: {exc}") from exc

    if settings.results_10y_path.is_file():
        try:
            summary = pd.read_csv(settings.results_10y_path, usecols=["Stock"])
            return sorted(summary["Stock"].dropna().astype(str).unique().tolist())
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            raise DashboardDataError(f"Could not read stock summary symbols: {exc}") from exc
    return []


def select_date_range(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    minimum = frame["Date"].min().date()
    maximum = frame["Date"].max().date()
    selected = st.date_input(
        "Date range",
        value=(minimum, maximum),
        min_value=minimum,
        max_value=maximum,
        key=f"date_range_{key}",
    )
    if not isinstance(selected, tuple) or len(selected) != 2:
        return frame
    start, end = selected
    if start > end:
        st.warning("The start date must be on or before the end date.")
        return frame.iloc[0:0]
    return frame.loc[
        frame["Date"].dt.date.between(start, end)
    ].reset_index(drop=True)


def mongo_range_analytics() -> pd.DataFrame:
    """Run genuine MongoDB stock-level range and return aggregations."""
    settings = get_settings()
    try:
        from stock_market_analysis.mongodb.analytics import run_stock_analytics

        rows = run_stock_analytics(settings)
    except Exception as exc:
        if isinstance(exc, ImportError):
            raise DashboardDataError(
                "MongoDB analytics requires PyMongo. Install requirements.txt."
            ) from exc
        raise DashboardDataError(
            f"MongoDB stock analytics failed ({type(exc).__name__}). "
            "Check the configured service and loaded price collection."
        ) from exc
    if not rows:
        raise DashboardDataError(
            "MongoDB returned no stock range results. Load cleaned records first."
        )
    return pd.DataFrame(rows)


def mongo_industry_analytics() -> pd.DataFrame:
    """Run a MongoDB aggregation grouped by genuine Yahoo Industry metadata."""
    settings = get_settings()
    try:
        from stock_market_analysis.mongodb.analytics import run_industry_analytics

        rows = run_industry_analytics(settings)
    except Exception as exc:
        if isinstance(exc, ImportError):
            raise DashboardDataError(
                "MongoDB analytics requires PyMongo. Install requirements.txt."
            ) from exc
        raise DashboardDataError(
            f"MongoDB industry analytics failed ({type(exc).__name__}). "
            "Load company metadata and check the configured service."
        ) from exc
    if not rows:
        raise DashboardDataError(
            "MongoDB returned no industry results. Load genuine company metadata "
            "with the price records first."
        )
    return pd.DataFrame(rows)
