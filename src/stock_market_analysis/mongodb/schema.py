"""Validation and document schema for genuine cleaned stock data."""

import numpy as np
import pandas as pd

PRICE_FIELDS = [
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
PRICE_KEYS = ["Stock", "Date"]
PRICE_NUMERIC_FIELDS = [
    column for column in PRICE_FIELDS if column not in {"Stock", "Date", "ret"}
]
METADATA_FIELDS = ["Symbol", "Yahoo Symbol", "Company Name", "Industry"]


def prepare_price_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate stock rows, collapse exact duplicates, and reject conflicts."""
    missing = set(PRICE_FIELDS) - set(frame.columns)
    if missing:
        raise ValueError(
            "Cleaned stock data is missing columns: " + ", ".join(sorted(missing))
        )
    data = frame[PRICE_FIELDS].copy()
    if data.empty:
        raise ValueError("Cleaned stock data is empty.")
    data["Stock"] = data["Stock"].astype("string").str.strip()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    if data["Stock"].isna().any() or data["Stock"].eq("").any():
        raise ValueError("Cleaned stock data contains a missing or blank Stock.")
    if data["Date"].isna().any():
        raise ValueError("Cleaned stock data contains invalid Date values.")
    if data["Date"].dt.tz is not None:
        raise ValueError("Stock dates must be timezone-naive exchange-local dates.")

    for column in PRICE_NUMERIC_FIELDS + ["ret"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    numeric = data[PRICE_NUMERIC_FIELDS].to_numpy(dtype="float64")
    if not np.isfinite(numeric).all():
        raise ValueError("Cleaned stock data contains missing or non-finite prices.")
    if data["ret"].notna().any() and not np.isfinite(
        data["ret"].dropna().to_numpy(dtype="float64")
    ).all():
        raise ValueError("Cleaned stock data contains non-finite returns.")
    if (data[["Open", "High", "Low", "Close", "AdjOpen", "AdjHigh", "AdjLow", "AdjClose"]] <= 0).any().any():
        raise ValueError("Cleaned stock data contains non-positive prices.")
    if (data[["Volume", "AdjVolume"]] < 0).any().any():
        raise ValueError("Cleaned stock data contains negative volume.")
    invalid_ohlc = (
        (data["High"] < data[["Open", "Low", "Close"]].max(axis=1))
        | (data["Low"] > data[["Open", "High", "Close"]].min(axis=1))
    )
    if invalid_ohlc.any():
        raise ValueError(
            f"Cleaned stock data contains {int(invalid_ohlc.sum())} invalid OHLC rows."
        )

    repeated = data.duplicated(PRICE_KEYS, keep=False)
    if repeated.any():
        value_fields = [column for column in PRICE_FIELDS if column not in PRICE_KEYS]
        conflicts = (
            data.loc[repeated]
            .groupby(PRICE_KEYS, dropna=False)[value_fields]
            .nunique(dropna=False)
            .gt(1)
            .any(axis=1)
        )
        if conflicts.any():
            raise ValueError(
                f"Cleaned stock data has {int(conflicts.sum())} conflicting "
                "Stock/Date keys; no rows were ingested."
            )
    duplicate_rows = int(data.duplicated(PRICE_KEYS, keep="first").sum())
    data = data.drop_duplicates(PRICE_KEYS, keep="first")
    data = data.sort_values(PRICE_KEYS).reset_index(drop=True)
    return data, duplicate_rows


def prepare_metadata_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate genuine provider metadata without inventing missing labels."""
    missing = set(METADATA_FIELDS) - set(frame.columns)
    if missing:
        raise ValueError(
            "Company metadata is missing columns: " + ", ".join(sorted(missing))
        )
    data = frame[METADATA_FIELDS].copy()
    data["Symbol"] = data["Symbol"].astype("string").str.strip()
    if data.empty or data["Symbol"].isna().any() or data["Symbol"].eq("").any():
        raise ValueError("Company metadata contains no usable stock symbols.")
    if data["Symbol"].duplicated().any():
        raise ValueError("Company metadata contains duplicate stock symbols.")
    for column in ["Yahoo Symbol", "Company Name", "Industry"]:
        data[column] = data[column].astype(object).where(data[column].notna(), None)
    return data


def price_document(record: dict) -> dict:
    """Convert validated row values to BSON-compatible Python values."""
    document = {}
    for column in PRICE_FIELDS:
        value = record[column]
        if pd.isna(value):
            document[column] = None
        elif column == "Date":
            document[column] = pd.Timestamp(value).to_pydatetime()
        elif column == "Stock":
            document[column] = str(value)
        elif column == "Volume":
            document[column] = int(value)
        elif column == "ret":
            document[column] = float(value)
        else:
            document[column] = float(value)
    return document


def metadata_document(record: dict) -> dict:
    return {
        "Stock": str(record["Symbol"]),
        "YahooSymbol": record["Yahoo Symbol"],
        "CompanyName": record["Company Name"],
        "Industry": record["Industry"],
    }
