"""Validation helpers for downloaded historical stock records."""

import logging
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]


@dataclass(frozen=True)
class ValidationResult:
    frame: pd.DataFrame
    downloaded_rows: int
    duplicate_rows: int
    invalid_rows: int
    valid_rows: int
    reasons: dict[str, int]


def validate_stock_frame(
    frame: pd.DataFrame,
    *,
    stock: str,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> ValidationResult:
    """Return genuinely valid records and counts for invalid observations."""
    downloaded_rows = len(frame)
    frame = frame.copy()
    missing_columns = set(required_columns) - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{stock}: downloaded data is missing columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    frame["Stock"] = stock
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    frame["Date"] = frame["Date"].dt.tz_convert(None).dt.normalize()

    for column in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    reasons: dict[str, int] = {}
    reasons["missing_stock"] = int(frame["Stock"].isna().sum())
    reasons["invalid_date"] = int(frame["Date"].isna().sum())
    reasons["missing_or_nonpositive_price"] = int(
        frame[["Open", "High", "Low", "Close", "Adj Close"]]
        .isna()
        .any(axis=1)
        .sum()
        + frame[["Open", "High", "Low", "Close", "Adj Close"]]
        .le(0)
        .any(axis=1)
        .sum()
    )
    reasons["invalid_ohlc"] = int(
        (
            (frame["High"] < frame["Open"])
            | (frame["High"] < frame["Low"])
            | (frame["High"] < frame["Close"])
            | (frame["Low"] > frame["Open"])
            | (frame["Low"] > frame["High"])
            | (frame["Low"] > frame["Close"])
        )
        .fillna(False)
        .sum()
    )
    reasons["invalid_volume"] = int(
        frame["Volume"].isna().fillna(False).sum()
        + frame["Volume"].lt(0).fillna(False).sum()
    )

    valid_mask = (
        frame["Stock"].astype(str).str.strip().ne("")
        & frame["Date"].notna()
        & frame[["Open", "High", "Low", "Close", "Adj Close"]].gt(0).all(axis=1)
        & frame["Volume"].ge(0).fillna(False)
        & (frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1))
        & (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1))
    )
    invalid_rows = int((~valid_mask).sum())
    valid = frame.loc[valid_mask].copy()
    before_duplicate_removal = len(valid)
    valid = valid.drop_duplicates(subset=["Stock", "Date"], keep="last")
    duplicate_rows = before_duplicate_removal - len(valid)

    if invalid_rows:
        logger.warning("%s: rejected %d invalid downloaded rows", stock, invalid_rows)
    if duplicate_rows:
        logger.warning("%s: removed %d duplicate stock/date rows", stock, duplicate_rows)

    return ValidationResult(
        frame=valid,
        downloaded_rows=downloaded_rows,
        duplicate_rows=duplicate_rows,
        invalid_rows=invalid_rows,
        valid_rows=len(valid),
        reasons=reasons,
    )
