"""Genuine Yahoo Finance historical-data and metadata download."""

import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from stock_market_analysis.config import Settings, get_settings

logger = logging.getLogger(__name__)

HISTORICAL_UNIVERSE = {
    "ADANIPORTS": "ADANIPORTS.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "AXISBANK": "AXISBANK.NS",
    "BAJAJFINSV": "BAJAJFINSV.NS",
    "BAJAJ_AUTO": "BAJAJAUTO.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "BPCL": "BPCL.NS",
    "BRITANNIA": "BRITANNIA.NS",
    "CIPLA": "CIPLA.NS",
    "COALINDIA": "COALINDIA.NS",
    "DRREDDY": "DRREDDY.NS",
    "EICHERMOT": "EICHERMOT.NS",
    "GAIL": "GAIL.NS",
    "GRASIM": "GRASIM.NS",
    "HCLTECH": "HCLTECH.NS",
    "HDFC": "HDFC.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "HEROMOTOCO": "HEROMOTOCO.NS",
    "HINDALCO": "HINDALCO.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "INDUSINDBK": "INDUSINDBK.NS",
    "INFY": "INFY.NS",
    "IOC": "IOC.NS",
    "ITC": "ITC.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "LT": "LT.NS",
    "MARUTI": "MARUTI.NS",
    "MM": "M&M.NS",
    "NESTLEIND": "NESTLEIND.NS",
    "NTPC": "NTPC.NS",
    "ONGC": "ONGC.NS",
    "POWERGRID": "POWERGRID.NS",
    "RELIANCE": "RELIANCE.NS",
    "SBIN": "SBIN.NS",
    "SHREECEM": "SHREECEM.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "TCS": "TCS.NS",
    "TECHM": "TECHM.NS",
    "TITAN": "TITAN.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "UPL": "UPL.NS",
    "VEDL": "VEDL.NS",
    "WIPRO": "WIPRO.NS",
    "ZEEL": "ZEEL.NS",
}


def normalize_symbol_aliases(symbol: str) -> str:
    """Normalize common project labels without guessing a Yahoo ticker."""
    symbol = symbol.strip().upper()
    aliases = {
        "BAJAJ-AUTO": "BAJAJ_AUTO",
    }
    return aliases.get(symbol, symbol)


def normalize_history_dates(dates: pd.Series) -> pd.Series:
    """Convert aware Yahoo timestamps to NSE dates; assume naive values are NSE-local."""
    parsed = pd.to_datetime(dates)
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return parsed.dt.normalize()


def resolve_requested_symbols(symbols: list[str] | None) -> list[tuple[str, str]]:
    if symbols:
        requested = [
            (normalize_symbol_aliases(symbol), normalize_symbol_aliases(symbol))
            for symbol in symbols
        ]
        resolved = []
        for project_symbol, normalized in requested:
            if normalized in HISTORICAL_UNIVERSE:
                resolved.append((project_symbol, HISTORICAL_UNIVERSE[normalized]))
            elif "." in project_symbol:
                resolved.append((project_symbol, project_symbol))
            else:
                resolved.append((project_symbol, f"{normalized}.NS"))
        return resolved
    return list(HISTORICAL_UNIVERSE.items())


def download_historical_data(
    symbols: list[str] | None = None,
    start: str = "2011-05-02",
    end: str = "2021-04-30",
    settings: Settings | None = None,
) -> dict:
    """Download raw Yahoo history and retain dividend/split actions."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required. Install requirements.txt and retry."
        ) from exc

    from stock_market_analysis.preprocessing.validation import validate_stock_frame

    settings = settings or get_settings()
    settings.raw_stocks_dir.mkdir(parents=True, exist_ok=True)
    settings.yahoo_actions_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    report_rows = []
    metadata_rows = []
    for project_symbol, yahoo_symbol in resolve_requested_symbols(symbols):
        try:
            ticker = yf.Ticker(yahoo_symbol)
            history = ticker.history(
                start=start,
                end=end,
                auto_adjust=False,
                actions=True,
                repair=False,
            )
            if history is None or history.empty:
                raise ValueError("Yahoo returned no historical records")

            history = history.rename_axis("Date").reset_index()
            history["Date"] = normalize_history_dates(history["Date"])
            history = history.rename(
                columns={
                    "Adj Close": "Adj Close",
                    "Stock Splits": "Stock Splits",
                }
            )
            if "Adj Close" not in history.columns:
                raise ValueError("Yahoo did not provide Adj Close")

            for optional in ["Dividends", "Stock Splits"]:
                if optional not in history.columns:
                    history[optional] = 0.0

            raw = history[
                [
                    "Date",
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Adj Close",
                    "Volume",
                    "Dividends",
                    "Stock Splits",
                ]
            ].copy()
            result = validate_stock_frame(raw, stock=project_symbol)
            if result.valid_rows == 0:
                raise ValueError("No valid records remained after validation")

            raw_path = settings.raw_stocks_dir / f"{project_symbol}.csv"
            result.frame.drop(columns=["Stock"]).to_csv(
                raw_path,
                index=False,
                date_format="%Y-%m-%d",
            )

            action_frame = raw.loc[
                (raw["Dividends"].fillna(0) != 0)
                | (raw["Stock Splits"].fillna(0) != 0),
                ["Date", "Dividends", "Stock Splits"],
            ].copy()
            action_frame["Date"] = pd.to_datetime(action_frame["Date"]).dt.strftime(
                "%Y-%m-%d"
            )
            action_path = settings.yahoo_actions_dir / f"{project_symbol}.csv"
            action_frame.to_csv(action_path, index=False)

            metadata = {}
            try:
                metadata = ticker.get_info()
            except Exception:
                try:
                    metadata = ticker.info
                except Exception as exc:
                    logger.warning(
                        "%s: Yahoo metadata unavailable: %s", project_symbol, exc
                    )
                    metadata = {}

            company_name = (
                metadata.get("longName")
                or metadata.get("shortName")
                or metadata.get("name")
            )
            industry = (
                metadata.get("industry")
                or metadata.get("sector")
            )
            metadata_rows.append(
                {
                    "Symbol": project_symbol,
                    "Yahoo Symbol": yahoo_symbol,
                    "Company Name": company_name,
                    "Industry": industry,
                }
            )

            min_date = result.frame["Date"].min()
            max_date = result.frame["Date"].max()
            report_rows.append(
                {
                    "Stock": project_symbol,
                    "Yahoo Symbol": yahoo_symbol,
                    "Status": "downloaded",
                    "Downloaded rows": result.downloaded_rows,
                    "Valid rows": result.valid_rows,
                    "Invalid rows": result.invalid_rows,
                    "Duplicate rows": result.duplicate_rows,
                    "Start date": min_date.strftime("%Y-%m-%d"),
                    "End date": max_date.strftime("%Y-%m-%d"),
                    "Reason": "",
                }
            )
            rows.append(result.valid_rows)
            logger.info(
                "Downloaded %s as %s: %d valid rows",
                yahoo_symbol,
                project_symbol,
                result.valid_rows,
            )
        except Exception as exc:
            logger.warning(
                "Unavailable or failed download for %s (%s): %s",
                project_symbol,
                yahoo_symbol,
                exc,
            )
            report_rows.append(
                {
                    "Stock": project_symbol,
                    "Yahoo Symbol": yahoo_symbol,
                    "Status": "unavailable",
                    "Downloaded rows": 0,
                    "Valid rows": 0,
                    "Invalid rows": 0,
                    "Duplicate rows": 0,
                    "Start date": "",
                    "End date": "",
                    "Reason": str(exc),
                }
            )

    report = pd.DataFrame(report_rows)
    settings.validation_report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(settings.validation_report_path, index=False)

    metadata = pd.DataFrame(
        metadata_rows,
        columns=["Symbol", "Yahoo Symbol", "Company Name", "Industry"],
    )
    settings.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(settings.metadata_path, index=False)

    summary = {
        "successful_symbols": int((report["Status"] == "downloaded").sum()),
        "unavailable_symbols": int((report["Status"] == "unavailable").sum()),
        "valid_rows": int(report["Valid rows"].sum()),
        "invalid_rows": int(report["Invalid rows"].sum()),
        "duplicate_rows": int(report["Duplicate rows"].sum()),
        "report_path": str(settings.validation_report_path),
        "metadata_path": str(settings.metadata_path),
        "raw_directory": str(settings.raw_stocks_dir),
    }
    print(
        "Download summary: "
        f"{summary['successful_symbols']} downloaded, "
        f"{summary['unavailable_symbols']} unavailable, "
        f"{summary['valid_rows']} valid rows"
    )
    print(f"Validation report: {settings.validation_report_path}")
    print(f"Company metadata: {settings.metadata_path}")
    return summary
