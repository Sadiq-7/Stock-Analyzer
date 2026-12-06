from io import StringIO
import unittest

import pandas as pd

from stock_market_analysis.ingestion.downloader import (
    HISTORICAL_UNIVERSE,
    normalize_symbol_aliases,
    normalize_history_dates,
)
from stock_market_analysis.preprocessing.validation import validate_stock_frame


class DataValidationTests(unittest.TestCase):
    def test_valid_frame_is_preserved_and_dates_are_normalized(self):
        frame = pd.DataFrame(
            {
                "Date": ["2024-01-02", "2024-01-03"],
                "Open": [100.0, 101.0],
                "High": [105.0, 106.0],
                "Low": [99.0, 100.0],
                "Close": [104.0, 105.0],
                "Adj Close": [100.0, 101.0],
                "Volume": [1000, 1100],
            }
        )

        result = validate_stock_frame(frame, stock="TCS")

        self.assertEqual(result.valid_rows, 2)
        self.assertEqual(result.invalid_rows, 0)
        self.assertEqual(result.duplicate_rows, 0)
        self.assertEqual(result.frame["Date"].dt.strftime("%Y-%m-%d").tolist(),
                         ["2024-01-02", "2024-01-03"])

    def test_invalid_ohlc_missing_prices_and_negative_volume_are_rejected(self):
        frame = pd.DataFrame(
            {
                "Date": ["2024-01-02", "2024-01-03", "2024-01-04"],
                "Open": [100.0, 101.0, 100.0],
                "High": [90.0, 106.0, 105.0],
                "Low": [99.0, 100.0, 99.0],
                "Close": [95.0, 105.0, 104.0],
                "Adj Close": [95.0, 105.0, 104.0],
                "Volume": [1000, -1, 1000],
            }
        )

        result = validate_stock_frame(frame, stock="TCS")

        self.assertEqual(result.valid_rows, 1)
        self.assertEqual(result.invalid_rows, 2)

    def test_duplicate_stock_dates_are_removed(self):
        frame = pd.DataFrame(
            {
                "Date": ["2024-01-02", "2024-01-02"],
                "Open": [100.0, 101.0],
                "High": [105.0, 106.0],
                "Low": [99.0, 100.0],
                "Close": [104.0, 105.0],
                "Adj Close": [104.0, 105.0],
                "Volume": [1000, 1100],
            }
        )

        result = validate_stock_frame(frame, stock="TCS")

        self.assertEqual(result.valid_rows, 1)
        self.assertEqual(result.duplicate_rows, 1)

    def test_initial_universe_and_symbol_aliases_are_explicit(self):
        self.assertEqual(len(HISTORICAL_UNIVERSE), 49)
        self.assertEqual(HISTORICAL_UNIVERSE["MM"], "M&M.NS")
        self.assertEqual(HISTORICAL_UNIVERSE["BAJAJ_AUTO"], "BAJAJAUTO.NS")
        self.assertEqual(normalize_symbol_aliases("BAJAJ-AUTO"), "BAJAJ_AUTO")

    def test_asia_kolkata_timestamps_preserve_local_calendar_dates(self):
        dates = pd.Series(
            pd.DatetimeIndex(
                ["2011-05-02 00:00:00", "2021-04-29 00:00:00"]
            ).tz_localize("Asia/Kolkata")
        )

        normalized = normalize_history_dates(dates)

        self.assertEqual(
            normalized.dt.strftime("%Y-%m-%d").tolist(),
            ["2011-05-02", "2021-04-29"],
        )

    def test_fixed_plus_0530_timestamps_preserve_local_calendar_dates(self):
        dates = pd.Series(
            pd.to_datetime(
                ["2011-05-02 00:00:00+05:30", "2021-04-29 00:00:00+05:30"]
            )
        )

        normalized = normalize_history_dates(dates)

        self.assertEqual(
            normalized.dt.strftime("%Y-%m-%d").tolist(),
            ["2011-05-02", "2021-04-29"],
        )

    def test_timezone_naive_timestamps_are_treated_as_exchange_local(self):
        dates = pd.Series(
            pd.to_datetime(["2011-05-02 00:00:00", "2021-04-29 23:59:00"])
        )

        normalized = normalize_history_dates(dates)

        self.assertEqual(
            normalized.dt.strftime("%Y-%m-%d").tolist(),
            ["2011-05-02", "2021-04-29"],
        )

    def test_utc_timestamp_is_converted_to_nse_calendar_date(self):
        dates = pd.Series(pd.to_datetime(["2021-04-29 18:30:00+00:00"]))

        normalized = normalize_history_dates(dates)

        self.assertEqual(normalized.dt.strftime("%Y-%m-%d").tolist(), ["2021-04-30"])

    def test_normalized_dates_survive_csv_round_trip(self):
        dates = pd.Series(pd.to_datetime(["2021-04-29 18:30:00+00:00"]))
        frame = pd.DataFrame({"Date": normalize_history_dates(dates)})
        csv_buffer = StringIO()

        frame.to_csv(csv_buffer, index=False, date_format="%Y-%m-%d")
        csv_buffer.seek(0)
        restored = pd.read_csv(csv_buffer, parse_dates=["Date"])

        self.assertEqual(
            restored["Date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2021-04-30"],
        )


if __name__ == "__main__":
    unittest.main()
