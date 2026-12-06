import unittest

import pandas as pd

from stock_market_analysis.mongodb.schema import (
    metadata_document,
    prepare_metadata_frame,
    prepare_price_frame,
    price_document,
)


def price_fixture():
    return pd.DataFrame(
        {
            "Stock": ["TCS", "TCS"],
            "Date": pd.to_datetime(["2020-01-02", "2020-01-02"]),
            "Open": [100.0, 100.0],
            "High": [105.0, 105.0],
            "Low": [99.0, 99.0],
            "Close": [104.0, 104.0],
            "Volume": [1000, 1000],
            "AdjOpen": [90.0, 90.0],
            "AdjHigh": [94.5, 94.5],
            "AdjLow": [89.1, 89.1],
            "AdjClose": [93.6, 93.6],
            "AdjVolume": [1000.0, 1000.0],
            "ret": [None, None],
            "adj_factor": [0.9, 0.9],
        }
    )


class MongoSchemaTests(unittest.TestCase):
    def test_exact_duplicates_are_collapsed_and_bson_types_are_native(self):
        frame, duplicate_rows = prepare_price_frame(price_fixture())
        document = price_document(frame.iloc[0].to_dict())

        self.assertEqual(len(frame), 1)
        self.assertEqual(duplicate_rows, 1)
        self.assertEqual(document["Stock"], "TCS")
        self.assertEqual(document["Volume"], 1000)
        self.assertIsNone(document["ret"])
        self.assertEqual(document["Date"].isoformat(), "2020-01-02T00:00:00")

    def test_conflicting_duplicates_are_rejected(self):
        frame = price_fixture()
        frame.loc[1, "Close"] = 103.0
        with self.assertRaisesRegex(ValueError, "conflicting Stock/Date"):
            prepare_price_frame(frame)

    def test_invalid_prices_are_rejected_before_ingestion(self):
        frame = price_fixture().iloc[:1].copy()
        frame.loc[0, "High"] = 90
        with self.assertRaisesRegex(ValueError, "invalid OHLC"):
            prepare_price_frame(frame)

    def test_genuine_industry_metadata_is_preserved(self):
        metadata = pd.DataFrame(
            {
                "Symbol": ["TCS"],
                "Yahoo Symbol": ["TCS.NS"],
                "Company Name": ["Tata Consultancy Services"],
                "Industry": ["Information Technology Services"],
            }
        )
        row = prepare_metadata_frame(metadata).iloc[0].to_dict()
        document = metadata_document(row)
        self.assertEqual(document["Industry"], "Information Technology Services")
        self.assertEqual(document["YahooSymbol"], "TCS.NS")

    def test_duplicate_metadata_symbols_are_rejected(self):
        metadata = pd.DataFrame(
            {
                "Symbol": ["TCS", "TCS"],
                "Yahoo Symbol": ["TCS.NS", "TCS.NS"],
                "Company Name": ["TCS", "TCS"],
                "Industry": ["IT", "IT"],
            }
        )
        with self.assertRaisesRegex(ValueError, "duplicate stock symbols"):
            prepare_metadata_frame(metadata)


if __name__ == "__main__":
    unittest.main()
