import unittest

import pandas as pd

from stock_market_analysis.dashboard.indicators import add_technical_indicators


class TechnicalIndicatorTests(unittest.TestCase):
    def test_indicators_use_historical_closes_and_respect_warmup(self):
        frame = pd.DataFrame(
            {
                "Date": pd.date_range("2020-01-01", periods=80, freq="D"),
                "Close": [float(value) for value in range(1, 81)],
            }
        )

        result = add_technical_indicators(frame)

        self.assertTrue(pd.isna(result.loc[18, "SMA 20"]))
        self.assertEqual(result.loc[19, "SMA 20"], 10.5)
        self.assertEqual(result.loc[49, "SMA 50"], 25.5)
        self.assertEqual(result.loc[30, "RSI 14"], 100)
        self.assertTrue(pd.notna(result.loc[33, "MACD signal"]))

    def test_indicators_require_date_and_close(self):
        with self.assertRaisesRegex(ValueError, "Date and Close"):
            add_technical_indicators(pd.DataFrame({"Close": [1.0, 2.0]}))


if __name__ == "__main__":
    unittest.main()
