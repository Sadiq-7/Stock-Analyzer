import unittest

from stock_market_analysis.hadoop.streaming import map_rows, reduce_rows


class HadoopStreamingTests(unittest.TestCase):
    def test_mapper_skips_header_and_respects_date_cutoff(self):
        lines = [
            "Date,Symbol,Series,Prev Close,Open,High,Low,Last,Close\n",
            "2011-05-01,TCS,EQ,90,90,110,100,105,105\n",
            "2011-05-02,TCS,EQ,90,90,110,100,105,105\n",
        ]

        self.assertEqual(
            list(map_rows(lines, input_path="TCS.csv", cutoff="2011-05-02")),
            ["TCS\t9.5238"],
        )

    def test_reducer_aggregates_sorted_records_and_skips_malformed_lines(self):
        lines = ["INFY\t10\n", "broken\n", "INFY\t20\n", "TCS\t4\n"]

        self.assertEqual(
            list(reduce_rows(lines)),
            ["INFY\t2\t15.000\t20.00", "TCS\t1\t4.000\t4.00"],
        )


if __name__ == "__main__":
    unittest.main()
