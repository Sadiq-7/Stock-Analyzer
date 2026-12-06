import unittest
from pathlib import Path
import tempfile

import pandas as pd

from stock_market_analysis.config import get_settings
from stock_market_analysis.hadoop.streaming import (
    OUTPUT_COLUMNS,
    _prepare_input,
    _validate_reducer_output,
    map_rows,
    reduce_rows,
)


class HadoopStreamingTests(unittest.TestCase):
    def test_mapper_skips_header_and_respects_date_cutoff(self):
        lines = [
            "Date,Symbol,Series,Prev Close,Open,High,Low,Last,Close\n",
            "2011-05-01,TCS,EQ,90,90,110,100,105,105\n",
            "2011-05-02,TCS,EQ,90,90,110,100,105,105\n",
        ]

        self.assertEqual(
            list(map_rows(lines, input_path="TCS.csv", cutoff="2011-05-02")),
            ["STOCK|TCS\t2011-05-02\t9.5238095238\t\t"],
        )

    def test_mapper_emits_stock_and_genuine_industry_groups(self):
        lines = [
            "Stock,Industry,Date,High,Low,Close,AdjClose,ret\n",
            "TCS,Information Technology Services,2020-01-02,105,99,104,93.6,0.01\n",
        ]
        self.assertEqual(
            list(map_rows(lines)),
            [
                "STOCK|TCS\t2020-01-02\t5.7692307692\t0.01\t93.6",
                "INDUSTRY|Information Technology Services\t2020-01-02"
                "\t5.7692307692\t0.01\t93.6",
            ],
        )

    def test_reducer_aggregates_stock_and_industry_groups(self):
        lines = [
            "INDUSTRY|IT\t2020-01-02\t5\t0.01\t90\n",
            "INDUSTRY|IT\t2020-01-03\t7\t-0.01\t91\n",
            "STOCK|TCS\t2020-01-02\t5\t0.01\t90\n",
            "STOCK|TCS\t2020-01-03\t7\t-0.01\t91\n",
        ]
        self.assertEqual(
            list(reduce_rows(lines)),
            [
                "industry\tIT\t2\t6.00000000\t7.00000000\t0.00000000"
                "\t\t2020-01-02\t2020-01-03",
                "stock\tTCS\t2\t6.00000000\t7.00000000\t0.00000000"
                "\t1.11111111\t2020-01-02\t2020-01-03",
            ],
        )

    def test_reducer_output_validation_accepts_valid_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "analytics.tsv"
            output_path.write_text(
                "\t".join(OUTPUT_COLUMNS)
                + "\nstock\tTCS\t2\t5.0\t7.0\t0.1\t1.1\t2020-01-02\t2020-01-03\n",
                encoding="utf-8",
            )
            self.assertEqual(_validate_reducer_output(output_path), 1)

    def test_reducer_output_validation_rejects_empty_analytics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "analytics.tsv"
            output_path.write_text("\t".join(OUTPUT_COLUMNS) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "no analytics rows"):
                _validate_reducer_output(output_path)

    @unittest.skipUnless(
        get_settings().clean_parquet_path.is_file()
        and get_settings().metadata_path.is_file(),
        "Requires genuine local Parquet and company metadata",
    )
    def test_hadoop_input_export_uses_genuine_dataset_and_metadata(self):
        settings = get_settings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "input.csv"
            row_count = _prepare_input(settings, output_path)
            exported = pd.read_csv(output_path)

        self.assertEqual(row_count, 113252)
        self.assertEqual(len(exported), row_count)
        self.assertEqual(exported["Stock"].nunique(), 46)
        self.assertTrue(exported["Industry"].notna().all())
        self.assertEqual(
            exported.loc[exported["Stock"] == "TCS", "Industry"].iloc[0],
            "Information Technology Services",
        )


if __name__ == "__main__":
    unittest.main()
