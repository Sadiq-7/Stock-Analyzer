import os
import unittest
from pathlib import Path
from unittest.mock import patch

from stock_market_analysis.config import get_settings


class SettingsTests(unittest.TestCase):
    def tearDown(self):
        get_settings.cache_clear()

    def test_environment_paths_are_resolved(self):
        with patch.dict(
            os.environ,
            {
                "STOCK_ANALYSIS_ROOT": ".",
                "STOCK_ANALYSIS_DATA_DIR": "custom-data",
                "STOCK_ANALYSIS_PARQUET": "custom-data/stocks.parquet",
            },
            clear=False,
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertTrue(settings.project_root.is_absolute())
        self.assertEqual(settings.data_dir, Path("custom-data").resolve())
        self.assertEqual(
            settings.clean_parquet_path, Path("custom-data/stocks.parquet").resolve()
        )


if __name__ == "__main__":
    unittest.main()
