import unittest
from unittest.mock import Mock

from stock_market_analysis.mongodb.analytics import (
    industry_analytics_pipeline,
    stock_analytics_pipeline,
)
from stock_market_analysis.mongodb.loader import _upsert_documents


class MongoAnalyticsTests(unittest.TestCase):
    def test_stock_pipeline_uses_adjusted_period_prices_and_daily_range(self):
        pipeline = stock_analytics_pipeline()
        group_stage = next(stage["$group"] for stage in pipeline if "$group" in stage)
        self.assertIn("first_adj_close", group_stage)
        self.assertIn("average_range_pct", group_stage)
        self.assertIn("average_return_pct", group_stage)

    def test_industry_pipeline_joins_configured_genuine_metadata(self):
        pipeline = industry_analytics_pipeline("company_records")
        lookup = next(stage["$lookup"] for stage in pipeline if "$lookup" in stage)
        group = next(stage["$group"] for stage in pipeline if "$group" in stage)
        self.assertEqual(lookup["from"], "company_records")
        self.assertEqual(lookup["foreignField"], "Stock")
        self.assertEqual(group["_id"], "$company.Industry")

    def test_upserts_use_compound_keys_and_do_not_drop_collection(self):
        collection = Mock()
        documents = [
            {"Stock": "TCS", "Date": "2020-01-02", "Close": 100.0},
            {"Stock": "TCS", "Date": "2020-01-03", "Close": 101.0},
        ]

        processed = _upsert_documents(collection, documents, ["Stock", "Date"])

        self.assertEqual(processed, 2)
        collection.bulk_write.assert_called_once()
        collection.drop.assert_not_called()
        operations = collection.bulk_write.call_args.args[0]
        self.assertEqual(len(operations), 2)
        self.assertTrue(all(operation._upsert for operation in operations))
        self.assertEqual(operations[0]._filter["Stock"], "TCS")


if __name__ == "__main__":
    unittest.main()
