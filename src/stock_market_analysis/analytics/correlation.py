"""Daily return correlation analysis."""

import logging
from itertools import combinations

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def run_correlation_analysis(settings: Settings | None = None) -> None:
    """Build and save the complete-case daily return correlation matrix."""
    settings = settings or get_settings()
    spark = create_spark("Correlation")
    try:
        import pandas as pd
        from pyspark.ml.feature import VectorAssembler
        from pyspark.ml.stat import Correlation
        from pyspark.sql import functions as F

        df = (
            spark.read.parquet(str(settings.clean_parquet_path))
            .filter(F.col("Date") >= F.lit("2011-05-02").cast("date"))
            .select("Stock", "Date", "ret")
        )
        stocks = sorted(row["Stock"] for row in df.select("Stock").distinct().collect())
        wide = df.groupBy("Date").pivot("Stock", stocks).agg(F.first("ret")).dropna()
        wide = wide.toDF(*[column.replace("-", "_") for column in wide.columns])
        columns = [column for column in wide.columns if column != "Date"]
        print("Trading days used:", wide.count(), "| stocks:", len(columns))
        vector = (
            VectorAssembler(inputCols=columns, outputCol="features")
            .transform(wide)
            .select("features")
        )
        matrix = Correlation.corr(vector, "features", "pearson").head()[0].toArray()
        correlation = pd.DataFrame(matrix, index=columns, columns=columns)
        settings.correlation_matrix_path.parent.mkdir(parents=True, exist_ok=True)
        correlation.round(3).to_csv(settings.correlation_matrix_path)

        pairs = sorted(
            [
                (left, right, correlation.loc[left, right])
                for left, right in combinations(columns, 2)
            ],
            key=lambda item: item[2],
            reverse=True,
        )
        print("\nMost correlated pairs:")
        for left, right, value in pairs[:10]:
            print(f"  {left:12s} {right:12s} {value:.2f}")
        print("\nLeast correlated pairs:")
        for left, right, value in pairs[-10:]:
            print(f"  {left:12s} {right:12s} {value:.2f}")
        average = ((correlation.sum() - 1) / (len(columns) - 1)).sort_values(
            ascending=False
        )
        print("\nAverage correlation with other stocks (highest 5, lowest 5):")
        print(average.head(5).round(2).to_string())
        print(average.tail(5).round(2).to_string())
        logger.info("Wrote correlation matrix to %s", settings.correlation_matrix_path)
    except Exception:
        logger.exception("Correlation analysis failed")
        raise
    finally:
        spark.stop()
