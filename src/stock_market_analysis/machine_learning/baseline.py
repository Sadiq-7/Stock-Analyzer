"""The original time-split logistic-regression and random-forest baseline."""

import logging

import pandas as pd

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.runtime import create_spark

logger = logging.getLogger(__name__)


def run_baseline_model(settings: Settings | None = None) -> None:
    """Train and evaluate the existing next-20-trading-day direction models."""
    settings = settings or get_settings()
    spark = create_spark("ML")
    train = test = None
    prediction_exports = []
    metric_rows = []
    importance_rows = []
    try:
        from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
        from pyspark.ml.evaluation import (
            BinaryClassificationEvaluator,
            MulticlassClassificationEvaluator,
        )
        from pyspark.ml.feature import VectorAssembler
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        df = (
            spark.read.parquet(str(settings.clean_parquet_path))
            .select("Stock", "Date", "AdjClose", "AdjVolume", "ret")
        )
        window = Window.partitionBy("Stock").orderBy("Date")
        window20 = window.rowsBetween(-19, 0)
        window50 = window.rowsBetween(-49, 0)
        df = (
            df.withColumn("sma20", F.avg("AdjClose").over(window20))
            .withColumn("sma50", F.avg("AdjClose").over(window50))
            .withColumn("avgvol20", F.avg("AdjVolume").over(window20))
            .withColumn("rn", F.row_number().over(window))
            .withColumn("f_ret1", F.col("ret"))
            .withColumn(
                "f_ret5",
                F.col("AdjClose") / F.lag("AdjClose", 5).over(window) - 1,
            )
            .withColumn(
                "f_ret20",
                F.col("AdjClose") / F.lag("AdjClose", 20).over(window) - 1,
            )
            .withColumn(
                "f_px_vs_sma20", F.col("AdjClose") / F.col("sma20") - 1
            )
            .withColumn(
                "f_sma20_vs_sma50", F.col("sma20") / F.col("sma50") - 1
            )
            .withColumn("f_vol20", F.stddev("ret").over(window20))
            .withColumn(
                "f_volume_ratio",
                F.try_divide(F.col("AdjVolume"), F.col("avgvol20")),
            )
            .withColumn(
                "fwd20",
                F.lead("AdjClose", 20).over(window) / F.col("AdjClose") - 1,
            )
            .withColumn("label", (F.col("fwd20") > 0).cast("double"))
        )
        features = [
            "f_ret1",
            "f_ret5",
            "f_ret20",
            "f_px_vs_sma20",
            "f_sma20_vs_sma50",
            "f_vol20",
            "f_volume_ratio",
        ]
        data = df.filter(F.col("rn") >= 51).dropna(subset=features + ["label"])

        train = data.filter(F.col("Date") < F.lit("2017-01-01").cast("date")).cache()
        test = data.filter(F.col("Date") >= F.lit("2017-02-01").cast("date")).cache()
        n_train, n_test = train.count(), test.count()
        if n_test == 0:
            raise ValueError("The test split is empty; check the input date coverage.")
        positive_rate = test.filter("label = 1").count() / n_test
        print(f"Train rows: {n_train} | Test rows: {n_test}")
        print(
            f"Test set: {positive_rate * 100:.1f}% of rows are 'up' -> "
            f"majority-class baseline accuracy = "
            f"{max(positive_rate, 1 - positive_rate) * 100:.1f}%"
        )

        assembler = VectorAssembler(
            inputCols=features, outputCol="features", handleInvalid="skip"
        )
        train_vector = assembler.transform(train)
        test_vector = assembler.transform(test)
        auc_evaluator = BinaryClassificationEvaluator(
            labelCol="label", metricName="areaUnderROC"
        )
        accuracy_evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="accuracy",
        )
        models = {
            "Logistic Regression": LogisticRegression(
                labelCol="label", featuresCol="features", maxIter=50
            ),
            "Random Forest": RandomForestClassifier(
                labelCol="label",
                featuresCol="features",
                numTrees=100,
                maxDepth=6,
                seed=42,
            ),
        }
        for name, algorithm in models.items():
            model = algorithm.fit(train_vector)
            predictions = model.transform(test_vector)
            auc = auc_evaluator.evaluate(predictions)
            accuracy = accuracy_evaluator.evaluate(predictions)
            print(
                f"\n{name}: AUC = {auc:.3f} | "
                f"accuracy = {accuracy * 100:.1f}%"
            )
            exported_predictions = (
                predictions.select(
                    "Stock",
                    "Date",
                    F.col("label").cast("int").alias("actual"),
                    F.col("prediction").cast("int").alias("prediction"),
                    vector_to_array("probability")[1].alias("score"),
                )
                .toPandas()
                .rename(columns={"actual": "label"})
            )
            exported_predictions["model"] = name
            prediction_exports.append(exported_predictions)
            metric_rows.append(
                {
                    "model": name,
                    "auc": auc,
                    "accuracy": accuracy,
                    "test_rows": len(exported_predictions),
                    "test_up_pct": positive_rate * 100,
                    "majority_baseline_accuracy": max(
                        positive_rate, 1 - positive_rate
                    ),
                }
            )
            if name == "Random Forest":
                importance = sorted(
                    zip(features, model.featureImportances.toArray()),
                    key=lambda item: -item[1],
                )
                print("Feature importance:")
                for feature, value in importance:
                    print(f"  {feature:18s} {value:.3f}")
                    importance_rows.append(
                        {"feature": feature, "importance": float(value)}
                    )

        settings.ml_predictions_path.parent.mkdir(parents=True, exist_ok=True)
        settings.ml_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        settings.feature_importance_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(prediction_exports, ignore_index=True).to_csv(
            settings.ml_predictions_path, index=False
        )
        pd.DataFrame(metric_rows).to_csv(settings.ml_metrics_path, index=False)
        pd.DataFrame(importance_rows).to_csv(
            settings.feature_importance_path, index=False
        )
        logger.info(
            "Saved model predictions, metrics, and feature importance under %s",
            settings.results_dir,
        )
    except Exception:
        logger.exception("Machine-learning baseline failed")
        raise
    finally:
        if train is not None:
            train.unpersist()
        if test is not None:
            test.unpersist()
        spark.stop()
