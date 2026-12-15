
import argparse
from pyspark.sql import functions as F
import phase2_lib as P
import disparity_lib as L

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["count", "slice", "export", "warehouse"])
parser.add_argument("--slice-rows", type=int, default=100000)
parser.add_argument("--bq-dataset", default="")
parser.add_argument("--temp-bucket", default="")
args = parser.parse_args()
spark = P.spark_session("hmda_notebook_" + args.action)
paths = P.Paths()
root = paths.base

if args.action == "count":
    count = spark.read.parquet(paths.silver).count()
    P.write_text(spark, f"{root}/notebook_exports/silver_count.txt", str(count))
elif args.action == "slice":
    test = (spark.read.parquet(paths.silver)
            .filter(F.col("source_year") == 2025))
    subset = test.orderBy(F.xxhash64("row_id", F.lit(42)), "row_id").limit(args.slice_rows)
    (subset.write.mode("overwrite").parquet(f"{root}/notebook_inputs/test_slice"))

elif args.action == "export":
    tables = {
        "audit_filter_log": "audit/filter_log",
        "audit_reconciliation": "audit/reconciliation",
        "audit_variant_counts": "audit/variant_counts",
        **{name: name for name in (
            "disparity_descriptive", "adjusted_results", "adjusted_model_fit",
            "adjusted_lender_comparison", "sensitivity_disparity",
            "sensitivity_disparity_detail_adjusted", "sensitivity_disparity_model_fit",
            "feature_leakage_screen", "model_metrics", "model_metrics_mitigated",
            "fairness_scorecard_baseline", "fairness_summary_baseline", "threshold_study",
            "threshold_study_overall", "mitigation_comparison", "sensitivity_models",
            "proxy_check", "feature_importance", "scaling_results",
            "monitoring_metrics_test_2025_baseline_gbt", "monitoring_metrics_test_slice_baseline_gbt",
        )},
    }
    for name, source in tables.items():
        (spark.read.parquet(f"{paths.gold}/{source}").coalesce(1)
         .write.mode("overwrite").option("header", True).option("escape", '"')
         .csv(f"{root}/notebook_exports/{name}"))

else:
    for prefix, table in (("batch_predictions", "batch_predictions"),
                          ("monitoring_metrics", "monitoring_metrics")):
        full = spark.read.parquet(f"{paths.gold}/{prefix}_test_2025_baseline_gbt")
        subset = spark.read.parquet(f"{paths.gold}/{prefix}_test_slice_baseline_gbt")
        data = full.unionByName(subset)
        target = f"{L.PROJECT_ID}.{args.bq_dataset}.{table}"
        expected = data.count()
        (data.write.format("bigquery").option("table", target)
         .option("temporaryGcsBucket", args.temp_bucket).mode("overwrite").save())
        actual = spark.read.format("bigquery").option("table", target).load().count()
        assert actual == expected, (target, expected, actual)
        print(f"{target}: verified {actual:,} rows")
spark.stop()
