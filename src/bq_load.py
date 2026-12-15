"""
bq_load.py - Phase 3 (T6) load all Gold and Benchmark summary tables from GCS Parquet to BigQuery.

Verifies row counts in BigQuery match the Parquet source counts.

Usage on Dataproc:
  bq mk --dataset --location=us-central1 example-project:hmda_audit || true
  gcloud dataproc jobs submit pyspark src/bq_load.py --cluster=hmda-cluster --region=us-central1 \
    --py-files=src/disparity_lib.py,src/phase2_lib.py -- --mode full
"""
import disparity_lib as L
import phase2_lib as P

GOLD_TABLES = [
    "disparity_descriptive",
    "adjusted_results",
    "adjusted_model_fit",
    "adjusted_lender_comparison",
    "top_lenders",
    "sensitivity_disparity",
    "sensitivity_disparity_detail_descriptive",
    "sensitivity_disparity_detail_adjusted",
    "sensitivity_disparity_model_fit",
    "feature_leakage_screen",
    "feature_spec",
    "model_tuning",
    "model_metrics",
    "feature_importance",
    "fairness_scorecard_baseline",
    "fairness_summary_baseline",
    "reweighing_weights",
    "model_metrics_mitigated",
    "threshold_study",
    "threshold_study_overall",
    "group_thresholds",
    "fairness_scorecard_mitigated",
    "mitigation_comparison",
    "sensitivity_models",
    "proxy_check",
    "scaling_results",
]

AUDIT_TABLES = [
    "filter_log",
    "missingness_report",
    "reconciliation",
    "variant_counts",
    "duplicates",
    "null_rates",
]

BENCH_TABLES = [
    "etl_timings",
    "analysis_timings",
    "model_timings",
]


def parse_args():
    ap = P.base_args("Phase 3 BigQuery loader")
    ap.add_argument("--bq-dataset", default="hmda_audit", help="target BigQuery dataset")
    return ap.parse_args()


def load_one(spark, src_path: str, bq_table: str, temp_bucket: str):
    try:
        df = spark.read.parquet(src_path)
        n_src = df.count()
    except Exception as e:  # noqa: BLE001
        print(f"[skip] {src_path}: {e}")
        return None
    (df.write.format("bigquery")
       .option("table", bq_table)
       .option("temporaryGcsBucket", temp_bucket)
       .mode("overwrite")
       .save())
    n_bq = spark.read.format("bigquery").option("table", bq_table).load().count()
    status = "PASS" if n_src == n_bq else "MISMATCH"
    print(f"[{status}] {bq_table}: parquet={n_src:,} bq={n_bq:,}")
    return {"table": bq_table, "parquet_rows": n_src, "bq_rows": n_bq, "status": status}


def main():
    args = parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("phase3_bq_load")
    temp_bucket = L.BUCKET.replace("gs://", "")
    ds = f"{L.PROJECT_ID}.{args.bq_dataset}"

    results = []
    for t in GOLD_TABLES:
        r = load_one(spark, f"{paths.gold}/{t}", f"{ds}.{t}", temp_bucket)
        if r:
            results.append(r)

    for t in AUDIT_TABLES:
        r = load_one(spark, f"{paths.gold}/audit/{t}", f"{ds}.audit_{t}", temp_bucket)
        if r:
            results.append(r)

    for t in BENCH_TABLES:
        r = load_one(spark, f"{paths.bench}/{t}", f"{ds}.{t}", temp_bucket)
        if r:
            results.append(r)

    if results:
        P.save_table(P.rows_to_df(spark, results), paths.gold, "bq_load_verification", csv=True)
    spark.stop()


if __name__ == "__main__":
    main()
