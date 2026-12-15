"""
score_batch.py - Phase 3 (T5) batch inference and fairness monitoring pipeline.

Loads a saved self-contained PipelineModel (feature_pipeline + model) from GCS, scores an input
Silver batch, computes group-level fairness monitoring metrics via fairness_metrics.fairness_tables(),
flags groups whose gaps exceed the configured threshold or AIR < 0.80, and writes both predictions
and monitoring metrics to GCS and BigQuery.

Example (Dataproc 2.2 includes spark-bigquery-with-dependencies or pass --jars):
  gcloud dataproc jobs submit pyspark src/score_batch.py --cluster=hmda-cluster --region=us-central1 \
    --py-files=src/disparity_lib.py,src/phase2_lib.py,src/fairness_metrics.py \
    -- --mode full --year 2025 --model-name baseline_gbt --batch-id test_2025
"""
from datetime import datetime, timezone

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

import disparity_lib as L
import fairness_metrics as FM
import phase2_lib as P


def parse_args():
    ap = P.base_args("Phase 3 batch inference and fairness monitoring")
    ap.add_argument("--input-path", default=None, help="GCS/local Silver path (defaults to mode main_input)")
    ap.add_argument("--year", type=int, default=0, help="optional source_year filter (e.g. 2025)")
    ap.add_argument("--model-name", default="baseline_gbt", help="model folder under models/ (e.g. baseline_lr, baseline_gbt)")
    ap.add_argument("--model-path", default=None, help="explicit model path (overrides --model-name)")
    ap.add_argument("--batch-id", default="test_2025", help="batch identifier stored in outputs")
    ap.add_argument("--threshold", type=float, default=P.THRESHOLD, help="classification threshold")
    ap.add_argument("--gap-threshold", type=float, default=0.05, help="alert threshold for |false_denial_gap| or |dp_gap|")
    ap.add_argument("--air-threshold", type=float, default=L.AIR_SCREEN, help="alert threshold for AIR (< 0.80)")
    ap.add_argument("--bq-dataset", default="hmda_audit", help="BigQuery dataset")
    ap.add_argument("--output-table", default="batch_predictions", help="BigQuery predictions table name")
    ap.add_argument("--monitoring-table", default="monitoring_metrics", help="BigQuery monitoring table name")
    ap.add_argument("--skip-bq", action="store_true", help="skip BigQuery writes (write GCS/local only)")
    return ap.parse_args()


def write_bq(df, full_table: str, temp_bucket: str, mode="append"):
    (df.write.format("bigquery")
       .option("table", full_table)
       .option("temporaryGcsBucket", temp_bucket)
       .mode(mode)
       .save())
    print(f"[bq] wrote {full_table} (mode={mode})")


def main():
    args = parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("phase3_score_batch")

    input_path = args.input_path or paths.main_input(smoke)
    model_path = args.model_path or f"{paths.models}/{args.model_name}"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with P.Timer() as t_total:
        df = P.load_silver(spark, input_path)
        if args.year > 0:
            df = df.filter(F.col("source_year") == args.year)

        model = PipelineModel.load(model_path)
        scored = P.add_score(model.transform(df), threshold=args.threshold)

        preds = (scored.select(
            "row_id", "source_year", "state_code", "race_ethnicity", "derived_sex",
            "label", "p_approve", "prediction"
        ).withColumn("model", F.lit(args.model_name))
         .withColumn("batch_id", F.lit(args.batch_id))
         .withColumn("scored_at_utc", F.lit(ts)))

        # Group-level fairness monitoring using Phase 2's exact fairness_metrics module
        mon = FM.fairness_tables(preds, P.reference_groups())
        is_comp = (~F.col("is_reference")) & (F.col("size_flag") != "suppressed") & (~F.col("group").isin(*FM.NON_COMPARISON_GROUPS))
        flag_fd = F.abs(F.col("false_denial_gap")) > F.lit(args.gap_threshold)
        flag_dp = F.abs(F.col("dp_gap")) > F.lit(args.gap_threshold)
        flag_air = F.col("air") < F.lit(args.air_threshold)

        mon = (mon.withColumn("alert_flag", is_comp & (flag_fd | flag_dp | flag_air))
                  .withColumn("alert_reason",
                              F.when(~is_comp, F.lit("not_applicable"))
                               .when(flag_fd | flag_dp | flag_air,
                                     F.concat_ws(";",
                                                 F.when(flag_fd, F.lit("false_denial_gap")),
                                                 F.when(flag_dp, F.lit("dp_gap")),
                                                 F.when(flag_air, F.lit("air_below_screen"))))
                               .otherwise(F.lit("ok")))
                  .withColumn("gap_threshold", F.lit(float(args.gap_threshold)))
                  .withColumn("air_threshold", F.lit(float(args.air_threshold)))
                  .withColumn("model", F.lit(args.model_name))
                  .withColumn("batch_id", F.lit(args.batch_id))
                  .withColumn("scored_at_utc", F.lit(ts)))

        P.save_table(preds, paths.gold, f"batch_predictions_{args.batch_id}_{args.model_name}", csv=False)
        P.save_table(mon, paths.gold, f"monitoring_metrics_{args.batch_id}_{args.model_name}", csv=True)

        if not args.skip_bq:
            temp_bucket = L.BUCKET.replace("gs://", "")
            write_bq(preds, f"{L.PROJECT_ID}.{args.bq_dataset}.{args.output_table}", temp_bucket, mode="append")
            write_bq(mon, f"{L.PROJECT_ID}.{args.bq_dataset}.{args.monitoring_table}", temp_bucket, mode="append")

    print(f"[score_batch] batch={args.batch_id} model={args.model_name} total_s={t_total.seconds}")
    spark.stop()


if __name__ == "__main__":
    main()
