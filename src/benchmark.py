"""
benchmark.py - Phase 3 (T2, T3, T4) scaling and performance tuning harness.

Reads Silver, applies Phase 2's saved feature_pipeline, fits LogisticRegression with Phase 2's
best_params.json, evaluates AUC on 2025, and times every stage (read, features, train, evaluate)
with explicit Spark actions so lazy evaluation never hides cost.

Each run writes one JSON record to benchmarks/scaling_runs/<run_id>.json and consolidates all
records into benchmarks/scaling_results + gold/scaling_results (+ CSV).

Examples:
  # Scale-up on 2 workers:
  gcloud dataproc jobs submit pyspark src/benchmark.py --cluster=hmda-cluster --region=us-central1 \
    --py-files=src/disparity_lib.py,src/phase2_lib.py -- --mode full --workers 2 --rows 1000000 --run-label scaleup_1m --repeat 1

  # Tuning test (e.g. shuffle partitions + cache + column pruning):
  gcloud dataproc jobs submit pyspark src/benchmark.py --cluster=hmda-cluster --region=us-central1 \
    --py-files=src/disparity_lib.py,src/phase2_lib.py -- --mode full --workers 2 --rows 1000000 \
    --shuffle-partitions 50 --cache-features --prune-columns --run-label tune_sp50_cache_prune
"""
import json
from datetime import datetime, timezone

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

import phase2_lib as P

FULL_SILVER_ROWS = 15782095


def parse_args():
    ap = P.base_args("Phase 3 scaling and tuning benchmark")
    ap.add_argument("--rows", type=int, default=0,
                    help="target row count (0 = full dataset; e.g. 100000, 1000000, 10000000)")
    ap.add_argument("--fraction", type=float, default=0.0,
                    help="optional sampling fraction (overrides --rows if > 0)")
    ap.add_argument("--workers", type=int, default=2, help="cluster worker count (for logging)")
    ap.add_argument("--repeat", type=int, default=1, help="repeat index (1, 2, 3)")
    ap.add_argument("--shuffle-partitions", type=int, default=200, help="spark.sql.shuffle.partitions")
    ap.add_argument("--repartition-year", action="store_true", help="repartition by source_year after read")
    ap.add_argument("--cache-features", action="store_true", help="cache feature DataFrames before train/eval")
    ap.add_argument("--prune-columns", action="store_true", help="read only columns needed by feature_pipeline")
    ap.add_argument("--consolidate-only", action="store_true",
                    help="only consolidate benchmarks/scaling_runs/*.json -> gold/scaling_results")
    return ap.parse_args()


def consolidate(spark, paths):
    """Read all JSON records in benchmarks/scaling_runs/ and write gold/scaling_results + benchmarks/."""
    runs_dir = f"{paths.bench}/scaling_runs"
    df_txt = spark.read.text(f"{runs_dir}/*.json", wholetext=True)
    rows = [json.loads(r.value) for r in df_txt.collect()]
    if not rows:
        print("[warn] no scaling run records found")
        return
    out = P.rows_to_df(spark, rows).orderBy("run_label", "workers", "target_rows", "repeat")
    P.save_table(out, paths.bench, "scaling_results", csv=True)
    P.save_table(out, paths.gold, "scaling_results", csv=True)


def main():
    args = parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("phase3_benchmark")
    spark.conf.set("spark.sql.shuffle.partitions", str(args.shuffle_partitions))

    if args.consolidate_only:
        consolidate(spark, paths)
        spark.stop()
        return

    best = json.loads(P.read_text(spark, f"{paths.models}/best_params.json"))
    fspec = json.loads(P.read_text(spark, f"{paths.models}/feature_spec.json"))
    fmodel = PipelineModel.load(f"{paths.models}/feature_pipeline")

    needed_cols = sorted(set(fspec["numeric"] + fspec["categorical"] + ["source_year", "label", "row_id"]))
    input_path = paths.main_input(smoke)

    # 1. Read + subset (proportional sample preserves 2022-2024 train vs 2025 test split)
    with P.Timer() as t_read:
        if args.prune_columns:
            df = spark.read.parquet(input_path).select(*needed_cols)
            df = df.withColumn("source_year", F.col("source_year").cast("int")) \
                   .withColumn("label", F.col("label").cast("int"))
        else:
            df = P.load_silver(spark, input_path)

        frac = args.fraction
        if frac <= 0 and args.rows > 0:
            base_n = 29915 if smoke else FULL_SILVER_ROWS
            frac = min(1.0, float(args.rows) / float(base_n))
        if 0 < frac < 1.0:
            df = df.sample(withReplacement=False, fraction=frac, seed=P.SEED)
        if args.repartition_year:
            df = df.repartition("source_year")
        n_total = df.count()

    # 2. Feature transformation
    with P.Timer() as t_feat:
        feat_df = fmodel.transform(df).select("source_year", "label", "features_lr")
        train_feat = feat_df.filter(F.col("source_year").isin(*P.TRAIN_YEARS))
        test_feat = feat_df.filter(F.col("source_year") == P.TEST_YEAR)
        if args.cache_features:
            train_feat = train_feat.cache()
            test_feat = test_feat.cache()
        n_train = train_feat.count()
        n_test = test_feat.count()

    # 3. Train LogisticRegression with Phase 2 best params
    with P.Timer() as t_train:
        lr = P.make_lr(best["lr"])
        lr_model = lr.fit(train_feat)

    # 4. Evaluate on 2025 test slice
    with P.Timer() as t_eval:
        scored = P.add_score(lr_model.transform(test_feat))
        m = P.overall_metrics(scored)

    if args.cache_features:
        train_feat.unpersist()
        test_feat.unpersist()

    t_total = round(t_read.seconds + t_feat.seconds + t_train.seconds + t_eval.seconds, 2)
    info = P.cluster_info(spark)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = args.run_label or f"w{args.workers}_r{args.rows or 'full'}"
    run_id = f"{label}_w{args.workers}_n{n_total}_rep{args.repeat}_{ts}"

    record = {
        "run_id": run_id,
        "run_label": label,
        "mode": args.mode,
        "workers": int(args.workers),
        "repeat": int(args.repeat),
        "target_rows": int(args.rows),
        "n_total": int(n_total),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "t_read_s": float(t_read.seconds),
        "t_features_s": float(t_feat.seconds),
        "t_train_s": float(t_train.seconds),
        "t_eval_s": float(t_eval.seconds),
        "t_total_s": float(t_total),
        "auc": float(m["auc"]),
        "pr_auc": float(m["pr_auc"]),
        "accuracy": float(m["accuracy"]),
        "shuffle_partitions": int(args.shuffle_partitions),
        "repartition_year": str(args.repartition_year),
        "cache_features": str(args.cache_features),
        "prune_columns": str(args.prune_columns),
        "executor_instances": str(info["executor_instances"]),
        "executor_cores": str(info["executor_cores"]),
        "default_parallelism": int(info["default_parallelism"]),
        "timestamp_utc": ts,
    }
    print("[benchmark]", json.dumps(record))
    P.write_text(spark, f"{paths.bench}/scaling_runs/{run_id}.json", json.dumps(record))
    consolidate(spark, paths)
    spark.stop()


if __name__ == "__main__":
    main()
