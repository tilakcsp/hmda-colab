"""
10_features.py - Phase 2 W2: gold feature pipeline (plan notebook 04_features).

Fits ONE Spark ML PipelineModel on the training years only (2022-2024, no test-year leakage):
  SQLTransformer (typed numerics, NA/Exempt indicators, explicit "Missing" category (Silver convention), derived features)
  -> Imputer (median) -> StringIndexer (handleInvalid=keep) -> OneHotEncoder
  -> VectorAssembler features_lr (one-hot, for logistic regression)
  -> VectorAssembler features_tree (indexed, for GBT)
Race, ethnicity, sex and age are audit columns only and are never in the feature vectors.

Outputs
  models/feature_pipeline/                 fitted PipelineModel (raw Silver row in, vectors out)
  gold/features                            row_id, source_year, label, features_lr, features_tree + audit cols
  gold/feature_spec                        one row per feature slot: vector, slot, name
  gold/feature_leakage_screen              not-reported share by recorded outcome per candidate feature;
                                           non-core features with a gap > 0.10 are dropped (logged)
  gold/feature_spec.json (models/)         spec used, skipped columns, category counts

gcloud dataproc jobs submit pyspark src/10_features.py --cluster=hmda-cluster --region=us-central1 \
  --py-files=src/disparity_lib.py,src/phase2_lib.py,src/fairness_metrics.py -- --mode full
"""
from pyspark.sql import functions as F

import phase2_lib as P


def main():
    ap = P.base_args("Phase 2 feature pipeline")
    ap.add_argument("--leak-gap", type=float, default=P.LEAK_MISSING_GAP,
                    help="drop a non-core feature if its not-reported share differs by more than this "
                         "between recorded approvals and denials (training years)")
    args = ap.parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("10_features")

    df = P.load_silver(spark, paths.main_input(smoke))
    train = df.filter(F.col("source_year").isin(P.TRAIN_YEARS))

    # Leakage screen on the training years: not-reported share by recorded outcome, per feature.
    screen_rows, drop = P.leakage_screen(train, df.columns, args.leak_gap)
    P.save_table(P.rows_to_df(spark, screen_rows), paths.gold, "feature_leakage_screen")
    for r in screen_rows:
        print(f"[screen] {r['feature']:38s} approved={r['not_reported_share_approved']:.3f} "
              f"denied={r['not_reported_share_denied']:.3f} flagged={r['flagged']} dropped={r['dropped']}")

    spec = P.feature_spec(df.columns, exclude=drop)
    print("numeric:", spec["numeric"], "\ncategorical:", spec["categorical"],
          "\nderived:", list(spec["derived"]), "\nskipped (not in Silver):", spec["skipped"],
          "\nexcluded by leakage screen:", spec["excluded_by_leakage_screen"])

    with P.Timer() as t_fit:
        fmodel = P.build_feature_pipeline(spec).fit(train)
    fmodel.write().overwrite().save(f"{paths.models}/feature_pipeline")

    keep = ["row_id", "source_year", "label"] + [c for c in P.AUDIT_COLS if c in df.columns] \
        + [c for c in ["state_code", "lei"] + P.PROXY_ONLY if c in df.columns]
    with P.Timer() as t_tx:
        feats = fmodel.transform(df).select(*keep, "features_lr", "features_tree")
        P.save_table(feats, paths.gold, "features", csv=False, partition_by="source_year")

    feats = spark.read.parquet(f"{paths.gold}/features")
    rows = [{"vector": v, "slot": i, "name": n}
            for v in ("features_lr", "features_tree") for i, n in enumerate(P.slot_names(feats, v))]
    P.save_table(P.rows_to_df(spark, rows), paths.gold, "feature_spec")

    counts = feats.groupBy("source_year").agg(F.count(F.lit(1)).alias("n"),
                                              F.avg("label").alias("approval_rate")).orderBy("source_year")
    counts.show()
    meta = {**spec, "max_categories": P.max_categories(fmodel),
            "n_slots_lr": len(P.slot_names(feats, "features_lr")),
            "n_slots_tree": len(P.slot_names(feats, "features_tree")),
            "fit_seconds": t_fit.seconds, "transform_write_seconds": t_tx.seconds,
            "train_years": P.TRAIN_YEARS, "test_year": P.TEST_YEAR, "mode": args.mode,
            "run_label": args.run_label, **P.cluster_info(spark)}
    P.write_text(spark, f"{paths.models}/feature_spec.json", P.dumps(meta))
    print(P.dumps(meta))
    spark.stop()


if __name__ == "__main__":
    main()
