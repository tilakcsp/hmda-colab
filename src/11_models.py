"""
11_models.py - Phase 2 W3 + W4: baseline models and batch inference (plan notebook 05_models).

1. Small grid search on the tuning sample (1M sample in full mode): train 2022-2023, validate on 2024,
   pick by validation AUC. LR: regParam. GBT: maxDepth x maxIter. maxBins >= largest category count.
2. Refit the best LR and GBT on all training years 2022-2024 from gold/features
   (GBT can be trained on a fraction of the training rows with --gbt-frac; the report must say so).
3. Evaluate on the held-out 2025 year: AUC, PR-AUC, accuracy, F1 (approval), F1 (denial), plus a
   majority-class baseline (approve everyone), because about 86% of rows are approvals.
4. Batch inference on Dataproc: score 2025 and write gold/predictions (partitioned by model) with
   row_id, label, p_approve, prediction and the audit columns.
5. Save full PipelineModels (feature pipeline + model) to models/baseline_lr and models/baseline_gbt,
   the LR coefficients and feature definitions to models/lr_coefficients.json (Tilak's what-if service),
   feature importances to gold/feature_importance and timings to benchmarks/model_timings.

gcloud dataproc jobs submit pyspark src/11_models.py --cluster=hmda-cluster --region=us-central1 \
  --py-files=src/disparity_lib.py,src/phase2_lib.py,src/fairness_metrics.py -- --mode full --gbt-frac 0.25
"""
import json

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

import phase2_lib as P


def tune(spark, fmodel, paths, smoke, max_bins, run_label):
    df = P.load_silver(spark, paths.tune_input(smoke))
    feats = fmodel.transform(df).select("label", "source_year", "features_lr", "features_tree")
    tr = feats.filter(F.col("source_year").isin(P.TUNE_TRAIN_YEARS)).cache()
    va = feats.filter(F.col("source_year") == P.VALID_YEAR).cache()
    n_tr, n_va = tr.count(), va.count()
    rows, best = [], {}
    for name, grid, make in [("lr", P.LR_GRID, lambda p: P.make_lr(p)),
                             ("gbt", P.GBT_GRID, lambda p: P.make_gbt(p, max_bins))]:
        best_auc = -1.0
        for params in grid:
            with P.Timer() as t:
                m = make(params).fit(tr)
            met = P.overall_metrics(P.add_score(m.transform(va)))
            rows.append({"model": name, "params": json.dumps(params), "val_auc": met["auc"],
                         "val_f1": met["f1"], "val_f1_denial": met["f1_denial"], "n_train": n_tr,
                         "n_valid": n_va, "fit_seconds": t.seconds, "run_label": run_label})
            print(name, params, "val AUC", round(met["auc"], 4), f"{t.seconds}s")
            if met["auc"] > best_auc:
                best_auc, best[name] = met["auc"], params
    tr.unpersist(), va.unpersist()
    return best, rows


def lr_export(fmodel, lr_model, spec, feats_df) -> dict:
    """Everything a pure-Python scorer needs to reproduce P(approve) from raw Silver fields."""
    st = {s.__class__.__name__: s for s in fmodel.stages}
    imputer, indexer = st["ImputerModel"], st.get("StringIndexerModel")
    surrogate = imputer.surrogateDF.collect()[0].asDict()          # one aggregated row
    labels = {}
    if indexer is not None:
        for col, lab in zip(indexer.getInputCols(), indexer.labelsArray):
            labels[col[2:]] = list(lab)
    names = P.slot_names(feats_df, "features_lr")
    coefs = lr_model.coefficients.toArray().tolist()
    return {
        "description": "Logistic regression, label 1 = recorded approval. Demonstration only, not a lending tool.",
        "intercept": lr_model.intercept,
        "threshold": P.THRESHOLD,
        "numeric": spec["numeric"],
        "derived": spec["derived"],
        "imputed_order": [c[2:] for c in imputer.getInputCols()],   # exact slot order of the imputed block
        "categorical": spec["categorical"],
        "impute_median": {k: v for k, v in surrogate.items()},
        "category_levels": labels,
        "slot_order": "imputed numerics (numeric then derived), missing indicators (numeric), "
                      "one-hot categoricals (category_levels order, then one __unknown slot for unseen levels)",
        "slots": [{"slot": i, "name": n, "coef": c} for i, (n, c) in enumerate(zip(names, coefs))],
    }


def main():
    ap = P.base_args("Phase 2 models + batch inference")
    ap.add_argument("--gbt-frac", type=float, default=1.0, help="fraction of training rows for the final GBT")
    ap.add_argument("--skip-tuning", action="store_true", help="reuse models/best_params.json")
    args = ap.parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("11_models")
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    fmodel = PipelineModel.load(f"{paths.models}/feature_pipeline")
    spec = json.loads(P.read_text(spark, f"{paths.models}/feature_spec.json"))
    max_bins = P.max_categories(fmodel) + 1

    # 1. tuning
    if args.skip_tuning:
        best = json.loads(P.read_text(spark, f"{paths.models}/best_params.json"))
    else:
        best, tune_rows = tune(spark, fmodel, paths, smoke, max_bins, args.run_label)
        P.save_table(P.rows_to_df(spark, tune_rows), paths.gold, "model_tuning")
        P.write_text(spark, f"{paths.models}/best_params.json", P.dumps(best))
    print("best params:", best)

    # 2. final fits on 2022-2024
    feats = spark.read.parquet(f"{paths.gold}/features")
    train = feats.filter(F.col("source_year").isin(P.TRAIN_YEARS)).cache()
    test = feats.filter(F.col("source_year") == P.TEST_YEAR).cache()
    n_train, n_test = train.count(), test.count()
    gbt_train = train if args.gbt_frac >= 1.0 else train.sample(False, args.gbt_frac, P.SEED)
    n_gbt = gbt_train.count() if args.gbt_frac < 1.0 else n_train

    metric_rows, timing_rows, imp_rows = [], [], []
    audit = [c for c in P.AUDIT_COLS + ["state_code"] if c in test.columns]
    base = P.majority_baseline(test)
    metric_rows.append({"model": "majority_approve", "mitigation": "none", "split": f"test_{P.TEST_YEAR}",
                        "n_train": 0, **base})

    for name, est, tr, n_tr in [("baseline_lr", P.make_lr(best["lr"]), train, n_train),
                                ("baseline_gbt", P.make_gbt(best["gbt"], max_bins), gbt_train, n_gbt)]:
        with P.Timer() as t_fit:
            m = est.fit(tr)
        full = PipelineModel(stages=fmodel.stages + [m])          # raw Silver in, prediction out
        full.write().overwrite().save(f"{paths.models}/{name}")
        with P.Timer() as t_score:
            scored = P.add_score(m.transform(test))
            pred = scored.select("row_id", "source_year", "label", "p_approve", "prediction", *audit) \
                         .withColumn("model", F.lit(name))
            P.save_table(pred, paths.gold, "predictions", csv=False, partition_by="model")
        pred = spark.read.parquet(f"{paths.gold}/predictions").filter(F.col("model") == name)
        met = P.overall_metrics(pred)
        metric_rows.append({"model": name, "mitigation": "none", "split": f"test_{P.TEST_YEAR}",
                            "n_train": n_tr, "params": json.dumps(best[name.split('_')[1]]), **met})
        timing_rows.append({"step": f"fit_{name}", "rows": n_tr, "seconds": t_fit.seconds,
                            "mode": args.mode, "run_label": args.run_label})
        timing_rows.append({"step": f"score_write_{name}", "rows": n_test, "seconds": t_score.seconds,
                            "mode": args.mode, "run_label": args.run_label})
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in met.items()})

        vec = "features_lr" if name.endswith("lr") else "features_tree"
        names = P.slot_names(feats, vec)
        vals = m.coefficients.toArray() if name.endswith("lr") else m.featureImportances.toArray()
        kind = "coefficient" if name.endswith("lr") else "importance"
        imp_rows += [{"model": name, "kind": kind, "feature": n, "value": float(v), "abs_value": abs(float(v))}
                     for n, v in zip(names, vals)]
        if name == "baseline_lr":
            P.write_text(spark, f"{paths.models}/lr_coefficients.json", P.dumps(lr_export(fmodel, m, spec, feats)))

    P.save_table(P.rows_to_df(spark, metric_rows), paths.gold, "model_metrics")
    P.save_table(P.rows_to_df(spark, imp_rows), paths.gold, "feature_importance")
    info = P.cluster_info(spark)
    P.save_table(P.rows_to_df(spark, [{**r, **info} for r in timing_rows]), paths.bench, "model_timings")
    spark.read.parquet(f"{paths.gold}/model_metrics").select(
        "model", "n", "auc", "pr_auc", "accuracy", "f1", "f1_denial").show(truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
