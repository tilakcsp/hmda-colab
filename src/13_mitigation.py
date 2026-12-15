"""
13_mitigation.py - Phase 2 W6: mitigation experiments.

1. Reweighing: weight(g, y) = P(g) P(y) / P(g, y) on the 2022-2024 training rows, g = race_ethnicity.
   Retrain LR and GBT with weightCol (same best params, same data, same seed), re-score 2025, re-audit.
   Models: models/reweighed_lr, models/reweighed_gbt. Predictions appended to gold/predictions.
2. Threshold study: thresholds 0.10 to 0.90 (step 0.05) for every model; per group TPR, FNR, precision,
   selection rate and gaps -> gold/threshold_study. Computed from a score histogram (one pass).
3. Threshold options, analysis only:
   a) one global threshold that minimises the worst race/ethnicity false-denial gap while keeping overall
      accuracy within 1 point of the 0.5 threshold and denial-class F1 at >= 90% of its 0.5 value;
   b) group-specific thresholds that match each group's TPR to the NH White TPR at 0.5.
   Group-specific thresholds use a protected attribute at decision time. They are a sensitivity analysis,
   not a recommendation: real lending would need governance and legal review.
4. Scorecard: baseline vs reweighing vs threshold options, with AUC, F1, accuracy and the worst
   demographic parity, equal opportunity and false-denial gaps -> gold/mitigation_comparison.
   Fairness may not improve, and accuracy may drop: the table reports both, whatever they are.
"""
import json

from pyspark.ml import PipelineModel
from pyspark.sql import Window, functions as F

import fairness_metrics as FM
import phase2_lib as P

SWEEP = [round(0.10 + 0.05 * i, 2) for i in range(17)]          # 0.10 .. 0.90
FINE = [round(0.01 * i, 2) for i in range(1, 100)]               # 0.01 .. 0.99


def fairness_from_counts(conf, refs_dim, ref_group, key_cols):
    return (FM.compare_to_reference(FM.add_rates(conf), refs_dim, ref_group, key_cols)
              .withColumn("dimension", F.lit(refs_dim)).withColumn("reference_group", F.lit(ref_group))
              .withColumnRenamed(refs_dim, "group"))


def overall_from_table(table, key_cols):
    """Overall accuracy / F1 from the race_ethnicity rows (its groups partition every row)."""
    t = table.filter(F.col("dimension") == "race_ethnicity").groupBy(*key_cols).agg(
        *[F.sum(c).alias(c) for c in ("n", "tp", "fp", "tn", "fn")])
    prec = F.col("tp") / (F.col("tp") + F.col("fp"))
    rec = F.col("tp") / (F.col("tp") + F.col("fn"))
    prec0 = F.col("tn") / (F.col("tn") + F.col("fn"))
    rec0 = F.col("tn") / (F.col("tn") + F.col("fp"))
    return (t.withColumn("accuracy", (F.col("tp") + F.col("tn")) / F.col("n"))
             .withColumn("f1", 2 * prec * rec / (prec + rec))
             .withColumn("f1_denial", 2 * prec0 * rec0 / (prec0 + rec0)))


def main():
    ap = P.base_args("Phase 2 mitigation")
    ap.add_argument("--gbt-frac", type=float, default=1.0)
    ap.add_argument("--skip-retrain", action="store_true", help="reuse reweighed models already in gold/predictions")
    args = ap.parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("13_mitigation")
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    refs = P.reference_groups()
    gold = paths.gold

    # ---------------- 1. reweighing ----------------
    metric_rows = []
    if not args.skip_retrain:
        fmodel = PipelineModel.load(f"{paths.models}/feature_pipeline")
        best = json.loads(P.read_text(spark, f"{paths.models}/best_params.json"))
        max_bins = P.max_categories(fmodel) + 1
        feats = spark.read.parquet(f"{gold}/features")
        train = feats.filter(F.col("source_year").isin(P.TRAIN_YEARS))
        test = feats.filter(F.col("source_year") == P.TEST_YEAR).cache()
        weights = P.reweighing_weights(train)
        P.save_table(weights, gold, "reweighing_weights")
        weights = spark.read.parquet(f"{gold}/reweighing_weights")
        train_w = P.apply_weights(train, weights).cache()
        n_train = train_w.count()
        gbt_train = train_w if args.gbt_frac >= 1.0 else train_w.sample(False, args.gbt_frac, P.SEED)
        n_gbt = n_train if args.gbt_frac >= 1.0 else gbt_train.count()
        audit = [c for c in P.AUDIT_COLS + ["state_code"] if c in test.columns]
        for name, est, tr in [("reweighed_lr", P.make_lr(best["lr"], "weight"), train_w),
                              ("reweighed_gbt", P.make_gbt(best["gbt"], max_bins, "weight"), gbt_train)]:
            with P.Timer() as t:
                m = est.fit(tr)
            PipelineModel(stages=fmodel.stages + [m]).write().overwrite().save(f"{paths.models}/{name}")
            pred = P.add_score(m.transform(test)).select(
                "row_id", "source_year", "label", "p_approve", "prediction", *audit).withColumn("model", F.lit(name))
            P.save_table(pred, gold, "predictions", csv=False, partition_by="model")
            met = P.overall_metrics(spark.read.parquet(f"{gold}/predictions").filter(F.col("model") == name))
            metric_rows.append({"model": name, "mitigation": "reweighing", "split": f"test_{P.TEST_YEAR}",
                                "n_train": n_train if name.endswith("lr") else n_gbt,
                                "fit_seconds": t.seconds, **met})
            print(name, round(met["auc"], 4), f"{t.seconds}s")
        P.save_table(P.rows_to_df(spark, metric_rows), gold, "model_metrics_mitigated")

    preds = spark.read.parquet(f"{gold}/predictions").filter(F.col("source_year") == P.TEST_YEAR)
    auc = {r["model"]: r["auc"] for r in
           spark.read.parquet(f"{gold}/model_metrics").select("model", "auc").collect()}
    auc.update({r["model"]: r["auc"] for r in
                spark.read.parquet(f"{gold}/model_metrics_mitigated").select("model", "auc").collect()})

    # ---------------- 2. threshold sweep from one score histogram ----------------
    hist = FM.score_histogram(preds, ["model", "race_ethnicity", "derived_sex"]).cache()
    hist.count()

    def table_at(thresholds, key="model"):
        parts = []
        for dim, ref in refs.items():
            h = hist.groupBy(key, dim, "bin", "label").agg(F.sum("cnt").alias("cnt"))
            conf = FM.confusion_at_thresholds(h, [key, dim], thresholds)
            parts.append(fairness_from_counts(conf, dim, ref, [key, "threshold"]))
        return parts[0].unionByName(parts[1])

    sweep = table_at(SWEEP)
    P.save_table(sweep, gold, "threshold_study")
    sweep = spark.read.parquet(f"{gold}/threshold_study")
    P.save_table(overall_from_table(sweep, ["model", "threshold"]), gold, "threshold_study_overall")

    # ---------------- 3a. single global threshold ----------------
    fine = table_at(FINE).cache()
    fine_overall = overall_from_table(fine, ["model", "threshold"])
    fine_sum = FM.summarize_gaps(fine.filter(F.col("dimension") == "race_ethnicity"), ["model", "threshold"])
    acc05 = fine_overall.filter(F.col("threshold") == 0.5).select(
        "model", F.col("accuracy").alias("acc05"), F.col("f1_denial").alias("f1d05"))
    # accuracy within 1 point of t = 0.5 AND denial-class F1 at least 90% of its t = 0.5 value, so the
    # search cannot "win" by approving everyone (all gaps 0 but the model no longer identifies denials)
    cand = (fine_sum.join(fine_overall, ["model", "threshold"]).join(acc05, "model")
                    .filter((F.col("accuracy") >= F.col("acc05") - 0.01)
                            & (F.coalesce(F.col("f1_denial"), F.lit(0.0)) >= 0.9 * F.coalesce(F.col("f1d05"), F.lit(0.0)))))
    w = Window.partitionBy("model").orderBy(F.col("max_abs_false_denial_gap").asc(), F.abs(F.col("threshold") - 0.5))
    global_t = {r["model"]: r["threshold"] for r in
                cand.withColumn("r", F.row_number().over(w)).filter("r = 1").select("model", "threshold").collect()}
    print("global thresholds:", global_t)

    # ---------------- 3b. group-specific thresholds (analysis only) ----------------
    race = fine.filter(F.col("dimension") == "race_ethnicity")
    ref_tpr = race.filter((F.col("is_reference")) & (F.col("threshold") == 0.5)).select("model", F.col("tpr").alias("target"))
    w2 = Window.partitionBy("model", "group").orderBy(F.abs(F.col("tpr") - F.col("target")), F.abs(F.col("threshold") - 0.5))
    grp_t = (race.join(ref_tpr, "model").withColumn("r", F.row_number().over(w2)).filter("r = 1")
                 .select("model", F.col("group").alias("race_ethnicity"), F.col("threshold").alias("group_threshold"),
                         F.col("tpr").alias("tpr_at_threshold"), "target"))
    P.save_table(grp_t, gold, "group_thresholds")
    grp_t = spark.read.parquet(f"{gold}/group_thresholds")

    # ---------------- 4. scorecard ----------------
    variants = []    # (label for 'method', DataFrame with model + prediction)
    p = preds.withColumn("method", F.lit("threshold_0.5"))
    variants.append(p)
    gt = spark.createDataFrame([(k, float(v)) for k, v in global_t.items()], ["model", "global_threshold"])
    variants.append(preds.join(F.broadcast(gt), "model")
                         .withColumn("prediction", (F.col("p_approve") >= F.col("global_threshold")).cast("int"))
                         .withColumn("method", F.lit("global_threshold")).drop("global_threshold"))
    variants.append(preds.join(F.broadcast(grp_t.select("model", "race_ethnicity", "group_threshold")),
                               ["model", "race_ethnicity"], "left")
                         .withColumn("prediction", (F.col("p_approve") >= F.coalesce("group_threshold", F.lit(0.5))).cast("int"))
                         .withColumn("method", F.lit("group_thresholds_analysis_only")).drop("group_threshold"))
    allp = variants[0].unionByName(variants[1]).unionByName(variants[2])
    table = FM.fairness_tables(allp, refs, key_cols=["model", "method"])
    P.save_table(table, gold, "fairness_scorecard_mitigated")
    table = spark.read.parquet(f"{gold}/fairness_scorecard_mitigated")

    overall = overall_from_table(table, ["model", "method"])
    summ = FM.summarize_gaps(table, ["model", "method"])
    wide = overall
    for dim, prefix in [("race_ethnicity", "race"), ("derived_sex", "sex")]:
        s = summ.filter(F.col("dimension") == dim).drop("dimension")
        wide = wide.join(s.select("model", "method", *[F.col(c).alias(f"{prefix}_{c}") for c in s.columns
                                                         if c not in ("model", "method")]), ["model", "method"], "left")
    black = table.filter((F.col("dimension") == "race_ethnicity") & (F.col("group") == "NH Black")).select(
        "model", "method", F.col("dp_gap").alias("nh_black_dp_gap"), F.col("eo_gap").alias("nh_black_eo_gap"),
        F.col("false_denial_gap").alias("nh_black_false_denial_gap"), F.col("air").alias("nh_black_air"))
    auc_df = spark.createDataFrame([(k, float(v)) for k, v in auc.items()], ["model", "auc"])
    thr = spark.createDataFrame([(k, float(v)) for k, v in global_t.items()], ["model", "global_threshold_value"])
    wide = (wide.join(black, ["model", "method"], "left").join(auc_df, "model", "left").join(thr, "model", "left")
                .withColumn("mitigation", F.concat_ws(" + ", F.when(F.col("model").startswith("reweighed"), "reweighing")
                                                      .otherwise("none"), F.col("method")))
                .withColumn("note", F.when(F.col("method") == "group_thresholds_analysis_only",
                                           "uses protected attribute at decision time; analysis only")))
    P.save_table(wide, gold, "mitigation_comparison")
    spark.read.parquet(f"{gold}/mitigation_comparison").select(
        "model", "method", "auc", "f1", "f1_denial", "accuracy", "race_max_abs_dp_gap", "race_max_abs_eo_gap",
        "race_max_abs_false_denial_gap", "nh_black_false_denial_gap").orderBy("model", "method").show(truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
