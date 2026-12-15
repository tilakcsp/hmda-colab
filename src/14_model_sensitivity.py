"""
14_model_sensitivity.py - Phase 2 W7: model sensitivity, ablation and proxy check.

1. Cohort variants (Phase 1): A = DTI reported, B = race known, C = top 1% income / loan trimmed.
   For each variant, refit the feature pipeline + LR (best params) on 2022-2024 of that variant, baseline and
   reweighed, score 2025, audit. GBT too with --with-gbt (on --gbt-frac of the rows).
2. Ablation on the main data: without geography features (state + tract fields), LR and GBT.
3. "full" rows are read from the saved predictions, so all specs sit in one table.
   -> gold/sensitivity_models (one row per spec x model x mitigation, AUC, F1 and worst gaps)
4. Proxy check: how well do the model's own features, or geography alone, predict group membership
   (each comparison group vs NH White)? AUC near 0.5 = little group information; high AUC = proxy risk.
   Also with tract_minority_population_percent added, which is kept out of the model features.
   -> gold/proxy_check
Feature importances and LR coefficients are already in gold/feature_importance (11_models.py).
"""
import json

from pyspark.ml import Pipeline
from pyspark.sql import functions as F

import fairness_metrics as FM
import phase2_lib as P


def summarize(spark, pred, refs, tag: dict):
    met = P.overall_metrics(pred)
    table = FM.fairness_tables(pred, refs)
    summ = {r["dimension"]: r.asDict() for r in FM.summarize_gaps(table).collect()}      # 2 rows
    black = table.filter((F.col("dimension") == "race_ethnicity") & (F.col("group") == "NH Black")) \
                 .select("dp_gap", "eo_gap", "false_denial_gap").collect()
    row = {**tag, "n_test": met["n"], "auc": met["auc"], "f1": met["f1"], "f1_denial": met["f1_denial"],
           "accuracy": met["accuracy"]}
    for dim, pre in [("race_ethnicity", "race"), ("derived_sex", "sex")]:
        s = summ.get(dim, {})
        for k in ("max_abs_dp_gap", "max_abs_eo_gap", "max_abs_false_denial_gap", "min_air"):
            row[f"{pre}_{k}"] = s.get(k)
    if black:
        row.update({"nh_black_dp_gap": black[0]["dp_gap"], "nh_black_eo_gap": black[0]["eo_gap"],
                    "nh_black_false_denial_gap": black[0]["false_denial_gap"]})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return row


def fit_and_score(spark, df, spec, best, max_bins_hint, which, reweigh, gbt_frac, audit):
    train = df.filter(F.col("source_year").isin(P.TRAIN_YEARS))
    test = df.filter(F.col("source_year") == P.TEST_YEAR)
    if reweigh:
        train = P.apply_weights(train, P.reweighing_weights(train))
    if which == "gbt" and gbt_frac < 1.0:
        train = train.sample(False, gbt_frac, P.SEED)
    fpipe = P.build_feature_pipeline(spec)
    fmodel = fpipe.fit(train)
    w = "weight" if reweigh else None
    est = P.make_lr(best["lr"], w) if which == "lr" else \
        P.make_gbt(best["gbt"], max(max_bins_hint, P.max_categories(fmodel) + 1), w)
    with P.Timer() as t:
        m = est.fit(fmodel.transform(train))
    pred = P.add_score(m.transform(fmodel.transform(test))).select("label", "p_approve", "prediction", *audit)
    return pred, t.seconds


def proxy_check(spark, df, feats, refs, frac):
    """AUC of predicting 'group g vs reference' from (a) all model features, (b) geography only,
    (c) geography + tract minority share. Uses LR; train 2022-2024, test 2025."""
    ref = refs["race_ethnicity"]
    groups = [r["race_ethnicity"] for r in df.groupBy("race_ethnicity").count()
              .filter(F.col("count") >= 1000).collect()]                                   # small
    groups = [g for g in groups if g != ref and g not in FM.NON_COMPARISON_GROUPS]
    geo = P.feature_spec(df.columns, include_geo=True)
    geo_spec = {"numeric": [c for c in geo["numeric"] if c in P.NUMERIC_GEO],
                "categorical": [c for c in geo["categorical"] if c in P.CATEGORICAL_GEO], "derived": {}}
    geo_min = dict(geo_spec, numeric=geo_spec["numeric"] + [c for c in P.PROXY_ONLY if c in df.columns])
    rows = []
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p_approve")
    for g in groups:
        for fs_name, spec in [("all_model_features", None), ("geography_only", geo_spec),
                              ("geography_plus_tract_minority_share", geo_min)]:
            if spec is not None and not (spec["numeric"] or spec["categorical"]):
                continue
            src = feats if spec is None else df
            sub = src.filter(F.col("race_ethnicity").isin(g, ref)) \
                     .withColumn("label", (F.col("race_ethnicity") == g).cast("int"))
            if frac < 1.0:
                sub = sub.sample(False, frac, P.SEED)
            tr = sub.filter(F.col("source_year").isin(P.TRAIN_YEARS))
            te = sub.filter(F.col("source_year") == P.TEST_YEAR)
            if spec is None:
                model = P.make_lr({"regParam": 0.0}).fit(tr)
                scored = P.add_score(model.transform(te))
            else:
                pipe = Pipeline(stages=P.build_feature_pipeline(spec).getStages() + [P.make_lr({"regParam": 0.0})])
                scored = P.add_score(pipe.fit(tr).transform(te))
            auc = ev.evaluate(scored)
            share = te.agg(F.avg("label")).collect()[0][0]
            rows.append({"group": g, "reference": ref, "feature_set": fs_name, "auc": auc,
                         "group_share_in_pair": share})
            print("proxy", g, fs_name, round(auc, 4))
    return rows


def main():
    ap = P.base_args("Phase 2 model sensitivity")
    ap.add_argument("--with-gbt", action="store_true", help="also refit GBT for variants and ablation")
    ap.add_argument("--gbt-frac", type=float, default=1.0)
    ap.add_argument("--proxy-frac", type=float, default=1.0, help="row fraction for the proxy check")
    ap.add_argument("--variants", default="A,B,C")
    args = ap.parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("14_model_sensitivity")
    refs = P.reference_groups()
    best = json.loads(P.read_text(spark, f"{paths.models}/best_params.json"))
    meta = json.loads(P.read_text(spark, f"{paths.models}/feature_spec.json"))
    max_bins = int(meta.get("max_categories", 60)) + 1
    excl = meta.get("excluded_by_leakage_screen", [])    # same feature set as the main models
    models = ["lr", "gbt"] if args.with_gbt else ["lr"]
    rows = []

    # 3. full data, from saved predictions
    preds = spark.read.parquet(f"{paths.gold}/predictions")
    for m in [r["model"] for r in preds.select("model").distinct().collect()]:
        rows.append(summarize(spark, preds.filter(F.col("model") == m), refs,
                              {"spec": "full", "model": m.split("_")[1], "mitigation":
                               "reweighing" if m.startswith("reweighed") else "none", "fit_seconds": None}))

    # 1. variants (smoke mode re-applies the variant rules to the 100K sample, like Phase 1)
    for v in [x for x in args.variants.split(",") if x]:
        df = P.load_variant(spark, paths, v, smoke)
        audit = [c for c in P.AUDIT_COLS if c in df.columns]
        spec = P.feature_spec(df.columns, exclude=excl)
        for which in models:
            for rw in (False, True):
                pred, secs = fit_and_score(spark, df, spec, best, max_bins, which, rw, args.gbt_frac, audit)
                rows.append(summarize(spark, pred, refs, {"spec": f"variant_{v}", "model": which,
                                      "mitigation": "reweighing" if rw else "none", "fit_seconds": secs}))

    # 2. ablation without geography
    df = P.load_silver(spark, paths.main_input(smoke))
    audit = [c for c in P.AUDIT_COLS if c in df.columns]
    spec_nogeo = P.feature_spec(df.columns, include_geo=False, exclude=excl)
    for which in ["lr", "gbt"]:
        pred, secs = fit_and_score(spark, df, spec_nogeo, best, max_bins, which, False, args.gbt_frac, audit)
        rows.append(summarize(spark, pred, refs, {"spec": "no_geography", "model": which,
                                                  "mitigation": "none", "fit_seconds": secs}))
    P.save_table(P.rows_to_df(spark, rows), paths.gold, "sensitivity_models")

    # 4. proxy check
    feats = spark.read.parquet(f"{paths.gold}/features")
    P.save_table(P.rows_to_df(spark, proxy_check(spark, df, feats, refs, args.proxy_frac)), paths.gold, "proxy_check")

    spark.read.parquet(f"{paths.gold}/sensitivity_models").select(
        "spec", "model", "mitigation", "auc", "f1", "race_max_abs_false_denial_gap", "nh_black_false_denial_gap"
    ).orderBy("spec", "model", "mitigation").show(50, truncate=False)
    spark.read.parquet(f"{paths.gold}/proxy_check").orderBy("group", "feature_set").show(50, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
