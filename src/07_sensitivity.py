"""
07_sensitivity.py - Q9 sensitivity of the disparity results to the cohort variants.

For each variant A (drop DTI NA/Exempt/Missing), B (drop race Not Available / Free Form),
C (drop income or loan_amount above the ~99th percentile):
  - re-run Q7 descriptive_disparity
  - re-run Q8 GLM M1_controls and M2_controls_lender (same top-N lender list as the full run)
Then compare with the full-Silver results from 05 and 06.

Outputs:
  gold/sensitivity_disparity_detail_descriptive   Q7 table for A, B, C (same schema as Q7)
  gold/sensitivity_disparity_detail_adjusted      Q8 term table for A, B, C
  gold/sensitivity_disparity_model_fit            Q8 model fit for A, B, C
  gold/sensitivity_disparity                      comparison: full vs A vs B vs C, stability flags
Prerequisite: 05_disparity.py and 06_adjusted.py have been run in the same mode.
Caution: measures approval-rate disparities only; not evidence of unlawful discrimination.
"""
import argparse
import json
import time

from pyspark.sql import SparkSession, functions as F

import disparity_lib as L

SPECS = ["M1_controls", "M2_controls_lender"]
PRIMARY_DIMS = ["race_ethnicity", "derived_sex", "derived_race", "derived_ethnicity"]


def stability_table(spark, desc_all, adj_all):
    """Small pandas work on aggregated tables (a few hundred rows)."""
    import pandas as pd

    d = desc_all.filter((F.col("year") == "All") & F.col("is_comparison_group")
                        & F.col("dimension").isin(PRIMARY_DIMS)).toPandas()
    a = adj_all.filter(F.col("term_type") == "group").toPandas()

    recs = []
    for m in ("gap", "air"):
        x = d[["variant", "dimension", "group", "n", m, "gap_significant_95",
               f"{m}_ci_low", f"{m}_ci_high"]].copy()
        x["metric"] = m
        x = x.rename(columns={m: "value", f"{m}_ci_low": "ci_low", f"{m}_ci_high": "ci_high",
                              "gap_significant_95": "significant"})
        recs.append(x)
    for s in SPECS:   # M0 is fitted on the full table only
        x = a[a["model_spec"] == s][["variant", "dimension", "term", "n_group", "odds_ratio",
                                     "or_ci_low", "or_ci_high", "p_value"]].copy()
        if x.empty:
            continue
        x["metric"] = f"odds_ratio_{s}"
        x["significant"] = x["p_value"] < 0.05
        x = x.rename(columns={"term": "group", "n_group": "n", "odds_ratio": "value",
                              "or_ci_low": "ci_low", "or_ci_high": "ci_high"}).drop(columns="p_value")
        recs.append(x)
    long = pd.concat(recs, ignore_index=True)

    out = []
    for (metric, dim, grp), g in long.groupby(["metric", "dimension", "group"]):
        g = g.set_index("variant")
        vals = {v: (float(g.loc[v, "value"]) if v in g.index and pd.notna(g.loc[v, "value"]) else None)
                for v in ["full"] + L.VARIANTS}
        ns = {v: (g.loc[v, "n"] if v in g.index else None) for v in ["full"] + L.VARIANTS}
        sig = {v: (bool(g.loc[v, "significant"]) if v in g.index and pd.notna(g.loc[v, "significant"])
                   else None) for v in ["full"] + L.VARIANTS}
        present = [v for v in vals if vals[v] is not None and pd.notna(vals[v])]
        neutral = 0.0 if metric == "gap" else 1.0
        if len(present) < 2 or vals.get("full") is None or pd.isna(vals.get("full")):
            out.append((metric, dim, grp, *[None if vals[v] is None or pd.isna(vals[v]) else float(vals[v])
                                            for v in ["full"] + L.VARIANTS],
                        *[None if ns[v] is None or pd.isna(ns[v]) else int(ns[v]) for v in ["full"] + L.VARIANTS],
                        None, None, None, None, None, "not enough variants with data"))
            continue
        signs = {v: (vals[v] > neutral) - (vals[v] < neutral) for v in present}
        sig_vals = [sig[v] for v in present if sig[v] is not None]
        any_sig = any(sig_vals)
        all_sig = bool(sig_vals) and all(sig_vals)
        # direction only matters where the estimate is distinguishable from no gap
        same_dir = len({signs[v] for v in present if sig[v]}) <= 1 if any_sig else True
        same_sig = len(set(sig_vals)) <= 1
        diffs = [abs(vals[v] - vals["full"]) for v in present if v != "full"]
        max_diff = max(diffs) if diffs else 0.0
        if metric == "air":
            screen = {v: vals[v] < L.AIR_SCREEN for v in present}
            same_screen = len(set(screen.values())) == 1
        else:
            same_screen = None
        stable = same_dir and same_sig and (same_screen is not False)
        why = []
        if not same_dir:
            why.append("direction changes")
        if not same_sig:
            why.append("significance changes")
        if same_screen is False:
            why.append("crosses AIR 0.8 line")
        if not why:
            why.append("stable, significant in all" if all_sig else "stable, not significant in any")
        out.append((metric, dim, grp,
                    *[None if vals[v] is None or pd.isna(vals[v]) else float(vals[v]) for v in ["full"] + L.VARIANTS],
                    *[None if ns[v] is None or pd.isna(ns[v]) else int(ns[v]) for v in ["full"] + L.VARIANTS],
                    float(max_diff), bool(same_dir), bool(same_sig),
                    same_screen if same_screen is None else bool(same_screen), bool(stable),
                    "; ".join(why)))
    schema = ("metric string, dimension string, group string, value_full double, value_A double, "
              "value_B double, value_C double, n_full long, n_A long, n_B long, n_C long, "
              "max_abs_diff_vs_full double, same_direction boolean, same_significance boolean, "
              "same_air_screen boolean, stable boolean, stability_note string")
    return spark.createDataFrame(out, schema)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--variants", default="A,B,C")
    ap.add_argument("--compare-only", action="store_true",
                    help="skip the variant runs, only rebuild gold/sensitivity_disparity")
    return ap


def run(spark, args):
    variants = args.variants.split(",")

    top_rows = spark.read.parquet(L.gold_path(args.mode, "top_lenders")).collect()  # N rows
    top_list = [r["lei"] for r in top_rows]

    desc_parts, terms, models = [], [], []
    for v in ([] if args.compare_only else variants):
        t0 = time.time()
        df = L.read_silver(spark, args.mode, v)
        n_in = df.count()
        desc_parts.append(L.descriptive_disparity(df, v))
        L.log_timing(spark, args.mode, "Q9_descriptive", v, time.time() - t0, n_in)

        t1 = time.time()
        d, info = L.prepare_model_frame(df, args.mode, top_list)
        tr, mr = L.fit_glm_specs(d, info, SPECS, v, args.mode)
        top_share = (d.filter(F.col("lender") != "Other").count() / info["n_after_filters"])
        for m in mr:
            m["top_lender_share"] = float(top_share)
            m["dropped_groups"] = json.dumps(info["dropped_groups"])
            m["note"] = "top-N lender list fixed from the full cohort"
        terms += tr
        models += mr
        L.log_timing(spark, args.mode, "Q9_glm", v, time.time() - t1, info["n_after_filters"],
                     ",".join(SPECS))

    if not args.compare_only:
        desc = desc_parts[0]
        for p in desc_parts[1:]:
            desc = desc.unionByName(p)
        L.write_table(desc, args.mode, "sensitivity_disparity_detail_descriptive")
        L.write_table(L.rows_to_df(spark, terms, L.TERM_SCHEMA).withColumn("caution", F.lit(L.CAUTION)),
                      args.mode, "sensitivity_disparity_detail_adjusted")
        L.write_table(L.rows_to_df(spark, models, L.MODEL_SCHEMA), args.mode,
                      "sensitivity_disparity_model_fit")

    # comparison against the full-Silver results
    desc_all = (spark.read.parquet(L.gold_path(args.mode, "disparity_descriptive"))
                .unionByName(spark.read.parquet(L.gold_path(args.mode, "sensitivity_disparity_detail_descriptive"))))
    adj_all = (spark.read.parquet(L.gold_path(args.mode, "adjusted_results"))
               .unionByName(spark.read.parquet(L.gold_path(args.mode, "sensitivity_disparity_detail_adjusted"))))
    comp = stability_table(spark, desc_all, adj_all).withColumn("caution", F.lit(L.CAUTION))
    L.write_table(comp, args.mode, "sensitivity_disparity")

    (spark.read.parquet(L.gold_path(args.mode, "sensitivity_disparity"))
     .filter(F.col("dimension").isin("race_ethnicity", "derived_sex"))
     .select("metric", "dimension", "group", *[F.round(f"value_{v}", 3).alias(v) for v in ["full"] + L.VARIANTS],
             "stable", "stability_note")
     .orderBy("metric", "dimension", "group").show(80, truncate=False))


def main(argv=None):
    args = parser().parse_args(argv)
    spark = SparkSession.builder.appName(f"07_sensitivity_{args.mode}").getOrCreate()
    run(spark, args)
    spark.stop()


if __name__ == "__main__":
    main()
