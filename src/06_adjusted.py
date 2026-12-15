"""
06_adjusted.py - Q8 adjusted analysis with Spark GeneralizedLinearRegression (binomial, logit).

Models (all pooled 2022-2025, label 1 = approved / approved-not-accepted, 0 = denied):
  M0_unadjusted       group indicators + year
  M1_controls         + log income, income-missing flag, DTI category, log loan amount, loan type,
                        property type (construction_method, occupancy_type), state, year,
                        tract fields (minority %, tract/MSA income %, log MSA median family income,
                        median housing age) + tract-missing flag. No census-tract one-hot.
  M2_controls_lender  M1 + indicators for the top-N lenders by LEI (N = TOP_N_LENDERS) + 'Other'.
Group indicators: race_ethnicity (reference NH White) and derived_sex (reference Male), same model.

Outputs:
  gold/adjusted_results          one row per (model_spec, term): coef, se, z, p, OR, 95% CI, n
  gold/adjusted_model_fit        one row per model: n, params, iterations, AIC, deviance, time
  gold/adjusted_lender_comparison group ORs with vs without lender controls
  gold/top_lenders               the top-N LEI list used (reused by 07_sensitivity.py)
  (+ CSV copies under gold/_csv/)

Caution: measures approval-rate disparities only; adjusted gaps alone do not establish unlawful
discrimination, and recorded lender decisions are not ground-truth creditworthiness.
"""
import argparse
import json
import time

from pyspark.sql import SparkSession, functions as F

import disparity_lib as L


def run_variant(spark, mode, variant, specs, top_list, top_share):
    t0 = time.time()
    df = L.read_silver(spark, mode, variant)
    d, info = L.prepare_model_frame(df, mode, top_list)
    print(f"[prep] {variant}: rows after group filter={info['n_after_filters']} "
          f"dropped groups={info['dropped_groups']} numeric={info['numeric']}")
    terms, models = L.fit_glm_specs(d, info, specs, variant, mode)
    for m in models:
        m["top_lender_share"] = top_share
        m["dropped_groups"] = json.dumps(info["dropped_groups"])
        m["note"] = ("SEs assume independent applications (no lender clustering); with millions "
                     "of rows read effect sizes, not only p-values.")
    L.log_timing(spark, mode, "Q8_glm", variant, time.time() - t0, info["n_after_filters"],
                 ",".join(specs))
    return terms, models


def lender_comparison(spark, terms):
    """Group ORs from M1 vs M2 (small, driver side)."""
    g = {}
    for r in terms:
        if r["term_type"] != "group" or r["model_spec"] not in ("M1_controls", "M2_controls_lender"):
            continue
        k = (r["variant"], r["dimension"], r["term"])
        g.setdefault(k, {})[r["model_spec"]] = r
    rows = []
    for (v, dim, term), m in g.items():
        a, b = m.get("M1_controls"), m.get("M2_controls_lender")
        if not a or not b:
            continue
        rows.append((v, dim, term, a["reference_group"], a["n_group"],
                     a["odds_ratio"], a["or_ci_low"], a["or_ci_high"], a["p_value"],
                     b["odds_ratio"], b["or_ci_low"], b["or_ci_high"], b["p_value"],
                     (b["odds_ratio"] - a["odds_ratio"]) if a["odds_ratio"] and b["odds_ratio"] else None,
                     (b["coef"] - a["coef"]) / abs(a["coef"]) if a["coef"] else None))
    schema = ("variant string, dimension string, term string, reference_group string, n_group long, "
              "or_no_lender double, or_no_lender_ci_low double, or_no_lender_ci_high double, "
              "p_no_lender double, or_with_lender double, or_with_lender_ci_low double, "
              "or_with_lender_ci_high double, p_with_lender double, or_change double, "
              "coef_rel_change double")
    return spark.createDataFrame(rows, schema)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--specs", default="M0_unadjusted,M1_controls,M2_controls_lender")
    return ap


def run(spark, args):
    specs = args.specs.split(",")


    # top-N lenders on the full cohort (fixed list, reused for variants in Q9)
    base = L.read_silver(spark, args.mode, "full")
    top, total = L.top_lenders_table(base, L.TOP_N_LENDERS)
    top = top.withColumn("share", F.col("n_apps") / F.lit(total))
    L.write_table(top, args.mode, "top_lenders")
    top_rows = spark.read.parquet(L.gold_path(args.mode, "top_lenders")).collect()  # N rows
    top_list = [r["lei"] for r in top_rows]
    top_share = float(sum(r["n_apps"] for r in top_rows)) / total
    print(f"[lenders] top {len(top_list)} LEIs cover {top_share:.1%} of {total} applications")

    terms, models = run_variant(spark, args.mode, "full", specs, top_list, top_share)

    L.write_table(L.rows_to_df(spark, terms, L.TERM_SCHEMA)
                  .withColumn("caution", F.lit(L.CAUTION)), args.mode, "adjusted_results")
    L.write_table(L.rows_to_df(spark, models, L.MODEL_SCHEMA), args.mode, "adjusted_model_fit")
    L.write_table(lender_comparison(spark, terms), args.mode, "adjusted_lender_comparison")

    (spark.read.parquet(L.gold_path(args.mode, "adjusted_results"))
     .filter(F.col("term_type") == "group")
     .select("model_spec", "dimension", "term", "n_group",
             F.round("odds_ratio", 3).alias("OR"), F.round("or_ci_low", 3).alias("lo"),
             F.round("or_ci_high", 3).alias("hi"), F.format_number("p_value", 4).alias("p"))
     .orderBy("dimension", "term", "model_spec").show(60, truncate=False))
    spark.read.parquet(L.gold_path(args.mode, "adjusted_model_fit")).show(truncate=False)


def main(argv=None):
    args = parser().parse_args(argv)
    spark = SparkSession.builder.appName(f"06_adjusted_{args.mode}").getOrCreate()
    run(spark, args)
    spark.stop()


if __name__ == "__main__":
    main()
