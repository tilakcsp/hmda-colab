"""
12_fairness.py - Phase 2 W5: fairness audit of the baseline models (plan notebook 06_fairness).

For each baseline model and each audit dimension (race_ethnicity vs NH White, derived_sex vs Male),
on the held-out 2025 predictions, at threshold 0.5:
  selection rate, TPR, FNR (false denial), FPR, precision, demographic parity gap, equal opportunity gap,
  false-denial gap, precision gap, AIR, 95% CIs from counts, size flag (n < 100 suppressed, < 1,000 small).
Broken out by year when more than one test year exists.

Two operating points (column operating_point):
  threshold_0.5  - the default classifier rule.
  rate_matched   - a per-model threshold at which the model approves the same share of 2025 applications as
                   lenders approved in the 2022-2024 training years (about 86%). With an 86% base rate, a 0.5
                   threshold approves almost everyone, which can hide group differences; the rate-matched point
                   is the comparison that resembles the recorded decisions. The threshold uses only the training
                   label rate and the 2025 score distribution, never 2025 labels.

Outputs: gold/fairness_scorecard_baseline, gold/fairness_summary_baseline
Caption reminder: recorded lender decisions are not ground-truth creditworthiness; gaps do not establish
unlawful discrimination.
"""
from pyspark.sql import functions as F

import fairness_metrics as FM
import phase2_lib as P


def main():
    args = P.base_args("Phase 2 fairness audit, baseline").parse_args()
    paths = P.Paths(args.root, args.mode == "smoke")
    spark = P.spark_session("12_fairness")
    refs = P.reference_groups()

    pred = spark.read.parquet(f"{paths.gold}/predictions").filter(F.col("model").isin("baseline_lr", "baseline_gbt"))
    keys = ["model"]
    if pred.select("source_year").distinct().count() > 1:
        keys.append("source_year")

    # rate-matched threshold per model (see docstring)
    train_rate = (spark.read.parquet(f"{paths.gold}/features").filter(F.col("source_year").isin(P.TRAIN_YEARS))
                  .agg(F.avg("label")).collect()[0][0])
    parts = [FM.fairness_tables(pred, refs, key_cols=keys)
             .withColumn("operating_point", F.lit("threshold_0.5")).withColumn("threshold", F.lit(P.THRESHOLD))]
    for m in ("baseline_lr", "baseline_gbt"):
        pm = pred.filter(F.col("model") == m)
        t = pm.approxQuantile("p_approve", [1.0 - train_rate], 1e-4)[0]
        print(f"{m}: training approval rate {train_rate:.4f} -> rate-matched threshold {t:.4f}")
        pm = pm.withColumn("prediction", (F.col("p_approve") >= F.lit(t)).cast("int"))
        parts.append(FM.fairness_tables(pm, refs, key_cols=keys)
                     .withColumn("operating_point", F.lit("rate_matched")).withColumn("threshold", F.lit(float(t))))
    table = parts[0].unionByName(parts[1]).unionByName(parts[2])
    keys = keys + ["operating_point", "threshold"]
    P.save_table(table, paths.gold, "fairness_scorecard_baseline")
    table = spark.read.parquet(f"{paths.gold}/fairness_scorecard_baseline")
    summary = FM.summarize_gaps(table, key_cols=keys)
    P.save_table(summary, paths.gold, "fairness_summary_baseline")

    table.filter(F.col("dimension") == "race_ethnicity").select(
        "model", "operating_point", "group", "n", "selection_rate", "tpr", "dp_gap", "eo_gap", "false_denial_gap", "air", "size_flag"
    ).orderBy("model", "operating_point", F.desc("n")).show(60, truncate=False)
    summary.show(truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
