"""
fairness_metrics.py - group fairness metrics from group-level confusion counts (Phase 2, W1).

Everything is computed with built-in Spark functions on aggregated counts: no Python UDFs and no
collect() of row-level data. The same functions are used by 12_fairness.py, 13_mitigation.py,
14_model_sensitivity.py and, in Phase 3, by Tilak's score_batch.py monitoring job.

Definitions (label 1 = recorded approval, 0 = recorded denial; prediction 1 = predicted approval):
  selection_rate      = predicted approvals / n
  tpr                 = TP / (TP + FN)                  recorded approvals the model also approves
  fnr (false denial)  = FN / (TP + FN) = 1 - tpr        recorded approvals the model denies
  fpr                 = FP / (FP + TN)
  precision           = TP / (TP + FP)
  dp_gap              = selection_rate(g) - selection_rate(ref)      demographic parity gap
  eo_gap              = tpr(g) - tpr(ref)                            equal opportunity gap
  false_denial_gap    = fnr(g) - fnr(ref)                            (= -eo_gap)
  precision_gap       = precision(g) - precision(ref)
  air                 = selection_rate(g) / selection_rate(ref)
95% confidence intervals use the normal approximation for a difference of two independent
proportions, with the denominator that matches each metric (n, TP+FN, or TP+FP).

Group-size rule (same as Phase 1): n < 100 suppressed (gaps set to null), n < 1,000 flagged "small".
Reminder for every caption: recorded lender decisions are not ground-truth creditworthiness, and a gap
does not establish unlawful discrimination.
"""
from pyspark.sql import DataFrame, functions as F

Z95 = 1.959964
SUPPRESS_N = 100
FLAG_N = 1000

# Reported in every table, but never used as comparison groups in summaries (Phase 1 handoff rule).
# Same lists as Phase 1 disparity_lib.NON_COMPARISON (race_ethnicity and derived_sex).
NON_COMPARISON_GROUPS = ("Joint", "Missing", "Sex Not Available", "Unknown")

RATE_COLS = ["selection_rate", "base_rate", "tpr", "fnr", "fpr", "precision", "accuracy"]
COUNT_COLS = ["n", "tp", "fp", "tn", "fn", "n_pos", "n_neg", "n_pred_pos"]


def confusion_by_group(df: DataFrame, group_cols, label_col="label", pred_col="prediction") -> DataFrame:
    """One row per group with n, TP, FP, TN, FN."""
    y = F.col(label_col).cast("int")
    p = F.col(pred_col).cast("int")
    return df.groupBy(*group_cols).agg(
        F.count(F.lit(1)).alias("n"),
        F.sum(((y == 1) & (p == 1)).cast("long")).alias("tp"),
        F.sum(((y == 0) & (p == 1)).cast("long")).alias("fp"),
        F.sum(((y == 0) & (p == 0)).cast("long")).alias("tn"),
        F.sum(((y == 1) & (p == 0)).cast("long")).alias("fn"),
    )


def add_rates(conf: DataFrame) -> DataFrame:
    """Add rates and the size flag to a confusion-count table."""
    c = conf.withColumn("n_pos", F.col("tp") + F.col("fn")) \
            .withColumn("n_neg", F.col("fp") + F.col("tn")) \
            .withColumn("n_pred_pos", F.col("tp") + F.col("fp"))

    def ratio(a, b):
        return F.when(F.col(b) > 0, F.col(a) / F.col(b))

    return (c.withColumn("selection_rate", ratio("n_pred_pos", "n"))
             .withColumn("base_rate", ratio("n_pos", "n"))
             .withColumn("tpr", ratio("tp", "n_pos"))
             .withColumn("fnr", ratio("fn", "n_pos"))
             .withColumn("fpr", ratio("fp", "n_neg"))
             .withColumn("precision", ratio("tp", "n_pred_pos"))
             .withColumn("accuracy", (F.col("tp") + F.col("tn")) / F.col("n"))
             .withColumn("size_flag", F.when(F.col("n") < SUPPRESS_N, "suppressed")
                                       .when(F.col("n") < FLAG_N, "small").otherwise("ok")))


def _diff_ci(p_g, n_g, p_r, n_r):
    """Return (diff, se) column expressions for p_g - p_r."""
    se = F.sqrt(p_g * (1 - p_g) / n_g + p_r * (1 - p_r) / n_r)
    return p_g - p_r, se


def compare_to_reference(rates: DataFrame, group_col: str, reference: str, key_cols=()) -> DataFrame:
    """Join each group's rates to the reference group's rates (within key_cols) and add gaps + CIs."""
    key_cols = list(key_cols)
    ref = rates.filter(F.col(group_col) == F.lit(reference)).select(
        *key_cols, *[F.col(m).alias(f"ref_{m}") for m in RATE_COLS + ["n", "n_pos", "n_pred_pos"]])
    joined = rates.join(F.broadcast(ref), on=key_cols, how="left") if key_cols else rates.crossJoin(F.broadcast(ref))

    specs = {  # gap name: (metric, own denominator, reference denominator)
        "dp_gap": ("selection_rate", "n", "ref_n"),
        "eo_gap": ("tpr", "n_pos", "ref_n_pos"),
        "false_denial_gap": ("fnr", "n_pos", "ref_n_pos"),
        "precision_gap": ("precision", "n_pred_pos", "ref_n_pred_pos"),
    }
    keep = F.col("size_flag") != "suppressed"
    out = joined
    for gap, (m, n_g, n_r) in specs.items():
        diff, se = _diff_ci(F.col(m), F.col(n_g), F.col(f"ref_{m}"), F.col(n_r))
        out = (out.withColumn(gap, F.when(keep, diff))
                  .withColumn(f"{gap}_ci_low", F.when(keep, diff - Z95 * se))
                  .withColumn(f"{gap}_ci_high", F.when(keep, diff + Z95 * se)))
    out = out.withColumn("air", F.when(keep & (F.col("ref_selection_rate") > 0),
                                       F.col("selection_rate") / F.col("ref_selection_rate")))
    out = out.withColumn("is_reference", F.col(group_col) == F.lit(reference))
    return out


def fairness_table(df: DataFrame, dimension_col: str, reference: str, key_cols=(),
                   label_col="label", pred_col="prediction") -> DataFrame:
    """Full scorecard for one audit dimension (e.g. race_ethnicity, reference NH White)."""
    key_cols = list(key_cols)
    conf = confusion_by_group(df, key_cols + [dimension_col], label_col, pred_col)
    out = compare_to_reference(add_rates(conf), dimension_col, reference, key_cols)
    return (out.withColumn("dimension", F.lit(dimension_col))
               .withColumn("reference_group", F.lit(reference))
               .withColumnRenamed(dimension_col, "group"))


def fairness_tables(df: DataFrame, references: dict, key_cols=(), label_col="label",
                    pred_col="prediction") -> DataFrame:
    """Union of fairness_table() over every dimension in references {dimension: reference group}."""
    parts = [fairness_table(df, d, r, key_cols, label_col, pred_col) for d, r in references.items()]
    out = parts[0]
    for p in parts[1:]:
        out = out.unionByName(p)
    return out


def score_histogram(pred: DataFrame, group_cols, score_col="p_approve", label_col="label", bins=100) -> DataFrame:
    """Counts per (group, score bin, label). Tiny table that gives the confusion counts at any
    threshold k / bins without another pass over the row-level predictions."""
    b = F.least(F.floor(F.col(score_col) * bins + F.lit(1e-9)), F.lit(bins)).cast("int")
    return pred.groupBy(*group_cols, b.alias("bin"), F.col(label_col).cast("int").alias("label")) \
               .agg(F.count(F.lit(1)).alias("cnt"))


def confusion_at_thresholds(hist: DataFrame, group_cols, thresholds, bins=100) -> DataFrame:
    """Confusion counts for every threshold in `thresholds` (multiples of 1 / bins), from score_histogram()."""
    spark = hist.sparkSession
    th = spark.createDataFrame([(float(t), int(round(t * bins))) for t in thresholds], ["threshold", "k"])
    x = hist.crossJoin(F.broadcast(th))
    pos = F.col("bin") >= F.col("k")
    y1 = F.col("label") == 1

    def s(cond):
        return F.sum(F.when(cond, F.col("cnt")).otherwise(0)).cast("long")
    return x.groupBy(*group_cols, "threshold").agg(
        F.sum("cnt").cast("long").alias("n"), s(y1 & pos).alias("tp"), s(~y1 & pos).alias("fp"),
        s(~y1 & ~pos).alias("tn"), s(y1 & ~pos).alias("fn"))


def summarize_gaps(table: DataFrame, key_cols=(), exclude=NON_COMPARISON_GROUPS) -> DataFrame:
    """Worst absolute gap per key (over comparison groups only), for the mitigation scorecard."""
    comp = table.filter((~F.col("is_reference")) & (F.col("size_flag") != "suppressed")
                        & (~F.col("group").isin(*exclude)))
    aggs = []
    for g in ["dp_gap", "eo_gap", "false_denial_gap"]:
        aggs.append(F.max(F.abs(F.col(g))).alias(f"max_abs_{g}"))
        # group with the worst gap: max_by on |gap|
        aggs.append(F.max_by(F.col("group"), F.abs(F.col(g))).alias(f"worst_group_{g}"))
    aggs.append(F.min("air").alias("min_air"))
    return comp.groupBy(*key_cols, "dimension").agg(*aggs)
