"""
disparity_lib.py - shared config and functions for Phase 1 Q7-Q9 (BIA 678 A, HMDA audit).

Owner: Qiju Lu.  Used by 05_disparity.py (Q7), 06_adjusted.py (Q8), 07_sensitivity.py (Q9).
Qichang (W5) should import add_race_ethnicity() and REFERENCE_GROUPS from here so the
reference group is identical in the model fairness audit.

Rules
- PySpark built-in functions only. No Python UDFs. No collect() on row-level data;
  only small aggregated tables (a few hundred rows) are brought to the driver.
- Language: these tables measure approval-rate DISPARITIES between groups. They do not
  establish unlawful discrimination, and recorded lender decisions are not ground-truth
  creditworthiness.
"""

import math
import os
import time
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql import types as T

# ---------------------------------------------------------------------------
# 1. Paths and parameters (single place to edit)
# ---------------------------------------------------------------------------
PROJECT_ID = "example-project"
# HMDA_BUCKET env var is only for local testing; on Dataproc leave it unset.
BUCKET = os.environ.get("HMDA_BUCKET", "gs://example-project-hmda")

SILVER_FULL = f"{BUCKET}/silver"
SILVER_SAMPLE_100K = f"{BUCKET}/silver_sample_100k"
SILVER_VARIANT = f"{BUCKET}/silver_variants/variant={{v}}"   # .format(v="A")
VARIANTS = ["A", "B", "C"]

GOLD = f"{BUCKET}/gold"
BENCH = f"{BUCKET}/benchmarks"

# Variant rules (copied from data_dictionary.md section 3). Used only in smoke mode,
# where the variants are re-derived from the 100K sample instead of read from GCS.
VARIANT_C_INCOME_MAX = 769.0          # thousands of dollars (approx. 99th pct, full Silver)
VARIANT_C_LOAN_AMOUNT_MAX = 1535000.0  # dollars

# Minimum group size rule (descriptive tables), applied per group x year cell.
MIN_N_SUPPRESS = 100      # n < 100  -> rate, gap, AIR set to null, size_flag = 'suppressed'
MIN_N_SMALL = 1000        # n < 1000 -> size_flag = 'small_n' (shown, interpret with care)
AIR_SCREEN = 0.8          # four-fifths screening line. A screening reference, not a legal test.
Z95 = 1.959964

# Adjusted model (Q8) parameters
TOP_N_LENDERS = 50
GLM_MAX_ITER = 25
GLM_TOL = 1e-6
# Model hygiene: a group level needs at least this many rows to get its own indicator.
# Rows of smaller groups are dropped from the model (logged), never merged into the reference.
MIN_MODEL_GROUP_N = {"full": 1000, "smoke": 30}
# Control levels (state, DTI, ...) with fewer rows are pooled into '__other__'.
MIN_CONTROL_LEVEL_N = {"full": 1000, "smoke": 30}

CAUTION = ("Measures approval-rate disparities only. Raw or adjusted gaps alone do not "
           "establish unlawful discrimination; recorded lender decisions are not "
           "ground-truth creditworthiness.")

# ---------------------------------------------------------------------------
# 2. Reference group decision (Q7, agreed Nov 27): option 2
# ---------------------------------------------------------------------------
# Primary comparison: derived column race_ethnicity, reference = 'NH White'.
# Sex: derived_sex, reference = 'Male'.
# Single-column tables (plan Q7.1) use White / Not Hispanic or Latino / Male inside each column.
REFERENCE_GROUPS = {
    "race_ethnicity": "NH White",
    "derived_sex": "Male",
    "derived_race": "White",
    "derived_ethnicity": "Not Hispanic or Latino",
}
DIMENSIONS = ["race_ethnicity", "derived_race", "derived_ethnicity", "derived_sex"]

# Groups that are reported but are not comparison groups (joint, unknown, not available).
NON_COMPARISON = {
    "race_ethnicity": ["Joint", "Unknown"],
    "derived_race": ["Joint", "Free Form Text Only", "Race Not Available", "Missing"],
    "derived_ethnicity": ["Joint", "Ethnicity Not Available", "Free Form Text Only", "Missing"],
    "derived_sex": ["Joint", "Sex Not Available", "Missing"],
}

RACE_TO_NH = {
    "White": "NH White",
    "Black or African American": "NH Black",
    "Asian": "NH Asian",
    "American Indian or Alaska Native": "NH AIAN",
    "Native Hawaiian or Other Pacific Islander": "NH NHPI",
    "2 or more minority races": "NH 2+ Minority",
}
RACE_ETHNICITY_ORDER = ["NH White", "Hispanic or Latino", "NH Black", "NH Asian", "NH AIAN",
                        "NH NHPI", "NH 2+ Minority", "Joint", "Unknown"]


def add_race_ethnicity(df):
    """Add race_ethnicity (string) from derived_ethnicity and derived_race.

    Rule (in this order):
      1. derived_ethnicity = 'Hispanic or Latino'         -> 'Hispanic or Latino' (any race)
      2. derived_ethnicity = 'Joint'                      -> 'Joint'
      3. derived_ethnicity = 'Not Hispanic or Latino' and derived_race is one of the six
         single/minority race groups                      -> 'NH <race>' (see RACE_TO_NH)
      4. derived_ethnicity = 'Not Hispanic or Latino' and derived_race = 'Joint' -> 'Joint'
      5. everything else (ethnicity or race Not Available, Free Form Text Only, Missing)
                                                          -> 'Unknown'
    """
    eth = F.col("derived_ethnicity")
    race = F.col("derived_race")
    expr = (F.when(eth == "Hispanic or Latino", F.lit("Hispanic or Latino"))
            .when(eth == "Joint", F.lit("Joint")))
    for src, dst in RACE_TO_NH.items():
        expr = expr.when((eth == "Not Hispanic or Latino") & (race == src), F.lit(dst))
    expr = (expr.when((eth == "Not Hispanic or Latino") & (race == "Joint"), F.lit("Joint"))
            .otherwise(F.lit("Unknown")))
    return df.withColumn("race_ethnicity", expr)


# ---------------------------------------------------------------------------
# 3. Readers
# ---------------------------------------------------------------------------
ANALYSIS_COLS = [
    "row_id", "source_year", "label", "lei", "state_code",
    "derived_race", "derived_ethnicity", "derived_sex",
    "income", "income_status", "loan_amount", "debt_to_income_ratio",
    "loan_type", "construction_method", "occupancy_type",
    "tract_minority_population_percent", "tract_to_msa_income_percentage",
    "ffiec_msa_md_median_family_income", "tract_median_age_of_housing_units",
]


def read_silver(spark, mode, variant="full"):
    """mode: 'full' or 'smoke'. variant: 'full', 'A', 'B', 'C'.
    smoke mode reads silver_sample_100k and re-applies the variant rules to it."""
    if mode == "full":
        path = SILVER_FULL if variant == "full" else SILVER_VARIANT.format(v=variant)
        df = spark.read.parquet(path)
    else:
        df = _clean_nan(spark.read.parquet(SILVER_SAMPLE_100K))
        if variant == "A":
            df = df.filter(~F.col("debt_to_income_ratio").isin("NA", "Exempt", "Missing"))
        elif variant == "B":
            df = df.filter(~F.col("derived_race").isin("Race Not Available",
                                                       "Free Form Text Only", "Missing"))
        elif variant == "C":
            # null income/loan_amount are kept, as in the variant definition (only values above the cut are removed)
            df = df.filter(~(F.coalesce(F.col("income") > VARIANT_C_INCOME_MAX, F.lit(False)) |
                             F.coalesce(F.col("loan_amount") > VARIANT_C_LOAN_AMOUNT_MAX, F.lit(False))))
    df = _clean_nan(df.select(*ANALYSIS_COLS)).withColumn("source_year", F.col("source_year").cast("int"))
    return add_race_ethnicity(df)


NUMERIC_COLS = ["income", "loan_amount", "tract_minority_population_percent",
                "tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
                "tract_median_age_of_housing_units"]


def _clean_nan(df):
    """Treat NaN like null in the double columns (Spark orders NaN above every number,
    so NaN > 0 would be true and log(NaN) would break the model)."""
    for c in NUMERIC_COLS:
        if c in df.columns:
            df = df.withColumn(c, F.when(F.isnan(F.col(c)), F.lit(None).cast("double"))
                               .otherwise(F.col(c).cast("double")))
    return df


def gold_path(mode, name):
    return f"{GOLD}/{name}" if mode == "full" else f"{GOLD}/_smoke/{name}"


def write_table(df, mode, name, csv=True):
    """Write a small result table as one Parquet file plus a CSV copy under gold/_csv/."""
    p = gold_path(mode, name)
    df.coalesce(1).write.mode("overwrite").parquet(p)
    if csv:
        csv_p = f"{GOLD}/_csv/{name}" if mode == "full" else f"{GOLD}/_smoke/_csv/{name}"
        (df.coalesce(1).write.mode("overwrite").option("header", True)
           .option("quote", "\"").option("escape", "\"").csv(csv_p))   # RFC 4180, pandas/BigQuery friendly
    print(f"[write] {p}  rows={df.count()}")


def log_timing(spark, mode, step, variant, seconds, rows_in, extra=""):
    """Append one record to benchmarks/analysis_timings (separate from etl_timings,
    so the existing etl_timings schema is not touched)."""
    sc = spark.sparkContext
    workers = sc.getConf().get("spark.executor.instances", "dynamic")
    rec = [(datetime.now(timezone.utc).isoformat(), "Qiju", step, variant, mode,
            float(seconds), int(rows_in), str(workers), extra)]
    schema = "ts string, owner string, step string, variant string, mode string, " \
             "seconds double, rows_in long, executors string, note string"
    path = f"{BENCH}/analysis_timings" if mode == "full" else f"{BENCH}/_smoke/analysis_timings"
    spark.createDataFrame(rec, schema).coalesce(1).write.mode("append").parquet(path)
    print(f"[timing] {step} variant={variant} {seconds:.1f}s rows_in={rows_in}")


# ---------------------------------------------------------------------------
# 4. Q7: descriptive disparity
# ---------------------------------------------------------------------------
def descriptive_disparity(df, variant):
    """Return a Spark DataFrame with one row per (dimension, group, year) incl. year='All'.

    approval_rate = positive decisions (label 1) / decided applications (label 0 or 1).
    gap = rate - reference rate (percentage points / 100). 95% CI by normal approximation:
        se = sqrt(p(1-p)/n + p0(1-p0)/n0)
    AIR = rate / reference rate, 95% CI on log scale (Katz):
        se_log = sqrt((1-p)/(n p) + (1-p0)/(n0 p0))
    Also reports denial rate and denial-rate ratio (common in HMDA reporting).
    """
    stacked = df.select(
        F.col("source_year").cast("string").alias("year"),
        F.col("label"),
        F.explode(F.array(*[
            F.struct(F.lit(d).alias("dimension"), F.col(d).alias("group")) for d in DIMENSIONS
        ])).alias("dg"),
    ).select("year", "label", F.col("dg.dimension").alias("dimension"),
             F.col("dg.group").alias("group"))

    by_year = stacked.groupBy("dimension", "group", "year").agg(
        F.count(F.lit(1)).alias("n"),
        F.sum("label").cast("long").alias("approved"),
    )
    # 'All' years computed from the small by-year table (no second scan of the data)
    overall = by_year.groupBy("dimension", "group").agg(
        F.sum("n").alias("n"), F.sum("approved").alias("approved")
    ).withColumn("year", F.lit("All"))
    agg = by_year.unionByName(overall)

    # reference rows
    ref_map = F.create_map(*[x for kv in REFERENCE_GROUPS.items() for x in (F.lit(kv[0]), F.lit(kv[1]))])
    agg = agg.withColumn("reference_group", ref_map[F.col("dimension")])
    ref = (agg.filter(F.col("group") == F.col("reference_group"))
              .select("dimension", "year", F.col("n").alias("ref_n"),
                      F.col("approved").alias("ref_approved")))
    t = agg.join(ref, ["dimension", "year"], "left")

    # dimension totals for group share
    tot = agg.groupBy("dimension", "year").agg(F.sum("n").alias("dim_total"))
    t = t.join(tot, ["dimension", "year"], "left")

    noncomp_cond = None
    for d, groups in NON_COMPARISON.items():
        c = (F.col("dimension") == d) & F.col("group").isin(groups)
        noncomp_cond = c if noncomp_cond is None else (noncomp_cond | c)

    p = F.col("approved") / F.col("n")
    p0 = F.col("ref_approved") / F.col("ref_n")
    se_gap = F.sqrt(p * (1 - p) / F.col("n") + p0 * (1 - p0) / F.col("ref_n"))
    se_log_air = F.sqrt((1 - p) / (F.col("n") * p) + (1 - p0) / (F.col("ref_n") * p0))
    q = 1 - p
    q0 = 1 - p0
    suppressed = F.col("n") < MIN_N_SUPPRESS

    def keep(x):  # null out numbers for suppressed cells
        return F.when(suppressed, F.lit(None).cast("double")).otherwise(x.cast("double"))

    is_ref = F.col("group") == F.col("reference_group")
    out = t.select(
        F.lit(variant).alias("variant"),
        "dimension", "group", "year",
        F.col("n").cast("long").alias("n"),
        F.col("approved").cast("long").alias("approved"),
        (F.col("n") - F.col("approved")).cast("long").alias("denied"),
        (F.col("n") / F.col("dim_total")).alias("share_of_dimension"),
        keep(p).alias("approval_rate"),
        keep(q).alias("denial_rate"),
        F.col("reference_group"),
        F.col("ref_n").cast("long").alias("ref_n"),
        p0.alias("ref_approval_rate"),
        keep(p - p0).alias("gap"),
        keep(se_gap).alias("gap_se"),
        keep(p - p0 - Z95 * se_gap).alias("gap_ci_low"),
        keep(p - p0 + Z95 * se_gap).alias("gap_ci_high"),
        keep(p / p0).alias("air"),
        keep(F.exp(F.log(p / p0) - Z95 * se_log_air)).alias("air_ci_low"),
        keep(F.exp(F.log(p / p0) + Z95 * se_log_air)).alias("air_ci_high"),
        keep(q / q0).alias("denial_rate_ratio"),
        is_ref.alias("is_reference"),
        (~noncomp_cond & ~is_ref).alias("is_comparison_group"),
        F.when(suppressed, "suppressed").when(F.col("n") < MIN_N_SMALL, "small_n")
         .otherwise("ok").alias("size_flag"),
    )
    out = out.withColumn(
        "gap_significant_95",
        F.when(F.col("is_reference") | F.col("gap").isNull(), F.lit(None).cast("boolean"))
         .otherwise((F.col("gap_ci_high") < 0) | (F.col("gap_ci_low") > 0)))
    out = out.withColumn(
        "air_below_screen",
        F.when(F.col("air").isNull(), F.lit(None).cast("boolean"))
         .otherwise(F.col("air") < AIR_SCREEN))
    out = out.withColumn("caution", F.lit(CAUTION))
    return out.orderBy("dimension", "year", F.desc("n"))


# ---------------------------------------------------------------------------
# 5. Q8: adjusted logistic regression (Spark GLM, binomial / logit)
# ---------------------------------------------------------------------------
CAT_CONTROLS = ["debt_to_income_ratio", "loan_type", "construction_method",
                "occupancy_type", "state_code", "year_cat"]
TRACT_COLS = ["tract_minority_population_percent", "tract_to_msa_income_percentage",
              "log_msa_median_family_income", "tract_median_age_of_housing_units"]
GROUP_DIMS = ["race_ethnicity", "derived_sex"]   # both enter the same model


def _safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def prepare_model_frame(df, mode, top_lenders):
    """Builds the modelling frame with built-in functions only.
    Returns (frame, info dict). All driver-side lists come from small aggregates."""
    min_g = MIN_MODEL_GROUP_N[mode]
    min_c = MIN_CONTROL_LEVEL_N[mode]

    d = (df
         .withColumn("label_d", F.col("label").cast("double"))
         .withColumn("year_cat", F.col("source_year").cast("string"))
         .withColumn("log_loan_amount", F.log(F.col("loan_amount")))
         .withColumn("log_income_raw", F.when(F.col("income") > 0, F.log(F.col("income"))))
         .withColumn("log_msa_median_family_income",
                     F.when(F.col("ffiec_msa_md_median_family_income") > 0,
                            F.log(F.col("ffiec_msa_md_median_family_income"))))
         .withColumn("lender", F.when(F.col("lei").isin(top_lenders), F.col("lei"))
                     .otherwise(F.lit("Other"))))
    for c in CAT_CONTROLS + GROUP_DIMS:
        d = d.withColumn(c, F.coalesce(F.col(c).cast("string"), F.lit("Missing")))

    # --- one pass: level counts for every categorical column (small result) ---
    cat_all = CAT_CONTROLS + GROUP_DIMS + ["lender"]
    counts = (d.select(F.explode(F.array(*[
                  F.struct(F.lit(c).alias("col"), F.col(c).alias("lvl")) for c in cat_all
              ])).alias("x"))
              .groupBy("x.col", "x.lvl").count().collect())   # <= a few hundred rows
    level_n = {}
    for r in counts:
        level_n.setdefault(r["col"], {})[r["lvl"]] = r["count"]

    # --- groups: drop rows of groups too small to estimate (logged, not merged) ---
    dropped_groups = {}
    keep_cond = F.lit(True)
    for g in GROUP_DIMS:
        small = [lvl for lvl, n in level_n[g].items()
                 if n < min_g and lvl != REFERENCE_GROUPS[g]]
        dropped_groups[g] = {lvl: level_n[g][lvl] for lvl in small}
        if small:
            keep_cond = keep_cond & ~F.col(g).isin(small)
    d = d.filter(keep_cond)

    # --- controls: pool rare levels into '__other__' ---
    for c in CAT_CONTROLS:
        keep = [lvl for lvl, n in level_n[c].items() if n >= min_c]
        d = d.withColumn(c, F.when(F.col(c).isin(keep), F.col(c)).otherwise(F.lit("__other__")))

    # --- numeric imputation: medians from approxQuantile (small), plus missing flags ---
    num_raw = ["log_income_raw"] + TRACT_COLS
    meds = d.approxQuantile(num_raw, [0.5], 0.001)
    med = {c: (m[0] if m else 0.0) for c, m in zip(num_raw, meds)}
    miss_counts = d.select(
        F.sum(F.col("log_income_raw").isNull().cast("int")).alias("inc"),
        F.sum(F.greatest(*[F.col(c).isNull().cast("int") for c in TRACT_COLS])).alias("tract"),
        F.count(F.lit(1)).alias("n"),
    ).collect()[0]
    d = d.withColumn("log_income", F.coalesce(F.col("log_income_raw"), F.lit(med["log_income_raw"])))
    d = d.withColumn("income_missing", F.col("log_income_raw").isNull().cast("double"))
    d = d.withColumn("tract_missing",
                     F.greatest(*[F.col(c).isNull().cast("int") for c in TRACT_COLS]).cast("double"))
    for c in TRACT_COLS:
        d = d.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(med[c])))

    numeric = ["log_income", "log_loan_amount"] + TRACT_COLS
    if miss_counts["inc"] > 0:
        numeric.append("income_missing")
    if miss_counts["tract"] > 0:
        numeric.append("tract_missing")

    # --- group indicators with explicit reference (NH White, Male) ---
    group_terms = []   # (column, dimension, level)
    for g in GROUP_DIMS:
        levels = [lvl for lvl in level_n[g] if lvl not in dropped_groups[g]
                  and lvl != REFERENCE_GROUPS[g]]
        for lvl in sorted(levels):
            cname = f"g__{g}__{_safe(lvl)}"
            d = d.withColumn(cname, (F.col(g) == lvl).cast("double"))
            group_terms.append((cname, g, lvl))

    info = dict(numeric=numeric, group_terms=group_terms, dropped_groups=dropped_groups,
                medians=med, n_after_filters=miss_counts["n"], level_n=level_n)
    return d, info


def fit_glm_specs(d, info, specs, variant, mode):
    """Fit GLM specs on the prepared frame. specs: list of names among
    'M0_unadjusted' (groups + year), 'M1_controls', 'M2_controls_lender'.
    Returns list of result dicts (one per term) and list of model-level dicts."""
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
    from pyspark.ml.regression import GeneralizedLinearRegression

    cat = CAT_CONTROLS + ["lender"]
    # frequencyAsc + dropLast => the MOST frequent level is the baseline of each control
    idx = StringIndexer(inputCols=cat, outputCols=[f"{c}_idx" for c in cat],
                        stringOrderType="frequencyAsc", handleInvalid="error")
    ohe = OneHotEncoder(inputCols=[f"{c}_idx" for c in cat],
                        outputCols=[f"{c}_ohe" for c in cat], dropLast=True)
    prep_model = Pipeline(stages=[idx, ohe]).fit(d)
    labels = dict(zip(cat, prep_model.stages[0].labelsArray))
    base = prep_model.transform(d)

    group_cols = [t[0] for t in info["group_terms"]]
    spec_inputs = {
        "M0_unadjusted": (group_cols, ["year_cat"]),
        "M1_controls": (group_cols + info["numeric"], CAT_CONTROLS),
        "M2_controls_lender": (group_cols + info["numeric"], CAT_CONTROLS + ["lender"]),
    }
    # One assembled frame per spec would rescan; instead assemble every spec's vector
    # in one projection, cache once, and fit each model on its own column.
    cols = {}
    for s in specs:
        nums, cats = spec_inputs[s]
        va = VectorAssembler(inputCols=nums + [f"{c}_ohe" for c in cats],
                             outputCol=f"features_{s}", handleInvalid="error")
        base = va.transform(base)
        names = list(nums)
        for c in cats:
            labs = labels[c]
            names += [f"{c}={lab}" for lab in labs[:-1]]   # last label (most frequent) dropped
        cols[s] = names
    feat = base.select("label_d", "race_ethnicity", "derived_sex",
                       *[f"features_{s}" for s in specs]).persist()
    n_model = feat.count()

    term_rows, model_rows = [], []
    gmap = {t[0]: (t[1], t[2]) for t in info["group_terms"]}
    for s in specs:
        t0 = time.time()
        glm = GeneralizedLinearRegression(family="binomial", link="logit",
                                          featuresCol=f"features_{s}", labelCol="label_d",
                                          maxIter=GLM_MAX_ITER, tol=GLM_TOL, regParam=0.0,
                                          fitIntercept=True)
        m = glm.fit(feat)
        summ = m.summary
        coefs = list(m.coefficients.toArray()) + [m.intercept]
        names = cols[s] + ["(Intercept)"]
        se = list(summ.coefficientStandardErrors)
        z = list(summ.tValues)
        pv = list(summ.pValues)
        secs = time.time() - t0
        iters = summ.numIterations
        model_rows.append(dict(
            variant=variant, model_spec=s, n_model=int(n_model), n_params=len(names),
            iterations=int(iters), converged=bool(iters < GLM_MAX_ITER),
            aic=float(summ.aic), deviance=float(summ.deviance),
            null_deviance=float(summ.nullDeviance), seconds=float(secs)))
        for nm, b, s_, z_, p_ in zip(names, coefs, se, z, pv):
            if nm in gmap:
                dim, lvl = gmap[nm]
                ttype = "group"
                n_grp = info["level_n"][dim].get(lvl)
                ref = REFERENCE_GROUPS[dim]
                n_ref = info["level_n"][dim].get(ref)
            else:
                dim, lvl, ttype, n_grp, ref, n_ref = None, nm, "control", None, None, None
            term_rows.append(dict(
                variant=variant, model_spec=s, term_type=ttype, dimension=dim, term=lvl,
                reference_group=ref, coef=float(b), se=float(s_), z=float(z_), p_value=float(p_),
                odds_ratio=math.exp(b) if abs(b) < 700 else None,
                or_ci_low=math.exp(b - Z95 * s_) if abs(b - Z95 * s_) < 700 else None,
                or_ci_high=math.exp(b + Z95 * s_) if abs(b + Z95 * s_) < 700 else None,
                n_group=int(n_grp) if n_grp is not None else None,
                n_reference=int(n_ref) if n_ref is not None else None,
                n_model=int(n_model)))
        print(f"[glm] {variant} {s}: n={n_model} params={len(names)} iters={iters} {secs:.1f}s")
    feat.unpersist()
    return term_rows, model_rows


TERM_SCHEMA = T.StructType([
    T.StructField("variant", T.StringType()), T.StructField("model_spec", T.StringType()),
    T.StructField("term_type", T.StringType()), T.StructField("dimension", T.StringType()),
    T.StructField("term", T.StringType()), T.StructField("reference_group", T.StringType()),
    T.StructField("coef", T.DoubleType()), T.StructField("se", T.DoubleType()),
    T.StructField("z", T.DoubleType()), T.StructField("p_value", T.DoubleType()),
    T.StructField("odds_ratio", T.DoubleType()), T.StructField("or_ci_low", T.DoubleType()),
    T.StructField("or_ci_high", T.DoubleType()), T.StructField("n_group", T.LongType()),
    T.StructField("n_reference", T.LongType()), T.StructField("n_model", T.LongType()),
])
MODEL_SCHEMA = T.StructType([
    T.StructField("variant", T.StringType()), T.StructField("model_spec", T.StringType()),
    T.StructField("n_model", T.LongType()), T.StructField("n_params", T.IntegerType()),
    T.StructField("iterations", T.IntegerType()), T.StructField("converged", T.BooleanType()),
    T.StructField("aic", T.DoubleType()), T.StructField("deviance", T.DoubleType()),
    T.StructField("null_deviance", T.DoubleType()), T.StructField("seconds", T.DoubleType()),
    T.StructField("top_lender_share", T.DoubleType()), T.StructField("dropped_groups", T.StringType()),
    T.StructField("note", T.StringType()),
])


def rows_to_df(spark, rows, schema):
    return spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in rows], schema)


def top_lenders_table(df, n):
    """Top-n LEIs by application count (small result) with cumulative share."""
    total = df.count()
    top = (df.groupBy("lei").agg(F.count(F.lit(1)).alias("n_apps"),
                                 F.avg("label").alias("approval_rate"))
             .orderBy(F.desc("n_apps"), "lei").limit(n))
    return top, total
