"""
phase2_lib.py - shared config and helpers for Phase 2 (Qichang): features, models, fairness audit.

Imports disparity_lib (Phase 1) for paths, the reference-group rule and add_race_ethnicity(), so the
groups match Phase 1 exactly. Submit every Phase 2 job with
  --py-files=src/disparity_lib.py,src/phase2_lib.py,src/fairness_metrics.py

Rules kept from the plan and the Phase 1 README:
  - Protected attributes (race, ethnicity, sex, age) are audit columns only, never features.
  - Pricing and post-decision fields (leakage) are never features.
  - No Python UDFs; no collect() of row-level data (only small aggregated tables are collected).
  - Every number in the report comes from a saved table in gold/ or benchmarks/.
"""
import argparse
import json
import time

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, functions as F

import disparity_lib as L

# --------------------------------------------------------------------------------------------
# Split, seeds
# --------------------------------------------------------------------------------------------
SEED = 42
TRAIN_YEARS = [2022, 2023, 2024]      # final models
TUNE_TRAIN_YEARS = [2022, 2023]       # grid search: train
VALID_YEAR = 2024                     # grid search: validation
TEST_YEAR = 2025                      # held out, used only for the final evaluation and the audit
THRESHOLD = 0.5

# --------------------------------------------------------------------------------------------
# Feature specification (W1). Columns that are not in Silver are skipped and logged.
# --------------------------------------------------------------------------------------------
# Column names and types checked against docs/data_dictionary.md v1.1 (frozen 105-column Silver):
#   double in Silver: income ($000s), loan_amount ($), combined_loan_to_value_ratio (%), the 7 tract fields
#   string in Silver: property_value, loan_term (not converted by Phase 1; "NA"/"Exempt" -> null here)
#   categoricals: blanks are already the explicit level "Missing" in Silver; NA and Exempt are kept as levels
NUMERIC = [                      # cast to double; NaN / "NA" / "Exempt" / blank -> null -> median + indicator
    "income",                    # $000s (Phase 1 M1 control)
    "loan_amount",               # $     (Phase 1 M1 control)
    "combined_loan_to_value_ratio",   # candidate: dropped if the leakage screen flags it
    "property_value",                 # candidate: string in Silver, may be NA for early denials
    "loan_term",                      # candidate: data_dictionary.md section 5 says "check before using"
]
NUMERIC_GEO = [                  # tract-level context (geography group, removed in the ablation)
    "tract_to_msa_income_percentage",
    "ffiec_msa_md_median_family_income",
    "tract_owner_occupied_units",
    "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
]
CATEGORICAL = [                  # string; null/blank -> "MISSING"; NA and Exempt stay explicit levels
    "debt_to_income_ratio",
    "loan_type",
    "total_units",
    "construction_method",
    "occupancy_type",
    "conforming_loan_limit",
]
CATEGORICAL_GEO = ["state_code"]
# Features that are Phase 1 M1 controls. The leakage screen reports them but never drops them.
CORE = {"income", "loan_amount", "debt_to_income_ratio", "loan_type", "construction_method",
        "occupancy_type", "state_code", "tract_to_msa_income_percentage",
        "ffiec_msa_md_median_family_income", "tract_median_age_of_housing_units"}
# Leakage screen (data_dictionary.md section 5: some loan-term fields "may be empty for denied
# applications; check before using"). A non-core feature is dropped when its not-reported share
# (null, NaN, NA, Exempt, Missing, blank) differs between recorded approvals and denials by more than this.
LEAK_MISSING_GAP = 0.10
NOT_REPORTED = ("NA", "Exempt", "Missing", "")
# tract_minority_population_percent is a direct demographic proxy. It is kept OUT of the features
# by default and used only in the proxy check (14_model_sensitivity.py).
PROXY_ONLY = ["tract_minority_population_percent"]

DERIVED = {                      # name: SQL expression on the typed numeric columns
    "log_income": "LN(1 + GREATEST(n_income, 0))",
    "log_loan_amount": "LN(1 + GREATEST(n_loan_amount, 0))",
    "log_property_value": "LN(1 + GREATEST(n_property_value, 0))",
    "loan_to_income": "CASE WHEN n_income > 0 THEN n_loan_amount / (n_income * 1000) END",
}

PROTECTED_PATTERNS = ("race", "ethnicity", "sex", "age")   # applicant_*, co_applicant_*, derived_*
LEAKAGE = {                      # filled only for originated loans or after the decision
    "action_taken", "label", "interest_rate", "rate_spread", "hoepa_status", "total_loan_costs",
    "total_points_and_fees", "origination_charges", "discount_points", "lender_credits",
    "intro_rate_period", "purchaser_type", "denial_reason_1", "denial_reason_2", "denial_reason_3",
    "denial_reason_4", "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
    "prepayment_penalty_term",
}
AUDIT_COLS = ["race_ethnicity", "derived_race", "derived_ethnicity", "derived_sex"]
# Reported but never comparison groups (same lists as Phase 1, disparity_lib.NON_COMPARISON).
_NC = getattr(L, "NON_COMPARISON", {})
NON_COMPARISON_GROUPS = tuple(sorted(set(_NC.get("race_ethnicity", ["Joint", "Unknown"]))
                                     | set(_NC.get("derived_sex", ["Joint", "Sex Not Available", "Missing"]))))


def reference_groups() -> dict:
    """Reference groups from disparity_lib (Phase 1), falling back to the documented decision."""
    default = {"race_ethnicity": "NH White", "derived_sex": "Male"}
    rg = getattr(L, "REFERENCE_GROUPS", None)
    if isinstance(rg, dict):
        default.update({k: v for k, v in rg.items() if k in default and isinstance(v, str)})
    return default


def is_protected(col: str) -> bool:
    c = col.lower()
    return c in AUDIT_COLS or any(p in c for p in PROTECTED_PATTERNS) and (
        c.startswith("applicant") or c.startswith("co_applicant") or c.startswith("co-applicant")
        or c.startswith("derived_"))


def feature_spec(columns, include_geo=True, include_proxy=False, exclude=()) -> dict:
    """Return the numeric / categorical lists present in this DataFrame, after the protection checks.
    exclude: features removed by the leakage screen (see leakage_screen())."""
    present = set(columns)
    cols = present - set(exclude)
    num = NUMERIC + (NUMERIC_GEO if include_geo else []) + (PROXY_ONLY if include_proxy else [])
    cat = CATEGORICAL + (CATEGORICAL_GEO if include_geo else [])
    used_num = [c for c in num if c in cols]
    used_cat = [c for c in cat if c in cols]
    for c in used_num + used_cat:
        assert not is_protected(c), f"protected attribute used as feature: {c}"
        assert c not in LEAKAGE, f"leakage field used as feature: {c}"
    derived = {k: v for k, v in DERIVED.items() if all(b in used_num for b in _bases(v))}
    return {"numeric": used_num, "categorical": used_cat, "derived": derived,
            "skipped": [c for c in num + cat if c not in present], "include_geo": include_geo,
            "excluded_by_leakage_screen": [c for c in exclude if c in num + cat]}


def not_reported(col: str):
    """True when a raw Silver value counts as not reported (null, NaN, NA, Exempt, Missing, blank)."""
    s = F.trim(F.col(col).cast("string"))
    v = F.expr(f"TRY_CAST(`{col}` AS DOUBLE)")
    return F.col(col).isNull() | s.isin(*NOT_REPORTED) | F.coalesce(F.isnan(v), F.lit(False))


def leakage_screen(train: DataFrame, columns, gap=LEAK_MISSING_GAP):
    """One aggregation pass over the training rows: not-reported share by recorded outcome for every
    candidate feature. Returns (rows for gold/feature_leakage_screen, list of features to drop)."""
    cands = [c for c in NUMERIC + NUMERIC_GEO + CATEGORICAL + CATEGORICAL_GEO if c in set(columns)]
    aggs = []
    for c in cands:
        nr = not_reported(c).cast("double")
        aggs += [F.avg(F.when(F.col("label") == 1, nr)).alias(f"{c}__1"),
                 F.avg(F.when(F.col("label") == 0, nr)).alias(f"{c}__0")]
    r = train.agg(*aggs).collect()[0]          # one aggregated row
    rows, drop = [], []
    for c in cands:
        a, d = r[f"{c}__1"] or 0.0, r[f"{c}__0"] or 0.0
        flagged = abs(a - d) > gap
        dropped = flagged and c not in CORE
        if dropped:
            drop.append(c)
        rows.append({"feature": c, "not_reported_share_approved": a, "not_reported_share_denied": d,
                     "gap": d - a, "threshold": gap, "core_control": str(c in CORE),
                     "flagged": str(flagged), "dropped": str(dropped)})
    return rows, drop


def _bases(expr: str):
    import re
    return re.findall(r"n_([a-z_]+)", expr)


# --------------------------------------------------------------------------------------------
# Feature pipeline (W2): one PipelineModel, raw Silver row in, two feature vectors out
#   features_lr   = imputed numerics + missing indicators + one-hot categoricals (LR standardizes
#                   internally: LogisticRegression(standardization=True))
#   features_tree = imputed numerics + missing indicators + indexed categoricals (for GBT)
# --------------------------------------------------------------------------------------------
def prep_sql(spec: dict) -> str:
    parts = ["*"]
    for c in spec["numeric"]:
        # NaN counts as missing (Phase 1 disparity_lib._clean_nan does the same)
        v = f"TRY_CAST(`{c}` AS DOUBLE)"
        parts.append(f"CASE WHEN isnan({v}) THEN NULL ELSE {v} END AS n_{c}")
        parts.append(f"CASE WHEN {v} IS NULL OR isnan({v}) THEN 1.0 ELSE 0.0 END AS m_{c}")
    for c in spec["categorical"]:
        # Silver already writes blanks as 'Missing' for most categoricals; do the same for the rest
        parts.append(f"COALESCE(NULLIF(TRIM(CAST(`{c}` AS STRING)), ''), 'Missing') AS c_{c}")
    inner = "SELECT " + ", ".join(parts) + " FROM __THIS__"
    if not spec["derived"]:
        return inner
    der = ", ".join(f"{expr} AS n_{name}" for name, expr in spec["derived"].items())
    return f"SELECT *, {der} FROM ({inner})"


def numeric_names(spec):
    return [f"n_{c}" for c in spec["numeric"]] + [f"n_{k}" for k in spec["derived"]]


def build_feature_pipeline(spec: dict) -> Pipeline:
    num = numeric_names(spec)
    imp = [f"i_{c[2:]}" for c in num]
    miss = [f"m_{c}" for c in spec["numeric"]]
    cat = [f"c_{c}" for c in spec["categorical"]]
    idx = [f"x_{c}" for c in spec["categorical"]]
    ohe = [f"o_{c}" for c in spec["categorical"]]
    stages = [SQLTransformer(statement=prep_sql(spec)),
              Imputer(inputCols=num, outputCols=imp, strategy="median")]
    if cat:
        stages += [StringIndexer(inputCols=cat, outputCols=idx, handleInvalid="keep",
                                 stringOrderType="frequencyDesc"),
                   OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid="keep", dropLast=True)]
    stages += [VectorAssembler(inputCols=imp + miss + ohe, outputCol="features_lr", handleInvalid="keep"),
               VectorAssembler(inputCols=imp + miss + idx, outputCol="features_tree", handleInvalid="keep")]
    return Pipeline(stages=stages)


def max_categories(feature_model: PipelineModel) -> int:
    for s in feature_model.stages:
        if s.__class__.__name__ == "StringIndexerModel":
            return max(len(a) for a in s.labelsArray) + 1   # +1 for the "keep" bucket
    return 2


def slot_names(df: DataFrame, vec_col: str):
    """Names of the vector slots, from the ML attribute metadata (no data scan)."""
    meta = df.schema[vec_col].metadata.get("ml_attr", {})
    attrs = []
    for kind in ("numeric", "binary", "nominal"):
        attrs += meta.get("attrs", {}).get(kind, [])
    names = [None] * meta.get("num_attrs", len(attrs))
    for a in attrs:
        names[a["idx"]] = a.get("name", f"slot_{a['idx']}")
    return [n if n is not None else f"slot_{i}" for i, n in enumerate(names)]


# --------------------------------------------------------------------------------------------
# Models (W3)
# --------------------------------------------------------------------------------------------
def make_lr(params: dict, weight_col=None):
    lr = LogisticRegression(featuresCol="features_lr", labelCol="label", maxIter=100,
                            standardization=True, elasticNetParam=0.0,
                            regParam=float(params.get("regParam", 0.0)))
    if weight_col:
        lr.setWeightCol(weight_col)
    return lr


def make_gbt(params: dict, max_bins: int, weight_col=None):
    gbt = GBTClassifier(featuresCol="features_tree", labelCol="label", seed=SEED,
                        maxDepth=int(params.get("maxDepth", 5)), maxIter=int(params.get("maxIter", 50)),
                        stepSize=float(params.get("stepSize", 0.1)), subsamplingRate=0.8,
                        maxBins=max(32, max_bins))
    if weight_col:
        gbt.setWeightCol(weight_col)
    return gbt


LR_GRID = [{"regParam": r} for r in (0.0, 1e-4, 1e-3, 1e-2)]
GBT_GRID = [{"maxDepth": d, "maxIter": i} for d in (4, 6) for i in (40, 80)]


def add_score(pred: DataFrame, threshold=THRESHOLD) -> DataFrame:
    """p_approve = P(label = 1); prediction recomputed from it so every model uses the same rule."""
    return (pred.withColumn("p_approve", vector_to_array("probability").getItem(1))
                .withColumn("prediction", (F.col("p_approve") >= F.lit(threshold)).cast("int")))


def overall_metrics(scored: DataFrame, label_col="label", score_col="p_approve", pred_col="prediction") -> dict:
    """AUC, PR-AUC, accuracy, F1 (approval class), F1 (denial class), on one aggregated row."""
    ev = BinaryClassificationEvaluator(labelCol=label_col, rawPredictionCol=score_col)
    auc = ev.setMetricName("areaUnderROC").evaluate(scored)
    pr_auc = ev.setMetricName("areaUnderPR").evaluate(scored)
    y, p = F.col(label_col).cast("int"), F.col(pred_col).cast("int")
    r = scored.agg(F.count(F.lit(1)).alias("n"),
                   F.sum(((y == 1) & (p == 1)).cast("long")).alias("tp"),
                   F.sum(((y == 0) & (p == 1)).cast("long")).alias("fp"),
                   F.sum(((y == 0) & (p == 0)).cast("long")).alias("tn"),
                   F.sum(((y == 1) & (p == 0)).cast("long")).alias("fn")).collect()[0]
    return {"n": r.n, "auc": auc, "pr_auc": pr_auc, **_from_counts(r.tp, r.fp, r.tn, r.fn)}


def _from_counts(tp, fp, tn, fn) -> dict:
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    prec0 = tn / (tn + fn) if tn + fn else None
    rec0 = tn / (tn + fp) if tn + fp else None
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if prec0 and rec0 else 0.0
    return {"accuracy": (tp + tn) / n if n else None, "precision": prec, "recall": rec, "f1": f1,
            "f1_denial": f1_0, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def majority_baseline(df: DataFrame, label_col="label") -> dict:
    """Predict 'approve' for everyone. Shows how much the models add over the 86% base rate."""
    r = df.agg(F.count(F.lit(1)).alias("n"), F.sum(F.col(label_col).cast("long")).alias("pos")).collect()[0]
    m = _from_counts(r.pos, r.n - r.pos, 0, 0)
    return {"n": r.n, "auc": 0.5, "pr_auc": r.pos / r.n, **m}


# --------------------------------------------------------------------------------------------
# Reweighing (W6): w(g, y) = P(g) * P(y) / P(g, y), computed on the training rows only
# --------------------------------------------------------------------------------------------
def reweighing_weights(train: DataFrame, group_col="race_ethnicity", label_col="label") -> DataFrame:
    total = train.count()
    g = train.groupBy(group_col).agg(F.count(F.lit(1)).alias("n_g"))
    y = train.groupBy(label_col).agg(F.count(F.lit(1)).alias("n_y"))
    gy = train.groupBy(group_col, label_col).agg(F.count(F.lit(1)).alias("n_gy"))
    return (gy.join(g, group_col).join(y, label_col)
              .withColumn("weight", (F.col("n_g") * F.col("n_y")) / (F.col("n_gy") * F.lit(total)))
              .select(group_col, label_col, "n_gy", "weight"))


def apply_weights(df: DataFrame, weights: DataFrame, group_col="race_ethnicity", label_col="label") -> DataFrame:
    return df.join(F.broadcast(weights.select(group_col, label_col, "weight")),
                   [group_col, label_col], "left").fillna({"weight": 1.0})


# --------------------------------------------------------------------------------------------
# IO, paths, timing
# --------------------------------------------------------------------------------------------
class Paths:
    """All GCS paths, from disparity_lib.BUCKET (config/config.yaml): silver/, silver_sample_100k/,
    silver_sample_1m/, silver_variants/variant=X/, gold/, models/, benchmarks/.
    Smoke runs write under gold/_smoke, models/_smoke and benchmarks/_smoke (Phase 1 convention).
    --root (or the HMDA_BUCKET env var that disparity_lib reads) overrides the bucket for local tests."""

    def __init__(self, root=None, smoke=False):
        base = (root or L.BUCKET).rstrip("/")
        self.base = base
        self.silver = f"{base}/silver"
        self.variant_tpl = base + "/silver_variants/variant={v}"
        self.sample_100k = f"{base}/silver_sample_100k"     # 29,915 rows after the cohort filters
        self.sample_1m = f"{base}/silver_sample_1m"         # 1,001,223 rows, seed 42
        sfx = "/_smoke" if smoke else ""
        self.gold = f"{base}/gold{sfx}"
        self.models = f"{base}/models{sfx}"
        self.bench = f"{base}/benchmarks{sfx}"

    def variant(self, v):
        return self.variant_tpl.format(v=v)

    def main_input(self, smoke):
        return self.sample_100k if smoke else self.silver

    def tune_input(self, smoke):
        return self.sample_100k if smoke else self.sample_1m


def base_args(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke",
                    help="smoke = 100K sample, writes gold/_smoke and models/_smoke; full = full Silver")
    ap.add_argument("--root", default=None, help="override bucket root, e.g. file:///tmp/hmda (local tests)")
    ap.add_argument("--run-label", default="", help="free text stored with timings (cluster size etc.)")
    return ap


def spark_session(app: str) -> SparkSession:
    return SparkSession.builder.appName(app).getOrCreate()


def load_variant(spark: SparkSession, paths, v: str, smoke: bool) -> DataFrame:
    """Phase 1 cohort variant. Full mode reads silver_variants/variant=X; smoke mode re-applies the
    variant rule to the 100K sample, exactly as disparity_lib.read_silver does in smoke mode."""
    if not smoke:
        return load_silver(spark, paths.variant(v))
    df = load_silver(spark, paths.sample_100k)
    if v == "A":
        return df.filter(~F.col("debt_to_income_ratio").isin("NA", "Exempt", "Missing"))
    if v == "B":
        return df.filter(~F.col("derived_race").isin("Race Not Available", "Free Form Text Only", "Missing"))
    if v == "C":
        inc = F.when(F.isnan("income"), None).otherwise(F.col("income"))
        amt = F.when(F.isnan("loan_amount"), None).otherwise(F.col("loan_amount"))
        return df.filter(~(F.coalesce(inc > L.VARIANT_C_INCOME_MAX, F.lit(False))
                           | F.coalesce(amt > L.VARIANT_C_LOAN_AMOUNT_MAX, F.lit(False))))
    raise ValueError(v)


def load_silver(spark: SparkSession, path: str) -> DataFrame:
    df = spark.read.parquet(path)
    df = df.withColumn("source_year", F.col("source_year").cast("int")) \
           .withColumn("label", F.col("label").cast("int"))
    if "race_ethnicity" not in df.columns:
        df = L.add_race_ethnicity(df)
    return df


def save_table(df: DataFrame, gold: str, name: str, csv=True, partition_by=None, mode="overwrite"):
    """Small result tables: one Parquet file plus a CSV copy under <gold>/_csv/<name> (same layout and
    CSV quoting as disparity_lib.write_table). Row-level tables: csv=False, partitioned."""
    if partition_by is None and csv:
        df = df.coalesce(1)
    w = df.write.mode(mode)
    if partition_by:
        w = w.partitionBy(partition_by)
    w.parquet(f"{gold}/{name}")
    if csv:
        (df.coalesce(1).write.mode("overwrite").option("header", True)
           .option("quote", "\"").option("escape", "\"").csv(f"{gold}/_csv/{name}"))
    print(f"[write] {gold}/{name}")


def rows_to_df(spark: SparkSession, rows: list) -> DataFrame:
    """Small metric dicts -> DataFrame (all values stored as double/string for a stable schema)."""
    keys = sorted({k for r in rows for k in r})
    clean = [{k: (None if r.get(k) is None else (str(r[k]) if isinstance(r[k], str) else float(r[k])))
              for k in keys} for r in rows]
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType
    types = {k: (StringType() if any(isinstance(r.get(k), str) for r in rows) else DoubleType()) for k in keys}
    schema = StructType([StructField(k, types[k], True) for k in keys])
    return spark.createDataFrame([tuple(r[k] for k in keys) for r in clean], schema)


def write_text(spark: SparkSession, path: str, text: str):
    """Write one small text file (JSON) to GCS or local through the Hadoop FileSystem API."""
    jvm = spark._jvm
    p = jvm.org.apache.hadoop.fs.Path(path)
    fs = p.getFileSystem(spark._jsc.hadoopConfiguration())
    out = fs.create(p, True)
    out.write(bytearray(text.encode("utf-8")))
    out.close()


def read_text(spark: SparkSession, path: str) -> str:
    return "\n".join(r.value for r in spark.read.text(path).collect())


def cluster_info(spark: SparkSession) -> dict:
    conf = spark.sparkContext.getConf()
    return {"executor_instances": conf.get("spark.executor.instances", "dynamic"),
            "executor_cores": conf.get("spark.executor.cores", ""),
            "default_parallelism": spark.sparkContext.defaultParallelism}


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = round(time.time() - self.t0, 2)


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, default=str)   # keep insertion order (feature order matters)
