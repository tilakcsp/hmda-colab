import sys, time
from datetime import datetime, timezone
from functools import reduce
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("03_silver_full").getOrCreate()
spark.conf.set("spark.sql.shuffle.partitions", "64")
BUCKET = "gs://example-project-hmda"
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SEED = 42
YEAR_MIN, YEAR_MAX = 2022, 2025
P_TRIM = 0.99                                                              # variant C
RACE_UNKNOWN = ["Race Not Available", "Free Form Text Only", "Missing"]    # variant B
DTI_DROP = ["NA", "Exempt", "Missing"]                                     # variant A
SAMPLE_1M = 1000000
RUN_TS = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
timings = []
def stamp(name, t0):
    secs = round(time.time() - t0, 1)
    timings.append((name, WORKERS, secs, RUN_TS))
    print(f"[timing] {name}: {secs}s", flush=True)

# ---------- same Silver rules as the 100K sample, applied to ALL of Bronze ----------
bronze = spark.read.parquet(f"{BUCKET}/bronze")
df = bronze.select([F.trim(F.col(c)).alias(c) if t == "string" else F.col(c)
                    for c, t in bronze.dtypes])
STATUS_COLS = ["income", "loan_amount", "combined_loan_to_value_ratio"]
NUMERIC = STATUS_COLS + ["tract_population", "tract_minority_population_percent",
    "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units"]
for c in STATUS_COLS:
    s_ = F.col(c)
    df = df.withColumn(c + "_status",
        F.when(s_.isNull() | (s_ == ""), "Missing")
         .when(F.upper(s_) == "NA", "NA")
         .when(F.upper(s_) == "EXEMPT", "Exempt")
         .when(F.expr(f"try_cast(`{c}` as double)").isNotNull(), "Reported")
         .otherwise("Other"))
for c in NUMERIC:
    df = df.withColumn(c, F.expr(f"try_cast(`{c}` as double)"))
CATS = ["derived_race", "derived_ethnicity", "derived_sex", "debt_to_income_ratio",
        "loan_type", "loan_purpose", "lien_status", "total_units",
        "open_end_line_of_credit", "business_or_commercial_purpose",
        "construction_method", "occupancy_type", "derived_dwelling_category",
        "derived_loan_product_type"]
for c in CATS:
    df = df.withColumn(c, F.coalesce(F.col(c), F.lit("Missing")))
df = df.withColumn("action_taken", F.col("action_taken").cast("int"))

# ---------- validation checks (first failing check = reason code) ----------
yr = F.col("activity_year").cast("int")
df = df.withColumn("reject_reason",
    F.when(F.col("lei").isNull() | (F.col("lei") == ""), "missing_lei")
     .when(yr.isNull() | (yr < YEAR_MIN) | (yr > YEAR_MAX), "year_out_of_range")
     .when(F.col("action_taken").isNull() | ~F.col("action_taken").between(1, 8), "bad_action_code")
     .when(F.col("loan_amount").isNull() | (F.col("loan_amount") <= 0), "bad_loan_amount"))

# ---------- cohort filters in proposal order; stage_ord = first step a row fails ----------
COHORT = [
    ("1_home_purchase",     F.col("loan_purpose") == "1"),
    ("2_first_lien",        F.col("lien_status") == "1"),
    ("3_one_to_four_units", F.col("total_units").isin("1", "2", "3", "4")),
    ("4_closed_end",        F.col("open_end_line_of_credit") == "2"),
    ("5_non_business",      F.col("business_or_commercial_purpose") == "2"),
    ("6_action_1_2_3",      F.col("action_taken").isin(1, 2, 3)),
]
KEPT = len(COHORT) + 1
stage = F.when(F.col("reject_reason").isNotNull(), 0)
for i, (_, cond) in enumerate(COHORT, start=1):
    stage = stage.when(~F.coalesce(cond, F.lit(False)), i)
df = df.withColumn("stage_ord", stage.otherwise(KEPT))
STEP_NAMES = ["0_validation"] + [n for n, _ in COHORT]

# ---------- 1) counts by year x demographic group x stage (one scan), then reconcile ----------
t0 = time.time()
fine = (df.groupBy("source_year", "derived_race", "derived_ethnicity", "derived_sex", "stage_ord")
          .count().withColumnRenamed("count", "n").cache())
fine.count()
stamp("silver_full_counts", t0)

raw = bronze.groupBy("source_year").count().withColumnRenamed("count", "raw_rows")
by_year = fine.groupBy("source_year").agg(
    F.sum(F.when(F.col("stage_ord") == 0, F.col("n")).otherwise(0)).alias("rejected"),
    F.sum(F.when((F.col("stage_ord") > 0) & (F.col("stage_ord") < KEPT), F.col("n")).otherwise(0)).alias("excluded"),
    F.sum(F.when(F.col("stage_ord") == KEPT, F.col("n")).otherwise(0)).alias("accepted"))
manifest = (spark.read.option("header", "true").csv(f"{BUCKET}/landing/_manifest/manifest.csv")
              .select(F.col("year").cast("int").alias("source_year"),
                      F.col("row_count").cast("long").alias("manifest_rows")))
recon = (raw.join(by_year, "source_year").join(manifest, "source_year")
           .withColumn("ok", (F.col("raw_rows") == F.col("accepted") + F.col("rejected") + F.col("excluded"))
                             & (F.col("raw_rows") == F.col("manifest_rows")))
           .orderBy("source_year"))
recon.show(truncate=False)
recon.coalesce(1).write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/reconciliation")
assert recon.filter(~F.col("ok")).count() == 0, "RECONCILIATION FAILED"
print("RECONCILIATION PASSED", flush=True)

dims = [("all", F.lit("all")), ("derived_race", F.col("derived_race")),
        ("derived_ethnicity", F.col("derived_ethnicity")), ("derived_sex", F.col("derived_sex"))]
parts = []
for gtype, gcol in dims:
    g = fine.groupBy("source_year", F.lit(gtype).alias("group_type"),
                     gcol.alias("group_value"), "stage_ord").agg(F.sum("n").alias("n"))
    for k, name in enumerate(STEP_NAMES):
        parts.append(g.groupBy("source_year", "group_type", "group_value").agg(
            F.sum(F.when(F.col("stage_ord") >= k, F.col("n")).otherwise(0)).alias("rows_in"),
            F.sum(F.when(F.col("stage_ord") > k, F.col("n")).otherwise(0)).alias("rows_out"),
            F.sum(F.when(F.col("stage_ord") == k, F.col("n")).otherwise(0)).alias("rows_excluded"))
            .withColumn("step", F.lit(name)))
filter_log = reduce(lambda a, b: a.unionByName(b), parts)
filter_log.coalesce(1).write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/filter_log")
(spark.read.parquet(f"{BUCKET}/gold/audit/filter_log").filter(F.col("group_type") == "all")
   .groupBy("step").agg(F.sum("rows_in").alias("rows_in"), F.sum("rows_out").alias("rows_out"),
                        F.sum("rows_excluded").alias("rows_excluded"))
   .orderBy("step").show(truncate=False))

# ---------- 2) rejected table (reason codes) ----------
(df.filter(F.col("stage_ord") == 0)
   .select("row_id", "source_year", "reject_reason", "lei", "activity_year", "action_taken", "loan_amount")
   .write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/rejected"))
by_year.orderBy("source_year").show()

# ---------- 3) full Silver, partitioned by year ----------
t0 = time.time()
silver = (df.filter(F.col("stage_ord") == KEPT)
            .withColumn("label", F.when(F.col("action_taken").isin(1, 2), 1).otherwise(0))
            .drop("source_file", "ingest_timestamp", "reject_reason", "stage_ord"))
(silver.repartition(16, "source_year", "row_id").write.mode("overwrite")
       .partitionBy("source_year").parquet(f"{BUCKET}/silver"))
stamp("silver_full_write", t0)
s = spark.read.parquet(f"{BUCKET}/silver")
n_silver = s.count()
n_expected = by_year.agg(F.sum("accepted")).first()[0]
assert n_silver == n_expected, f"Silver rows {n_silver} != accepted {n_expected}"
print("SILVER rows:", n_silver, "| columns:", len(s.columns), flush=True)
spark.createDataFrame(s.dtypes, ["column", "type"]).coalesce(1).write.mode("overwrite") \
     .option("header", "true").csv(f"{BUCKET}/gold/audit/silver_columns")

# ---------- 4) missingness report by demographic group ----------
t0 = time.time()
s2 = s.withColumn("dti_status", F.when(F.col("debt_to_income_ratio").isin("NA", "Exempt", "Missing"),
                                       F.col("debt_to_income_ratio")).otherwise("Reported"))
FIELDS = ["income_status", "loan_amount_status", "combined_loan_to_value_ratio_status", "dti_status"]
aggs = [F.count("*").alias("rows")]
for f in FIELDS:
    for v in ["NA", "Exempt", "Missing"]:
        aggs.append(F.avg((F.col(f) == v).cast("double")).alias(f"{f}__share_{v}"))
miss = reduce(lambda a, b: a.unionByName(b),
              [s2.groupBy(F.lit(gt).alias("group_type"), gc.alias("group_value")).agg(*aggs) for gt, gc in dims])
miss.coalesce(1).write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/missingness_report")
(spark.read.parquet(f"{BUCKET}/gold/audit/missingness_report").filter(F.col("group_type") == "derived_race")
   .select("group_value", "rows", "income_status__share_NA", "dti_status__share_NA",
           "dti_status__share_Exempt", "dti_status__share_Missing").show(truncate=False))
stamp("missingness_report", t0)

# ---------- 5) variants A, B, C ----------
t0 = time.time()
q = s.approxQuantile(["income", "loan_amount"], [P_TRIM], 0.001)
p_inc, p_loan = q[0][0], q[1][0]
print("trim thresholds | income:", p_inc, "| loan_amount:", p_loan, flush=True)
variants = {
    "A": s.filter(~F.col("debt_to_income_ratio").isin(*DTI_DROP)),
    "B": s.filter(~F.col("derived_race").isin(*RACE_UNKNOWN)),
    "C": s.filter((F.col("income").isNull() | (F.col("income") <= p_inc)) & (F.col("loan_amount") <= p_loan)),
}
counts = [("silver", n_silver, 0)]
for name, v in variants.items():
    path = f"{BUCKET}/silver_variants/variant={name}"
    v.repartition(8, "source_year", "row_id").write.mode("overwrite").partitionBy("source_year").parquet(path)
    n = spark.read.parquet(path).count()
    counts.append((f"variant_{name}", n, n_silver - n))
stamp("variants_ABC", t0)

# ---------- 6) 1M sample drawn from full Silver ----------
t0 = time.time()
frac = min(1.0, SAMPLE_1M / n_silver)
s.sample(False, frac, seed=SEED).repartition(8).write.mode("overwrite").parquet(f"{BUCKET}/silver_sample_1m")
n1 = spark.read.parquet(f"{BUCKET}/silver_sample_1m").count()
counts.append(("silver_sample_1m", n1, n_silver - n1))
stamp("sample_1m", t0)

vc = spark.createDataFrame(counts, ["dataset", "rows", "removed_vs_silver"])
vc.coalesce(1).write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/variant_counts")
vc.show(truncate=False)

spark.createDataFrame(timings, ["stage", "workers", "seconds", "run_ts"]) \
     .coalesce(1).write.mode("append").option("header", "true").csv(f"{BUCKET}/benchmarks/etl_timings")
print("SILVER FULL DONE", flush=True)
