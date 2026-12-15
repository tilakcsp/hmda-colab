import sys, time
from datetime import datetime, timezone
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("02_silver").getOrCreate()
BUCKET = "gs://example-project-hmda"
SAMPLE_ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
OUT_NAME = sys.argv[2] if len(sys.argv) > 2 else "silver_sample_100k"
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
SEED = 42
RUN_TS = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
t0 = time.time()

# 1) fixed-seed random sample of Bronze
bronze = spark.read.parquet(f"{BUCKET}/bronze")
total = bronze.count()
frac = min(1.0, SAMPLE_ROWS / total)
df = bronze.sample(withReplacement=False, fraction=frac, seed=SEED).cache()
print("bronze rows:", total, "| sample rows:", df.count(), flush=True)

# 2) trim strings, cast numerics (blank/NA/Exempt kept as an explicit status)
df = df.select([F.trim(F.col(c)).alias(c) if t == "string" else F.col(c) for c, t in df.dtypes])
STATUS_COLS = ["income", "loan_amount", "combined_loan_to_value_ratio"]
NUMERIC = STATUS_COLS + ["tract_population", "tract_minority_population_percent",
    "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units"]
for c in STATUS_COLS:
    s = F.col(c)
    df = df.withColumn(c + "_status",
        F.when(s.isNull() | (s == ""), "Missing")
         .when(F.upper(s) == "NA", "NA")
         .when(F.upper(s) == "EXEMPT", "Exempt")
         .when(F.expr(f"try_cast(`{c}` as double)").isNotNull(), "Reported")
         .otherwise("Other"))
for c in NUMERIC:
    df = df.withColumn(c, F.expr(f"try_cast(`{c}` as double)"))

# 3) normalize codes: key categoricals get an explicit 'Missing' category
CATS = ["derived_race", "derived_ethnicity", "derived_sex", "debt_to_income_ratio",
        "loan_type", "loan_purpose", "lien_status", "total_units",
        "open_end_line_of_credit", "business_or_commercial_purpose",
        "construction_method", "occupancy_type", "derived_dwelling_category",
        "derived_loan_product_type"]
for c in CATS:
    df = df.withColumn(c, F.coalesce(F.col(c), F.lit("Missing")))
df = df.withColumn("action_taken", F.col("action_taken").cast("int"))

# 4) cohort filters in the proposal order, with row counts at each step
steps = [
    ("1_home_purchase",     F.col("loan_purpose") == "1"),
    ("2_first_lien",        F.col("lien_status") == "1"),
    ("3_one_to_four_units", F.col("total_units").isin("1", "2", "3", "4")),
    ("4_closed_end",        F.col("open_end_line_of_credit") == "2"),
    ("5_non_business",      F.col("business_or_commercial_purpose") == "2"),
    ("6_action_1_2_3",      F.col("action_taken").isin(1, 2, 3)),
]
cur = df
n_prev = cur.count()
log = [("0_sampled_rows", n_prev, n_prev, 0)]
for name, cond in steps:
    cur = cur.filter(cond)
    n = cur.count()
    log.append((name, n_prev, n, n_prev - n))
    n_prev = n

# 5) label: 1 = originated / approved-not-accepted, 0 = denied
silver = (cur.withColumn("label", F.when(F.col("action_taken").isin(1, 2), 1).otherwise(0))
             .drop("source_file", "ingest_timestamp"))

# 6) write sample + filter log + column list
silver.coalesce(2).write.mode("overwrite").parquet(f"{BUCKET}/{OUT_NAME}")
lf = spark.createDataFrame(log, ["step", "rows_in", "rows_out", "rows_excluded"])
lf.coalesce(1).write.mode("overwrite").option("header", "true") \
  .csv(f"{BUCKET}/gold/audit/filter_log_{OUT_NAME}")
out = spark.read.parquet(f"{BUCKET}/{OUT_NAME}")
spark.createDataFrame(out.dtypes, ["column", "type"]).coalesce(1).write \
  .mode("overwrite").option("header", "true") \
  .csv(f"{BUCKET}/gold/audit/silver_columns_{OUT_NAME}")

secs = round(time.time() - t0, 1)
spark.createDataFrame([("silver_" + OUT_NAME, WORKERS, secs, RUN_TS)],
                      ["stage", "workers", "seconds", "run_ts"]) \
     .coalesce(1).write.mode("append").option("header", "true") \
     .csv(f"{BUCKET}/benchmarks/etl_timings")

# 7) summary
lf.show(truncate=False)
print("silver rows:", out.count(), "| columns:", len(out.columns), "| seconds:", secs, flush=True)
out.groupBy("label").count().show()
out.groupBy("source_year", "label").count().orderBy("source_year", "label").show()
out.groupBy("derived_race").count().orderBy(F.desc("count")).show(truncate=False)
print("SILVER SAMPLE DONE", flush=True)
