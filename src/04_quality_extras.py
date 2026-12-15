import sys
import time
from datetime import datetime, timezone
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("04_quality_extras").getOrCreate()
spark.conf.set("spark.sql.shuffle.partitions", "64")

BUCKET = "gs://example-project-hmda"
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
RUN_TS = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
timings = []

def stamp(name, t0):
    secs = round(time.time() - t0, 1)
    timings.append((name, WORKERS, secs, RUN_TS))
    print(f"[timing] {name}: {secs}s", flush=True)

# ---- 1) exact full-row duplicates in Bronze (the 99 original columns only) ----
t0 = time.time()
bronze = spark.read.parquet(f"{BUCKET}/bronze")
META = {"source_year", "source_file", "ingest_timestamp", "row_id"}
orig_cols = [c for c in bronze.columns if c not in META]
print(len(orig_cols), "original columns used for the duplicate check", flush=True)

key = F.sha2(F.concat_ws("\u001f", *[F.coalesce(F.col(c), F.lit("<NULL>")) for c in orig_cols]), 256)
per_hash = bronze.select("source_year", key.alias("h")).groupBy("source_year", "h").count()
dups = (
    per_hash.groupBy("source_year")
    .agg(
        F.sum("count").alias("rows"),
        F.count("*").alias("distinct_rows"),
        F.sum(F.when(F.col("count") > 1, F.col("count")).otherwise(0)).alias("rows_in_duplicate_groups"),
    )
    .withColumn("duplicate_rows", F.col("rows") - F.col("distinct_rows"))
    .withColumn("duplicate_share", F.col("duplicate_rows") / F.col("rows"))
    .orderBy("source_year")
)
dups.coalesce(1).write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/duplicates")
spark.read.parquet(f"{BUCKET}/gold/audit/duplicates").orderBy("source_year").show(truncate=False)
stamp("duplicates", t0)

# ---- 2) null / NA / Exempt rates for every Silver column ----
t0 = time.time()
s = spark.read.parquet(f"{BUCKET}/silver")
dtypes = dict(s.dtypes)
aggs = [F.count("*").alias("__rows")]
for c in s.columns:
    aggs.append(F.avg(F.col(c).isNull().cast("double")).alias(f"{c}__null"))
    if dtypes[c] == "string":
        aggs.append(F.avg((F.col(c) == "NA").cast("double")).alias(f"{c}__na"))
        aggs.append(F.avg((F.col(c) == "Exempt").cast("double")).alias(f"{c}__exempt"))
        aggs.append(F.avg((F.col(c) == "1111").cast("double")).alias(f"{c}__code1111"))
        aggs.append(F.avg((F.col(c) == "Missing").cast("double")).alias(f"{c}__missing_cat"))

row = s.agg(*aggs).first().asDict()
out = [
    (
        c,
        dtypes[c],
        row[f"{c}__null"],
        row.get(f"{c}__na"),
        row.get(f"{c}__exempt"),
        row.get(f"{c}__code1111"),
        row.get(f"{c}__missing_cat"),
    )
    for c in s.columns
]
schema = (
    "column string, type string, null_rate double, na_rate double, exempt_rate double, "
    "code1111_rate double, missing_category_rate double"
)
spark.createDataFrame(out, schema).coalesce(1).write.mode("overwrite").parquet(f"{BUCKET}/gold/audit/null_rates")
spark.read.parquet(f"{BUCKET}/gold/audit/null_rates").orderBy(F.desc("null_rate")).show(20, truncate=False)
stamp("null_rates", t0)

spark.createDataFrame(timings, ["stage", "workers", "seconds", "run_ts"]) \
    .coalesce(1).write.mode("append").option("header", "true").csv(f"{BUCKET}/benchmarks/etl_timings")

print("QUALITY EXTRAS DONE", flush=True)
