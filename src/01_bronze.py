import sys, time
from datetime import datetime, timezone
from pyspark.sql import SparkSession, functions as F, types as T

spark = SparkSession.builder.appName("01_bronze").getOrCreate()
BUCKET = "gs://example-project-hmda"
YEARS = [2022, 2023, 2024, 2025]
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
INGEST_TS = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

# 1) real header of each year (saved by the download step); compare across years
headers = {}
for y in YEARS:
    line = spark.read.text(f"{BUCKET}/landing/_manifest/{y}_header.txt").first()[0]
    headers[y] = line.strip().split("|")
    print(y, len(headers[y]), "columns", flush=True)
base = headers[2025]
for y in YEARS:
    print(y, "same as 2025:", headers[y] == base,
          "| only in", y, ":", sorted(set(headers[y]) - set(base)),
          "| only in 2025:", sorted(set(base) - set(headers[y])), flush=True)

# 2) read each year with an explicit all-string schema, add metadata columns
def read_year(y):
    schema = T.StructType([T.StructField(c, T.StringType(), True) for c in headers[y]])
    df = (spark.read.option("sep", "|").option("header", "true")
          .option("quote", "").schema(schema)
          .csv(f"{BUCKET}/landing/year={y}/{y}_public_lar_pipe.txt"))
    return (df.withColumn("source_year", F.lit(y))
              .withColumn("source_file", F.input_file_name())
              .withColumn("ingest_timestamp", F.lit(INGEST_TS))
              .withColumn("row_id", F.concat_ws("_", F.lit(str(y)),
                          F.monotonically_increasing_id().cast("string"))))

bronze = None
for y in YEARS:
    d = read_year(y)
    bronze = d if bronze is None else bronze.unionByName(d, allowMissingColumns=True)
print(len(bronze.columns), "columns in bronze", flush=True)

# 3) write partitioned snappy Parquet
t0 = time.time()
(bronze.write.mode("overwrite").option("compression", "snappy")
       .partitionBy("source_year").parquet(f"{BUCKET}/bronze"))
secs = round(time.time() - t0, 1)
print("bronze write seconds:", secs, flush=True)

# 4) log the stage timing for the benchmarks folder
(spark.createDataFrame([("bronze_write", WORKERS, secs, INGEST_TS)],
                       ["stage", "workers", "seconds", "run_ts"])
      .coalesce(1).write.mode("append").option("header", "true")
      .csv(f"{BUCKET}/benchmarks/etl_timings"))

# 5) reconcile with the manifest
b = spark.read.parquet(f"{BUCKET}/bronze")
bc = b.groupBy("source_year").count().withColumnRenamed("count", "bronze_rows")
m = (spark.read.option("header", "true").csv(f"{BUCKET}/landing/_manifest/manifest.csv")
       .select(F.col("year").cast("int").alias("source_year"),
               F.col("row_count").cast("long").alias("manifest_rows")))
chk = (bc.join(m, "source_year")
         .withColumn("match", F.col("bronze_rows") == F.col("manifest_rows"))
         .orderBy("source_year"))
chk.show(truncate=False)
assert chk.filter(~F.col("match")).count() == 0, "Row counts do NOT match the manifest!"
print("Bronze reconciles with the manifest", flush=True)
