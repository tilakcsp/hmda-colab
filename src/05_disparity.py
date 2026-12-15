"""
05_disparity.py - Q7 descriptive disparity analysis (plan notebook "03_disparity").

Approval rate by group for race_ethnicity (reference NH White), derived_race (White),
derived_ethnicity (Not Hispanic or Latino) and derived_sex (Male), overall and by year,
with group sizes, gap vs reference + 95% CI, AIR + 95% CI, and the minimum group size rule.

Output: gold/disparity_descriptive (Parquet) + gold/_csv/disparity_descriptive (CSV)
        benchmarks/analysis_timings (one record)

Run:  gcloud dataproc jobs submit pyspark src/05_disparity.py --cluster=hmda-cluster \
        --region=us-central1 --py-files=src/disparity_lib.py -- --mode full
Caution: measures approval-rate disparities only; not evidence of unlawful discrimination.
"""
import argparse
import time

from pyspark.sql import SparkSession, functions as F

import disparity_lib as L


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    return ap


def run(spark, args):

    t0 = time.time()
    df = L.read_silver(spark, args.mode, "full")
    n_in = df.count()
    print(f"[read] mode={args.mode} rows={n_in}")

    res = L.descriptive_disparity(df, "full")
    L.write_table(res, args.mode, "disparity_descriptive")

    # acceptance print: primary table, all years (small)
    show = (spark.read.parquet(L.gold_path(args.mode, "disparity_descriptive"))
            .filter((F.col("year") == "All") & F.col("dimension").isin("race_ethnicity", "derived_sex"))
            .select("dimension", "group", "n", F.round("approval_rate", 4).alias("rate"),
                    F.round("gap", 4).alias("gap"), F.round("gap_ci_low", 4).alias("ci_lo"),
                    F.round("gap_ci_high", 4).alias("ci_hi"), F.round("air", 3).alias("air"),
                    "size_flag")
            .orderBy("dimension", F.desc("n")))
    show.show(30, truncate=False)

    # self-check: every dimension sums to the same total as the input
    chk = (spark.read.parquet(L.gold_path(args.mode, "disparity_descriptive"))
           .filter(F.col("year") == "All").groupBy("dimension").agg(F.sum("n").alias("n")))
    bad = chk.filter(F.col("n") != n_in).count()
    print(f"[check] dimension totals equal input rows: {'PASS' if bad == 0 else 'FAIL'}")
    if bad:
        raise SystemExit("dimension totals do not match input row count")

    L.log_timing(spark, args.mode, "Q7_descriptive", "full", time.time() - t0, n_in)


def main(argv=None):
    args = parser().parse_args(argv)
    spark = SparkSession.builder.appName(f"05_disparity_{args.mode}").getOrCreate()
    run(spark, args)
    spark.stop()


if __name__ == "__main__":
    main()
