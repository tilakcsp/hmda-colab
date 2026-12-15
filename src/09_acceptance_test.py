"""
09_acceptance_test.py - Phase 1 -> Phase 2 acceptance test (plan: Qichang, first hour of Nov 29).

Checks, with built-in Spark functions only (no UDF, no collect of row data):
  1. Full Silver and variants A, B, C load without errors.
  2. Row counts equal the verified counts from the Nov 26 Silver run (data_dictionary.md section 8).
  3. label, row_id, source_year and the audit columns exist; label is only 0/1; row_id is unique.
  4. race_ethnicity can be built with disparity_lib.add_race_ethnicity() and has no nulls.
  5. The Phase 1 gold tables exist and are non-empty.

gcloud dataproc jobs submit pyspark src/09_acceptance_test.py --cluster=hmda-cluster \
  --region=us-central1 --py-files=src/disparity_lib.py
Expected last line: ACCEPTANCE TEST: PASS
"""
from pyspark.sql import SparkSession, functions as F

import disparity_lib as L

EXPECTED = {"full": 15782095, "A": 15578130, "B": 13459300, "C": 15525116}
REQUIRED_COLS = ["row_id", "source_year", "label", "action_taken", "lei", "derived_race",
                 "derived_ethnicity", "derived_sex", "income", "loan_amount",
                 "debt_to_income_ratio", "state_code"]
GOLD_TABLES = ["disparity_descriptive", "adjusted_results", "adjusted_model_fit",
               "adjusted_lender_comparison", "top_lenders", "sensitivity_disparity",
               "sensitivity_disparity_detail_descriptive", "sensitivity_disparity_detail_adjusted",
               "sensitivity_disparity_model_fit"]


def main():
    spark = SparkSession.builder.appName("09_acceptance_test").getOrCreate()
    fails = []

    for v, n_exp in EXPECTED.items():
        path = L.SILVER_FULL if v == "full" else L.SILVER_VARIANT.format(v=v)
        try:
            df = spark.read.parquet(path)
        except Exception as e:  # noqa: BLE001 - report and continue
            fails.append(f"{v}: cannot read {path}: {e}")
            continue
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            fails.append(f"{v}: missing columns {missing}")
            continue
        r = df.agg(
            F.count(F.lit(1)).alias("n"),
            F.countDistinct("row_id").alias("n_ids"),
            F.sum((~F.col("label").isin(0, 1) | F.col("label").isNull()).cast("int")).alias("bad_label"),
        ).collect()[0]   # one aggregated row
        n_re_null = L.add_race_ethnicity(df).filter(F.col("race_ethnicity").isNull()).count()
        ok = (r["n"] == n_exp and r["n_ids"] == n_exp and r["bad_label"] == 0 and n_re_null == 0)
        print(f"[{'PASS' if ok else 'FAIL'}] {v:4s} rows={r['n']:,} expected={n_exp:,} "
              f"unique_row_id={r['n_ids']:,} bad_label={r['bad_label']} race_ethnicity_null={n_re_null}")
        if not ok:
            fails.append(f"{v}: counts or label check failed")

    for t in GOLD_TABLES:
        try:
            n = spark.read.parquet(f"{L.GOLD}/{t}").count()
            print(f"[{'PASS' if n > 0 else 'FAIL'}] gold/{t} rows={n}")
            if n == 0:
                fails.append(f"gold/{t} is empty")
        except Exception as e:  # noqa: BLE001
            fails.append(f"gold/{t}: {e}")
            print(f"[FAIL] gold/{t}: cannot read")

    print("\n" + ("ACCEPTANCE TEST: PASS" if not fails else "ACCEPTANCE TEST: FAIL\n- " + "\n- ".join(fails)))
    spark.stop()


if __name__ == "__main__":
    main()
