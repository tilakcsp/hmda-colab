"""Synthetic Silver-shaped data for local smoke tests only (NOT real HMDA).

Usage: make_synthetic_silver.py ROOT N

Mirrors the frozen Silver layout in docs/data_dictionary.md (v1.1) for the columns Phase 2 reads:
  - row_id string "YEAR_n", source_year int (partition column of silver/ and the variants),
    activity_year string, label int, action_taken int
  - income, loan_amount, combined_loan_to_value_ratio and the tract fields are double (null when not
    reported), with *_status columns; a few NaN values are added to test the NaN handling
  - property_value and loan_term stay strings with "NA" / "Exempt" (Silver does not convert them)
  - categoricals use "Missing" for blanks; conforming_loan_limit keeps real nulls (not in the Silver list)
  - silver_sample_100k and silver_sample_1m are NOT partitioned (source_year is a normal column),
    as written by 02_silver.py and 03_silver_full.py
property_value is made "NA" far more often for denials, so the leakage screen in 10_features.py should drop it.
"""
import sys

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, functions as F

root, n = sys.argv[1].rstrip("/"), int(sys.argv[2])
rng = np.random.default_rng(0)
years = rng.choice([2022, 2023, 2024, 2025], n, p=[.3, .25, .22, .23])
race = rng.choice(["White", "Black or African American", "Asian", "American Indian or Alaska Native",
                   "Native Hawaiian or Other Pacific Islander", "2 or more minority races", "Race Not Available",
                   "Joint", "Free Form Text Only"],
                  n, p=[.6, .09, .07, .01, .005, .005, .145, .07, .005])
eth = np.where(rng.random(n) < .14, "Hispanic or Latino",
               np.where(race == "Race Not Available", "Ethnicity Not Available",
                        np.where(rng.random(n) < .03, "Joint", "Not Hispanic or Latino")))
sex = rng.choice(["Male", "Female", "Joint", "Sex Not Available"], n, p=[.34, .23, .38, .05])
states = np.array(["CA", "TX", "FL", "NY", "NJ", "GA", "IL", "PA", "OH", "NC", "MS", "AL"])
st = rng.choice(states, n)
income = np.round(np.exp(rng.normal(4.5, .6, n)))
loan = np.round(income * 1000 * rng.uniform(1.5, 5, n), -3) + 5000
dti = rng.choice(["<20%", "20%-<30%", "30%-<36%", "36%", "40%", "44%", "49%", "50%-60%", ">60%", "Exempt", "NA",
                  "Missing"], n, p=[.08, .17, .16, .08, .08, .08, .08, .11, .05, .05, .05, .01])
minority = np.clip(rng.uniform(5, 95, n) + np.where(race == "Black or African American", 20, 0), 0, 100)
z = (2.0 + .8 * (np.log(income) - 4.5) - .6 * np.isin(dti, ["50%-60%", ">60%"]) - .8 * (dti == "NA")
     - .5 * (race == "Black or African American") - .3 * (eth == "Hispanic or Latino") - .01 * (minority - 50)
     + rng.normal(0, .8, n))
label = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

inc_status = np.where(rng.random(n) < .03, "NA", "Reported")
income_v = np.where(inc_status == "NA", np.nan, income)          # NaN placeholder -> null below
cltv_na = rng.random(n) < .05
cltv = np.where(cltv_na, np.nan, np.round(rng.uniform(60, 100, n), 2))
pv_na = rng.random(n) < np.where(label == 1, .02, .30)            # leakage-like pattern
property_value = np.where(pv_na, "NA", (loan * 1.25).astype(int).astype(str))
action = np.where(label == 1, rng.choice([1, 2], n, p=[.95, .05]), 3)

df = pd.DataFrame({
    "row_id": [f"{y}_{i}" for y, i in zip(years, range(n))], "source_year": years,
    "activity_year": years.astype(str), "lei": rng.choice([f"LEI{i:017d}X" for i in range(30)], n),
    "derived_msa_md": rng.choice(["35620", "31080", "16980", "99999"], n),
    "state_code": st, "county_code": np.char.add(np.array(["34"] * n), rng.integers(100, 999, n).astype(str)),
    "census_tract": rng.integers(10 ** 10, 10 ** 11 - 1, n).astype(str),
    "tract_population": rng.integers(1000, 9000, n).astype(float),
    "tract_minority_population_percent": minority,
    "ffiec_msa_md_median_family_income": rng.uniform(60000, 150000, n),
    "tract_to_msa_income_percentage": rng.uniform(40, 200, n),
    "tract_owner_occupied_units": rng.integers(200, 3000, n).astype(float),
    "tract_one_to_four_family_homes": rng.integers(300, 4000, n).astype(float),
    "tract_median_age_of_housing_units": rng.integers(5, 80, n).astype(float),
    "action_taken": action.astype(np.int32), "label": label.astype(np.int32),
    "denial_reason_1": np.where(label == 0, "1", "10"),
    "conforming_loan_limit": rng.choice(["C", "NC", "U", None], n, p=[.88, .08, .02, .02]),
    "derived_loan_product_type": "Conventional:First Lien",
    "derived_dwelling_category": "Single Family (1-4 Units):Site-Built",
    "purchaser_type": np.where(label == 1, "1", "0"), "preapproval": "2",
    "loan_type": rng.choice(["1", "2", "3", "4"], n, p=[.7, .2, .08, .02]),
    "loan_purpose": "1", "lien_status": "1", "open_end_line_of_credit": "2",
    "business_or_commercial_purpose": "2",
    "construction_method": rng.choice(["1", "2"], n, p=[.97, .03]),
    "occupancy_type": rng.choice(["1", "2", "3"], n, p=[.9, .05, .05]),
    "total_units": rng.choice(["1", "2", "3", "4"], n, p=[.95, .03, .01, .01]),
    "loan_amount": loan.astype(float), "income": income_v,
    "combined_loan_to_value_ratio": cltv, "debt_to_income_ratio": dti,
    "interest_rate": np.where(label == 1, "6.5", "NA"), "rate_spread": np.where(label == 1, "0.4", "NA"),
    "loan_term": rng.choice(["360", "180", "240", "NA"], n, p=[.85, .1, .03, .02]),
    "property_value": property_value,
    "derived_ethnicity": eth, "derived_race": race, "derived_sex": sex,
    "applicant_sex": np.where(sex == "Female", "2", "1"), "applicant_age": rng.choice(["25-34", "35-44", "45-54"], n),
    "income_status": inc_status, "loan_amount_status": "Reported",
    "combined_loan_to_value_ratio_status": np.where(cltv_na, "NA", "Reported"),
})
spark = (SparkSession.builder.master("local[2]").config("spark.ui.enabled", "false")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
s = spark.createDataFrame(df)
# Silver stores not-reported doubles as null; keep ~1% NaN in income to exercise the NaN guards.
s = s.withColumn("combined_loan_to_value_ratio",
                 F.when(F.isnan("combined_loan_to_value_ratio"), None).otherwise(F.col("combined_loan_to_value_ratio")))
s = s.withColumn("income", F.when(F.isnan("income") & (F.rand(7) < .7), None).otherwise(F.col("income")))
s = s.withColumn("source_year", F.col("source_year").cast("int")).cache()
s.write.mode("overwrite").partitionBy("source_year").parquet(f"{root}/silver")
s.sample(False, .3, 1).coalesce(2).write.mode("overwrite").parquet(f"{root}/silver_sample_100k")
s.sample(False, .6, 2).repartition(4).write.mode("overwrite").parquet(f"{root}/silver_sample_1m")
variants = {
    "A": "debt_to_income_ratio NOT IN ('NA','Exempt','Missing')",
    "B": "derived_race NOT IN ('Race Not Available','Free Form Text Only','Missing')",
    "C": "NOT (coalesce(income > 769, false) OR coalesce(loan_amount > 1535000, false))",
}
for v, cond in variants.items():
    s.filter(cond).write.mode("overwrite").partitionBy("source_year").parquet(f"{root}/silver_variants/variant={v}")
print("rows", s.count())
