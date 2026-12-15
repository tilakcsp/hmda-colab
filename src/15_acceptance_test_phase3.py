"""
15_acceptance_test_phase3.py - Phase 2 -> Phase 3 acceptance test (plan: Tilak, first hour of Dec 3).

1. Load the saved full PipelineModels (feature pipeline + model) from GCS.
2. Take up to 100K rows of the 2025 test year from Silver, re-score them from raw columns, and compare with
   the stored gold/predictions for the same row_id: max |p difference| must be < 1e-6 and the AUC on those
   rows must match the AUC computed from the stored predictions.
3. Every Phase 2 gold table exists and is non-empty; lr_coefficients.json and best_params.json parse.

gcloud dataproc jobs submit pyspark src/15_acceptance_test_phase3.py --cluster=hmda-cluster \
  --region=us-central1 --py-files=src/disparity_lib.py,src/phase2_lib.py,src/fairness_metrics.py -- --mode full
Expected last line: ACCEPTANCE TEST: PASS
"""
import json

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import functions as F

import phase2_lib as P

GOLD_TABLES = ["features", "feature_spec", "feature_leakage_screen", "model_tuning", "model_metrics", "predictions", "feature_importance",
               "fairness_scorecard_baseline", "fairness_summary_baseline", "reweighing_weights",
               "model_metrics_mitigated", "threshold_study", "threshold_study_overall", "group_thresholds",
               "fairness_scorecard_mitigated", "mitigation_comparison", "sensitivity_models", "proxy_check"]
MODELS = ["baseline_lr", "baseline_gbt", "reweighed_lr", "reweighed_gbt"]


def main():
    args = P.base_args("Phase 3 acceptance test").parse_args()
    smoke = args.mode == "smoke"
    paths = P.Paths(args.root, smoke)
    spark = P.spark_session("15_acceptance_test_phase3")
    fails = []
    ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p_approve")

    silver = P.load_silver(spark, paths.main_input(smoke)).filter(F.col("source_year") == P.TEST_YEAR)
    stored_all = spark.read.parquet(f"{paths.gold}/predictions")
    for name in MODELS:
        try:
            model = PipelineModel.load(f"{paths.models}/{name}")
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name}: cannot load: {e}")
            print(f"[FAIL] models/{name} cannot load")
            continue
        stored = stored_all.filter(F.col("model") == name).select("row_id", F.col("p_approve").alias("p_stored"), "label")
        n_stored = stored.count()
        frac = min(1.0, 100000 / max(n_stored, 1))
        ids = stored.sample(False, frac, 7) if frac < 1 else stored
        raw = silver.join(ids.select("row_id"), "row_id", "left_semi")
        rescored = P.add_score(model.transform(raw)).select("row_id", "p_approve")
        cmp = rescored.join(ids, "row_id")
        r = cmp.agg(F.count(F.lit(1)).alias("n"), F.max(F.abs(F.col("p_approve") - F.col("p_stored"))).alias("d")).collect()[0]
        auc_new = ev.evaluate(cmp.select("label", "p_approve"))
        auc_old = ev.evaluate(cmp.select("label", F.col("p_stored").alias("p_approve")))
        ok = r["n"] > 0 and r["d"] is not None and r["d"] < 1e-6 and abs(auc_new - auc_old) < 1e-4
        print(f"[{'PASS' if ok else 'FAIL'}] models/{name} rows={r['n']:,} max_abs_diff={r['d']} "
              f"auc_rescored={auc_new:.6f} auc_stored={auc_old:.6f}")
        if not ok:
            fails.append(f"{name}: re-scored predictions differ")

    for t in GOLD_TABLES:
        try:
            n = spark.read.parquet(f"{paths.gold}/{t}").count()
            print(f"[{'PASS' if n > 0 else 'FAIL'}] gold/{t} rows={n:,}")
            if n == 0:
                fails.append(f"gold/{t} is empty")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] gold/{t}: cannot read")
            fails.append(f"gold/{t}: {e}")

    for f in ["lr_coefficients.json", "best_params.json", "feature_spec.json"]:
        try:
            json.loads(P.read_text(spark, f"{paths.models}/{f}"))
            print(f"[PASS] models/{f}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] models/{f}")
            fails.append(f"models/{f}: {e}")

    print("\n" + ("ACCEPTANCE TEST: PASS" if not fails else "ACCEPTANCE TEST: FAIL\n- " + "\n- ".join(fails)))
    spark.stop()


if __name__ == "__main__":
    main()
