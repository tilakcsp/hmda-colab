"""
check_whatif_real.py - Verify whatif_score.py matches Spark baseline_lr on 20 real 2025 Silver rows.
"""
import json
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
import phase2_lib as P
import whatif_score as W


def main():
    paths = P.Paths(None, smoke=False)
    spark = P.spark_session("check_whatif_real")
    spec = json.loads(P.read_text(spark, f"{paths.models}/lr_coefficients.json"))
    model = PipelineModel.load(f"{paths.models}/baseline_lr")
    raw = P.load_silver(spark, paths.silver).filter(F.col("source_year") == 2025).limit(20)
    scored = P.add_score(model.transform(raw)).collect()
    diffs = []
    for r in scored:
        d = r.asDict()
        p_py = W.score(spec, d)
        diffs.append(abs(p_py - float(d["p_approve"])))
    max_diff = max(diffs)
    print(f"[check_whatif_real] n={len(diffs)} max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-12, f"Mismatch: {max_diff}"
    print("WHATIF_REAL_CHECK: PASS")
    spark.stop()


if __name__ == "__main__":
    main()
