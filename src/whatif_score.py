"""
whatif_score.py - pure-Python scorer for models/lr_coefficients.json (no Spark needed).

Reproduces the Spark logistic regression probability from raw Silver-style fields, so Tilak's Cloud Run
what-if service (Phase 3, T7) can import score() directly. Demonstration of GCP inference only, not a
lending decision tool.

    from whatif_score import load, score
    spec = load("lr_coefficients.json")
    score(spec, {"income": 95, "loan_amount": 305000, "debt_to_income_ratio": "36", "loan_type": "1",
                 "state_code": "NJ", ...})        # -> probability of recorded approval
Unknown or missing values follow the Spark pipeline: numeric -> training median + missing flag;
categorical -> "Missing" level (same as Silver), or the __unknown slot when the level was never seen in training.
"""
import json
import math


def load(path):
    with open(path) as f:
        return json.load(f)


def _num(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def _derived(name, n):
    inc, amt, pv = n.get("income"), n.get("loan_amount"), n.get("property_value")
    if name == "log_income":
        return None if inc is None else math.log(1 + max(inc, 0))
    if name == "log_loan_amount":
        return None if amt is None else math.log(1 + max(amt, 0))
    if name == "log_property_value":
        return None if pv is None else math.log(1 + max(pv, 0))
    if name == "loan_to_income":
        return amt / (inc * 1000) if inc is not None and amt is not None and inc > 0 else None
    raise KeyError(f"unknown derived feature {name}")


def vector(spec, row):
    n = {c: _num(row.get(c)) for c in spec["numeric"]}
    vals = []
    names = spec.get("imputed_order") or (list(spec["numeric"]) + list(spec["derived"]))
    for c in names:
        v = n[c] if c in n else _derived(c, n)
        vals.append(spec["impute_median"][f"n_{c}"] if v is None else v)
    vals += [1.0 if n[c] is None else 0.0 for c in spec["numeric"]]
    for c in spec["categorical"]:
        raw = row.get(c)
        s = "Missing" if raw is None or str(raw).strip() == "" else str(raw).strip()
        levels = spec["category_levels"][c]
        # StringIndexer(handleInvalid=keep) adds an "__unknown" level after the training levels, and
        # OneHotEncoder(dropLast=True) keeps it: len(levels) + 1 slots, unseen level -> last slot
        onehot = [0.0] * (len(levels) + 1)
        onehot[levels.index(s) if s in levels else len(levels)] = 1.0
        vals += onehot
    return vals


def score(spec, row):
    x = vector(spec, row)
    coefs = [s["coef"] for s in spec["slots"]]
    if len(x) != len(coefs):
        raise ValueError(f"vector length {len(x)} != {len(coefs)} coefficients")
    z = spec["intercept"] + sum(a * b for a, b in zip(x, coefs))
    return 1 / (1 + math.exp(-z))
