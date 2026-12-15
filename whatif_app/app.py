"""
Cloud Run What-If Scoring Service (Phase 3, T7).
Uses Phase 2's pure-Python scorer (whatif_score.py) and models/lr_coefficients.json.
Demonstration of GCP inference only, not a lending decision tool.
"""
import os
from flask import Flask, jsonify, render_template_string, request
from whatif_score import load, score

app = Flask(__name__)
COEFF_PATH = os.environ.get("LR_COEFF_PATH", os.path.join(os.path.dirname(__file__), "lr_coefficients.json"))
SPEC = load(COEFF_PATH)
DISCLAIMER = "Demonstration of GCP inference only — not a lending decision tool."

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>HMDA What-If Approval Scorer (Demo)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #1e293b; }
    .banner { background: #fef3c7; border: 1px solid #f59e0b; padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1.5rem; font-size: 0.92rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.9rem; }
    label { display: block; font-size: 0.85rem; font-weight: 600; margin-bottom: 0.25rem; }
    input, select { width: 100%; padding: 0.45rem; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }
    button { margin-top: 1.2rem; padding: 0.65rem 1.4rem; background: #2563eb; color: #fff; border: 0; border-radius: 6px; font-weight: 600; cursor: pointer; }
    .result { margin-top: 1.4rem; padding: 1rem; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; }
  </style>
</head>
<body>
  <h1>HMDA What-If Approval Scorer</h1>
  <div class="banner"><strong>Notice:</strong> {{ disclaimer }}</div>
  <form id="f">
    <div class="grid">
      <div><label>Income ($000s)</label><input name="income" type="number" step="any" value="95" required /></div>
      <div><label>Loan Amount ($)</label><input name="loan_amount" type="number" step="any" value="305000" required /></div>
      <div><label>Property Value ($)</label><input name="property_value" type="number" step="any" value="380000" /></div>
      <div><label>Loan Term (months)</label><input name="loan_term" type="number" step="any" value="360" /></div>
      {% for cat in categoricals %}
      <div>
        <label>{{ cat }}</label>
        <select name="{{ cat }}">
          {% for lvl in category_levels[cat] %}
          <option value="{{ lvl }}" {% if loop.first %}selected{% endif %}>{{ lvl }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
    </div>
    <button type="submit">Compute P(Approval)</button>
  </form>
  <div id="out" class="result" style="display:none;"></div>
  <script>
    document.getElementById('f').addEventListener('submit', async (e) => {
      e.preventDefault();
      const data = Object.fromEntries(new FormData(e.target).entries());
      const res = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data)
      });
      const json = await res.json();
      const out = document.getElementById('out');
      out.style.display = 'block';
      out.innerHTML = res.ok
        ? `<strong>Predicted P(recorded approval):</strong> ${(json.p_approve * 100).toFixed(2)}% (decision @ 0.5: <code>${json.prediction}</code>)<br><small>${json.disclaimer}</small>`
        : `<strong>Error:</strong> ${json.error}`;
    });
  </script>
</body>
</html>"""


def validate_row(payload: dict):
    errors = []
    for c in SPEC["numeric"]:
        val = payload.get(c)
        if val is None or str(val).strip() == "":
            continue
        try:
            f = float(val)
            if f < 0:
                errors.append(f"{c} must be non-negative")
        except (TypeError, ValueError):
            errors.append(f"{c} must be numeric")
    for c in SPEC["categorical"]:
        val = payload.get(c)
        if val is None or str(val).strip() == "":
            continue
        s = str(val).strip()
        if s not in SPEC["category_levels"][c]:
            errors.append(f"Unknown category '{s}' for {c}")
    return errors


@app.get("/")
def index():
    return render_template_string(
        HTML_PAGE,
        disclaimer=DISCLAIMER,
        categoricals=SPEC["categorical"],
        category_levels=SPEC["category_levels"],
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "disclaimer": DISCLAIMER})


@app.get("/schema")
def schema():
    return jsonify({
        "numeric": SPEC["numeric"],
        "categorical": SPEC["categorical"],
        "category_levels": SPEC["category_levels"],
        "disclaimer": DISCLAIMER,
    })


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    errors = validate_row(payload)
    if errors:
        return jsonify({"error": "; ".join(errors), "disclaimer": DISCLAIMER}), 400
    p = score(SPEC, payload)
    return jsonify({
        "p_approve": round(p, 6),
        "prediction": int(p >= 0.5),
        "disclaimer": DISCLAIMER,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
