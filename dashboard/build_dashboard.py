"""
build_dashboard.py - Build a standalone interactive 7-tab HTML dashboard (Plotly.js)
from the real GCP Gold, Audit, Benchmark, and Monitoring CSVs + lr_coefficients.json.

Usage:
  python dashboard/build_dashboard.py
Outputs:
  dashboard/index.html
"""
import glob
import json
import os
import pandas as pd


def load_dir(pattern: str) -> list:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Missing CSV files: {pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return json.loads(df.to_json(orient="records"))


def main():
    os.makedirs("dashboard", exist_ok=True)
    data = {
        "funnel": load_dir("results/gcp_export/audit_filter_log/*.csv"),
        "disparity": load_dir("results/gcp_export/disparity_descriptive/*.csv"),
        "adjusted": load_dir("results/gcp_export/adjusted_results/*.csv"),
        "fairness": load_dir("results/gcp_export/fairness_scorecard_baseline/*.csv"),
        "metrics": load_dir("results/gcp_export/model_metrics/*.csv"),
        "mitigation": load_dir("results/gcp_export/mitigation_comparison/*.csv"),
        "scaling": load_dir("results/scaling_results/*.csv"),
        "monitoring": load_dir("results/monitoring/*.csv"),
        "lr_spec": json.load(open("whatif_app/lr_coefficients.json", encoding="utf-8")),
    }
    payload = json.dumps(data)

    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>HMDA Fair-Lending & Algorithmic Bias Audit — Interactive Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root { --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a; --muted: #475569; --accent: #2563eb; }
    body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: var(--bg); color: var(--text); }
    header { background: #0f172a; color: #fff; padding: 1.2rem 2rem; }
    header h1 { margin: 0 0 0.25rem; font-size: 1.35rem; }
    header p { margin: 0; color: #cbd5e1; font-size: 0.9rem; }
    .caution { background: #fef3c7; border-bottom: 1px solid #f59e0b; padding: 0.65rem 2rem; font-size: 0.88rem; color: #78350f; }
    .tabs { display: flex; flex-wrap: wrap; gap: 0.4rem; padding: 0.8rem 2rem; background: #fff; border-bottom: 1px solid var(--border); }
    .tab-btn { padding: 0.5rem 0.9rem; border: 1px solid var(--border); background: #f8fafc; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 0.85rem; }
    .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    main { max-width: 1260px; margin: 1.4rem auto; padding: 0 1.2rem 3rem; }
    .panel { display: none; }
    .panel.active { display: block; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.9rem; margin-bottom: 1.2rem; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 0.9rem 1rem; }
    .kpi .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi .val { font-size: 1.4rem; font-weight: 700; margin-top: 0.25rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem; margin-bottom: 1rem; }
    .controls { display: flex; flex-wrap: wrap; gap: 1rem; margin-bottom: 1rem; align-items: center; }
    select, input { padding: 0.4rem 0.6rem; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.9rem; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1rem; }
    .whatif-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.75rem; }
    .whatif-grid label { display: block; font-size: 0.78rem; font-weight: 600; margin-bottom: 0.2rem; }
    .whatif-grid select, .whatif-grid input { width: 100%; box-sizing: border-box; }
    .btn { background: var(--accent); color: #fff; border: 0; padding: 0.55rem 1.2rem; border-radius: 6px; font-weight: 600; cursor: pointer; margin-top: 0.8rem; }
  </style>
</head>
<body>
  <header>
    <h1>HMDA Fair-Lending & Algorithmic Bias Audit (2022–2025)</h1>
    <p>GCP Dataproc (PySpark / MLlib) &bull; BigQuery (<code>hmda_audit</code>) &bull; Real Data Interactive Dashboard</p>
  </header>
  <div class="caution">
    <strong>Caution:</strong> Measures approval-rate disparities and model behaviour only. Raw or adjusted gaps do not establish unlawful discrimination; recorded lender decisions are not ground-truth creditworthiness.
  </div>
  <nav class="tabs" id="tabs"></nav>
  <main id="main"></main>

  <script>
    const DATA = __PAYLOAD__;
    const TAB_NAMES = [
      "1. Cohort Funnel",
      "2. Disparity & AIR",
      "3. Adjusted GLM (M0-M2)",
      "4. Model Fairness",
      "5. Mitigation Trade-Offs",
      "6. Scaling & Tuning",
      "7. Monitoring & What-If"
    ];

    const tabsEl = document.getElementById("tabs");
    const mainEl = document.getElementById("main");
    TAB_NAMES.forEach((name, i) => {
      const b = document.createElement("button");
      b.className = "tab-btn" + (i === 0 ? " active" : "");
      b.textContent = name;
      b.onclick = () => {
        document.querySelectorAll(".tab-btn").forEach((x, j) => x.classList.toggle("active", i === j));
        document.querySelectorAll(".panel").forEach((x, j) => x.classList.toggle("active", i === j));
        window.dispatchEvent(new Event("resize"));
      };
      tabsEl.appendChild(b);

      const p = document.createElement("section");
      p.className = "panel" + (i === 0 ? " active" : "");
      p.id = `panel-${i}`;
      mainEl.appendChild(p);
    });

    // --- Tab 1: Cohort Funnel ---
    (() => {
      const el = document.getElementById("panel-0");
      el.innerHTML = `
        <div class="kpis">
          <div class="kpi"><div class="label">Bronze Raw Rows (2022-25)</div><div class="val">53,337,003</div></div>
          <div class="kpi"><div class="label">Silver Cohort Rows</div><div class="val">15,782,095</div></div>
          <div class="kpi"><div class="label">2025 Held-Out Test Rows</div><div class="val">3,720,227</div></div>
          <div class="kpi"><div class="label">Frozen Silver Columns</div><div class="val">105</div></div>
        </div>
        <div class="card"><div id="chart-funnel" style="height:430px;"></div></div>`;
      const steps = [...new Set(DATA.funnel.map(r => r.step))].sort();
      const years = [...new Set(DATA.funnel.map(r => r.source_year))].sort();
      const traces = years.map(y => ({
        name: String(y),
        type: "bar",
        x: steps,
        y: steps.map(s => {
          const row = DATA.funnel.find(r => r.source_year === y && r.step === s && r.group_type === "all");
          return row ? row.rows_out : 0;
        })
      }));
      Plotly.newPlot("chart-funnel", traces, {
        barmode: "stack",
        title: "Cohort Filtering Funnel by Year (Rows Out per Step)",
        yaxis: { title: "Applications" },
        margin: { t: 45, b: 90 }
      }, { responsive: true });
    })();

    // --- Tab 2: Disparity & AIR ---
    (() => {
      const el = document.getElementById("panel-1");
      const dims = [...new Set(DATA.disparity.map(r => r.dimension))];
      const years = [...new Set(DATA.disparity.map(r => r.year))];
      el.innerHTML = `
        <div class="controls">
          <label>Dimension: <select id="d-dim">${dims.map(d => `<option>${d}</option>`).join("")}</select></label>
          <label>Year: <select id="d-year">${years.map(y => `<option ${y === "All" ? "selected" : ""}>${y}</option>`).join("")}</select></label>
        </div>
        <div class="grid2">
          <div class="card"><div id="chart-disp-rate" style="height:400px;"></div></div>
          <div class="card"><div id="chart-disp-air" style="height:400px;"></div></div>
        </div>`;
      function draw() {
        const dim = document.getElementById("d-dim").value;
        const yr = document.getElementById("d-year").value;
        const rows = DATA.disparity.filter(r => r.variant === "full" && r.dimension === dim && String(r.year) === yr && r.size_flag !== "suppressed");
        Plotly.newPlot("chart-disp-rate", [{
          type: "bar", orientation: "h",
          y: rows.map(r => r.group), x: rows.map(r => (r.approval_rate || 0) * 100),
          text: rows.map(r => `${((r.approval_rate || 0) * 100).toFixed(1)}% (n=${r.n.toLocaleString()})`),
          textposition: "auto", marker: { color: "#2563eb" }
        }], { title: `Approval Rate (%) — ${dim} (${yr})`, xaxis: { title: "Approval Rate (%)", range: [0, 105] }, margin: { l: 170, t: 45 } }, { responsive: true });

        const comp = rows.filter(r => !r.is_reference && r.air != null);
        Plotly.newPlot("chart-disp-air", [{
          type: "bar", orientation: "h",
          y: comp.map(r => r.group), x: comp.map(r => r.air),
          marker: { color: comp.map(r => r.air < 0.8 ? "#dc2626" : "#16a34a") },
          text: comp.map(r => r.air.toFixed(3)), textposition: "auto"
        }], {
          title: `Adverse Impact Ratio (AIR vs. Reference)`,
          xaxis: { title: "AIR", range: [0, 1.25] },
          shapes: [{ type: "line", x0: 0.8, x1: 0.8, y0: -0.5, y1: comp.length - 0.5, line: { color: "#dc2626", dash: "dash" } }],
          margin: { l: 170, t: 45 }
        }, { responsive: true });
      }
      document.getElementById("d-dim").onchange = draw;
      document.getElementById("d-year").onchange = draw;
      draw();
    })();

    // --- Tab 3: Adjusted GLM ---
    (() => {
      const el = document.getElementById("panel-2");
      const specs = [...new Set(DATA.adjusted.map(r => r.model_spec))];
      el.innerHTML = `
        <div class="controls">
          <label>GLM Specification: <select id="glm-spec">${specs.map(s => `<option ${s === "M2_controls_lender" ? "selected" : ""}>${s}</option>`).join("")}</select></label>
        </div>
        <div class="card"><div id="chart-glm" style="height:440px;"></div></div>`;
      function draw() {
        const sp = document.getElementById("glm-spec").value;
        const rows = DATA.adjusted.filter(r => r.variant === "full" && r.model_spec === sp && r.term_type === "group");
        Plotly.newPlot("chart-glm", [{
          type: "scatter", mode: "markers",
          y: rows.map(r => `${r.dimension}: ${r.term}`),
          x: rows.map(r => r.odds_ratio),
          error_x: {
            type: "data", symmetric: false,
            array: rows.map(r => r.or_ci_high - r.odds_ratio),
            arrayminus: rows.map(r => r.odds_ratio - r.or_ci_low)
          },
          marker: { size: 9, color: "#2563eb" }
        }], {
          title: `Adjusted Approval Odds Ratios (${sp}, 95% CI)`,
          xaxis: { title: "Odds Ratio (vs. Reference = 1.0)" },
          shapes: [{ type: "line", x0: 1.0, x1: 1.0, y0: -0.5, y1: rows.length - 0.5, line: { color: "#dc2626", dash: "dash" } }],
          margin: { l: 250, t: 45 }
        }, { responsive: true });
      }
      document.getElementById("glm-spec").onchange = draw;
      draw();
    })();

    // --- Tab 4: Model Fairness ---
    (() => {
      const el = document.getElementById("panel-3");
      const models = [...new Set(DATA.fairness.map(r => r.model))];
      const ops = [...new Set(DATA.fairness.map(r => r.operating_point))];
      el.innerHTML = `
        <div class="controls">
          <label>Model: <select id="f-model">${models.map(m => `<option>${m}</option>`).join("")}</select></label>
          <label>Operating Point: <select id="f-op">${ops.map(o => `<option>${o}</option>`).join("")}</select></label>
        </div>
        <div class="grid2">
          <div class="card"><div id="chart-f-fd" style="height:400px;"></div></div>
          <div class="card"><div id="chart-f-dp" style="height:400px;"></div></div>
        </div>`;
      function draw() {
        const m = document.getElementById("f-model").value;
        const op = document.getElementById("f-op").value;
        const rows = DATA.fairness.filter(r => r.model === m && r.operating_point === op && r.dimension === "race_ethnicity" && !r.is_reference && r.size_flag !== "suppressed" && !["Joint","Unknown"].includes(r.group));
        Plotly.newPlot("chart-f-fd", [{
          type: "bar", orientation: "h",
          y: rows.map(r => r.group), x: rows.map(r => (r.false_denial_gap || 0) * 100),
          marker: { color: "#dc2626" },
          text: rows.map(r => `${((r.false_denial_gap || 0) * 100).toFixed(2)} pp`), textposition: "auto"
        }], { title: `False-Denial Gap vs. NH White (pp) — ${m}`, xaxis: { title: "Percentage Points" }, margin: { l: 150, t: 45 } }, { responsive: true });

        Plotly.newPlot("chart-f-dp", [{
          type: "bar", orientation: "h",
          y: rows.map(r => r.group), x: rows.map(r => (r.dp_gap || 0) * 100),
          marker: { color: "#2563eb" },
          text: rows.map(r => `${((r.dp_gap || 0) * 100).toFixed(2)} pp`), textposition: "auto"
        }], { title: `Selection-Rate (DP) Gap vs. NH White (pp) — ${m}`, xaxis: { title: "Percentage Points" }, margin: { l: 150, t: 45 } }, { responsive: true });
      }
      document.getElementById("f-model").onchange = draw;
      document.getElementById("f-op").onchange = draw;
      draw();
    })();

    // --- Tab 5: Mitigation Trade-Offs ---
    (() => {
      const el = document.getElementById("panel-4");
      el.innerHTML = `<div class="grid2">
        <div class="card"><div id="chart-mit-gap" style="height:410px;"></div></div>
        <div class="card"><div id="chart-mit-acc" style="height:410px;"></div></div>
      </div>`;
      const labels = DATA.mitigation.map(r => `${r.model} | ${r.method}`);
      Plotly.newPlot("chart-mit-gap", [{
        type: "bar", orientation: "h",
        y: labels, x: DATA.mitigation.map(r => (r.race_max_abs_false_denial_gap || 0) * 100),
        marker: { color: "#2563eb" }
      }], { title: "Worst Race/Ethnicity False-Denial Gap (pp)", xaxis: { title: "Percentage Points" }, margin: { l: 250, t: 45 } }, { responsive: true });

      Plotly.newPlot("chart-mit-acc", [{
        type: "bar", orientation: "h",
        y: labels, x: DATA.mitigation.map(r => (r.accuracy || 0) * 100),
        marker: { color: "#16a34a" }
      }], { title: "Test Accuracy (%) by Mitigation Method", xaxis: { title: "Accuracy (%)", range: [80, 95] }, margin: { l: 250, t: 45 } }, { responsive: true });
    })();

    // --- Tab 6: Scaling & Tuning ---
    (() => {
      const el = document.getElementById("panel-5");
      el.innerHTML = `
        <div class="kpis">
          <div class="kpi"><div class="label">Full Cohort (2w → 3w)</div><div class="val">467.3s → 359.2s</div></div>
          <div class="kpi"><div class="label">1M Scale-Out Speedup (3w)</div><div class="val">1.82x</div></div>
          <div class="kpi"><div class="label">Best Tuning Speedup</div><div class="val">-33.7%</div></div>
          <div class="kpi"><div class="label">Test AUC (Full Cohort)</div><div class="val">0.8487</div></div>
        </div>
        <div class="grid2">
          <div class="card"><div id="chart-sc-up" style="height:390px;"></div></div>
          <div class="card"><div id="chart-sc-tune" style="height:390px;"></div></div>
        </div>`;
      const meanBy = (lbls) => lbls.map(l => {
        const sub = DATA.scaling.filter(r => r.run_label === l);
        return sub.length ? sub.reduce((a, b) => a + b.t_total_s, 0) / sub.length : null;
      });
      const su = ["scaleup_100k", "scaleup_1m", "scaleup_10m", "scaleup_full"];
      Plotly.newPlot("chart-sc-up", [{
        type: "bar", x: ["100K", "1M", "10M", "Full (15.78M)"], y: meanBy(su),
        marker: { color: "#2563eb" }
      }], { title: "Scale-Up Runtime on 2 Workers (Mean Seconds)", yaxis: { title: "Seconds" }, margin: { t: 45 } }, { responsive: true });

      const tu = ["scaleup_1m", "tune_sp50", "tune_sp800", "tune_repart_year", "tune_prune", "tune_cache", "tune_best_combo"];
      Plotly.newPlot("chart-sc-tune", [{
        type: "bar", orientation: "h",
        y: ["Baseline (sp=200)", "sp=50", "sp=800", "Repartition Year", "Prune Cols", "Cache Features", "Best Combo"],
        x: meanBy(tu),
        marker: { color: ["#64748b","#3b82f6","#3b82f6","#3b82f6","#3b82f6","#16a34a","#15803d"] }
      }], { title: "Spark Tuning on 1M Rows (Seconds)", xaxis: { title: "Seconds" }, margin: { l: 130, t: 45 } }, { responsive: true });
    })();

    // --- Tab 7: Monitoring & Interactive What-If ---
    (() => {
      const el = document.getElementById("panel-6");
      const spec = DATA.lr_spec;
      el.innerHTML = `
        <div class="grid2">
          <div class="card"><div id="chart-mon" style="height:380px;"></div></div>
          <div class="card">
            <h3 style="margin-top:0;">Interactive What-If Scorer</h3>
            <p style="font-size:0.82rem;color:#475569;">Demonstration of GCP inference only — not a lending decision tool.</p>
            <div class="whatif-grid">
              <div><label>Income ($000s)</label><input id="wi-income" type="number" value="95" /></div>
              <div><label>Loan Amount ($)</label><input id="wi-loan_amount" type="number" value="305000" /></div>
              <div><label>Property Value ($)</label><input id="wi-property_value" type="number" value="380000" /></div>
              <div><label>Loan Term (mo)</label><input id="wi-loan_term" type="number" value="360" /></div>
              ${spec.categorical.map(c => `<div><label>${c}</label><select id="wi-${c}">${spec.category_levels[c].map(l => `<option>${l}</option>`).join("")}</select></div>`).join("")}
            </div>
            <button class="btn" id="wi-btn">Compute P(Approval)</button>
            <div id="wi-out" style="margin-top:0.8rem;font-weight:600;"></div>
          </div>
        </div>`;

      const mon = DATA.monitoring.filter(r => r.dimension === "race_ethnicity" && r.size_flag !== "suppressed" && !["Joint","Unknown"].includes(r.group));
      Plotly.newPlot("chart-mon", [{
        type: "bar", orientation: "h",
        y: mon.map(r => r.group),
        x: mon.map(r => (r.false_denial_gap || 0) * 100),
        marker: { color: mon.map(r => r.alert_flag ? "#dc2626" : "#2563eb") }
      }], {
        title: "2025 Monitoring (baseline_gbt): False-Denial Gap (pp)",
        xaxis: { title: "Gap vs. NH White (pp)" },
        shapes: [{ type: "line", x0: 5, x1: 5, y0: -0.5, y1: mon.length - 0.5, line: { color: "#dc2626", dash: "dash" } }],
        margin: { l: 140, t: 45 }
      }, { responsive: true });

      function scoreWhatIf() {
        const n = {};
        spec.numeric.forEach(c => {
          const elIn = document.getElementById(`wi-${c}`);
          const v = elIn ? parseFloat(elIn.value) : NaN;
          n[c] = Number.isFinite(v) ? v : null;
        });
        const derived = (name) => {
          if (name === "log_income") return n.income === null ? null : Math.log(1 + Math.max(n.income, 0));
          if (name === "log_loan_amount") return n.loan_amount === null ? null : Math.log(1 + Math.max(n.loan_amount, 0));
          if (name === "log_property_value") return n.property_value === null ? null : Math.log(1 + Math.max(n.property_value, 0));
          if (name === "loan_to_income") return (n.income !== null && n.loan_amount !== null && n.income > 0) ? n.loan_amount / (n.income * 1000) : null;
          return null;
        };
        const x = [];
        const names = spec.imputed_order || [...spec.numeric, ...spec.derived];
        names.forEach(c => {
          const v = (c in n) ? n[c] : derived(c);
          x.push(v === null ? spec.impute_median[`n_${c}`] : v);
        });
        spec.numeric.forEach(c => x.push(n[c] === null ? 1.0 : 0.0));
        spec.categorical.forEach(c => {
          const s = document.getElementById(`wi-${c}`).value;
          const lvls = spec.category_levels[c];
          const onehot = new Array(lvls.length + 1).fill(0.0);
          const idx = lvls.indexOf(s);
          onehot[idx >= 0 ? idx : lvls.length] = 1.0;
          x.push(...onehot);
        });
        let z = spec.intercept;
        for (let i = 0; i < spec.slots.length; i++) z += x[i] * spec.slots[i].coef;
        const p = 1.0 / (1.0 + Math.exp(-z));
        document.getElementById("wi-out").innerHTML = `Predicted P(recorded approval): <span style="color:#2563eb;">${(p * 100).toFixed(2)}%</span> (decision @ 0.5: <code>${p >= 0.5 ? 1 : 0}</code>)`;
      }
      document.getElementById("wi-btn").onclick = scoreWhatIf;
      scoreWhatIf();
    })();
  </script>
</body>
</html>
"""
    with open("dashboard/index.html", "w", encoding="utf-8") as f:
        f.write(html.replace("__PAYLOAD__", payload))
    print("Built dashboard/index.html successfully")


if __name__ == "__main__":
    main()
