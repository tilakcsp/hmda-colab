"""
16_charts.py - Phase 2 summary charts and report tables. Runs in Cloud Shell (no cluster).

Input : results/<table>/*.csv  (downloaded from gs://BUCKET/gold/_csv/ by run_phase2.sh)
Output: report/figures/fig7..fig10 .png  and  report/phase2_tables.md (numbers for the report)
Same palette and style as 08_charts.py (Phase 1 figures are fig1..fig6).

python3 src/16_charts.py --in results --out report
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"
REF_GRAY = "#8c8c8c"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed order, validated (light surface)
CAUTION = ("Model behaviour on recorded lender decisions. Gaps do not establish unlawful discrimination; "
           "recorded decisions are not ground-truth creditworthiness.")
RE_ORDER = ["Hispanic or Latino", "NH Black", "NH Asian", "NH AIAN", "NH NHPI", "NH 2+ Minority", "Female"]
NON_COMPARISON = {"Joint", "Unknown", "Sex Not Available", "Missing"}
MODEL_LABEL = {"baseline_lr": "Logistic regression", "baseline_gbt": "Gradient-boosted trees",
               "reweighed_lr": "LR, reweighed", "reweighed_gbt": "GBT, reweighed"}
METHOD_LABEL = {"threshold_0.5": "Threshold 0.5", "global_threshold": "Chosen global threshold",
                "group_thresholds_analysis_only": "Group thresholds (analysis only)"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(indir, name):
    files = glob.glob(os.path.join(indir, name, "*.csv"))
    if not files:
        print(f"(skip: no {indir}/{name}/*.csv)")
        return None
    return pd.read_csv(files[0])


def style(ax, xgrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x" if xgrid else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def footer(fig, extra=""):
    fig.text(0.0, -0.06, (extra + "\n" if extra else "") + CAUTION, fontsize=7.5, color=TEXT2, ha="left", va="top")


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def comparison_rows(t):
    t = t[~truthy(t["is_reference"]) & (t["size_flag"] != "suppressed") & ~t["group"].isin(NON_COMPARISON)]
    return t[t["dimension"].isin(["race_ethnicity", "derived_sex"])]


def order(groups):
    return [g for g in RE_ORDER if g in set(groups)] + sorted(set(groups) - set(RE_ORDER))


def fig7_false_denial(score, out):
    t = comparison_rows(score)
    ops = [o for o in ["threshold_0.5", "rate_matched"] if "operating_point" in t and o in set(t["operating_point"])]
    ops = ops or [None]
    groups = order(t["group"].unique())
    fig, axes = plt.subplots(1, len(ops), figsize=(5.2 * len(ops), 0.45 * len(groups) + 1.6), sharey=True,
                             squeeze=False)
    for ax, op in zip(axes[0], ops):
        d = t if op is None else t[t["operating_point"] == op]
        for i, (m, col) in enumerate([("baseline_lr", CAT[0]), ("baseline_gbt", CAT[1])]):
            dm = d[d["model"] == m].set_index("group")
            y = np.arange(len(groups)) + (i - 0.5) * 0.3
            for yy, g in zip(y, groups):
                if g not in dm.index:
                    continue
                r = dm.loc[g]
                ax.plot([r["false_denial_gap_ci_low"], r["false_denial_gap_ci_high"]], [yy, yy], color=col, lw=2)
                ax.plot(r["false_denial_gap"], yy, "o", ms=8, color=col, mec="white", mew=2,
                        label=MODEL_LABEL[m] if g == groups[0] else None)
        ax.axvline(0, color=REF_GRAY, lw=1)
        thr = "" if op is None else (" at threshold 0.5" if op == "threshold_0.5" else " at rate-matched threshold")
        ax.set_title(f"False-denial gap vs reference{thr}", fontsize=10.5)
        ax.set_xlabel("FNR(group) - FNR(reference); positive = more false denials")
        ax.set_yticks(range(len(groups)), groups)
        ax.invert_yaxis()
        style(ax)
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=2,
               loc="lower left", bbox_to_anchor=(0.0, 1.0))
    fig.suptitle("Baseline models, 2025 test year, 95% CI (reference NH White / Male)", x=0, ha="left",
                 fontsize=12, fontweight="bold", color=TEXT, y=1.13)
    footer(fig)
    fig.savefig(os.path.join(out, "fig7_false_denial_gap_baseline.png"))
    plt.close(fig)


def fig8_threshold(study, overall, out):
    t = comparison_rows(study)
    t = t[t["dimension"] == "race_ethnicity"]
    worst = t.assign(a=t["false_denial_gap"].abs()).groupby(["model", "threshold"])["a"].max().reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    models = [m for m in MODEL_LABEL if m in set(worst["model"])]
    for i, m in enumerate(models):
        w = worst[worst["model"] == m].sort_values("threshold")
        a1.plot(w["threshold"], w["a"], color=CAT[i], lw=2, label=MODEL_LABEL[m])
        o = overall[overall["model"] == m].sort_values("threshold")
        a2.plot(o["threshold"], o["accuracy"], color=CAT[i], lw=2, label=MODEL_LABEL[m])
    a1.set_title("Worst race/ethnicity false-denial gap", fontsize=10.5)
    a2.set_title("Overall accuracy", fontsize=10.5)
    for ax in (a1, a2):
        ax.axvline(0.5, color=REF_GRAY, lw=1, ls="--")
        ax.set_xlabel("Approval threshold on P(approve)")
        style(ax, xgrid=False)
    a2.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Threshold study, 2025 test year", x=0, ha="left", fontsize=12, fontweight="bold",
                 color=TEXT, y=1.03)
    footer(fig, "Dashed line = default threshold 0.5. Groups with n < 100 and non-comparison groups are excluded.")
    fig.savefig(os.path.join(out, "fig8_threshold_tradeoff.png"))
    plt.close(fig)


def fig9_mitigation(comp, out):
    methods = [m for m in METHOD_LABEL if m in set(comp["method"])]
    models = [m for m in MODEL_LABEL if m in set(comp["model"])]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(models) * len(methods) / 2 + 1.8))
    h = 0.8 / len(methods)
    for j, me in enumerate(methods):
        d = comp[comp["method"] == me].set_index("model")
        vals = [d.loc[m, "race_max_abs_false_denial_gap"] if m in d.index else np.nan for m in models]
        y = np.arange(len(models)) + (j - (len(methods) - 1) / 2) * h
        ax.barh(y, vals, height=h * 0.9, color=CAT[j], label=METHOD_LABEL[me])
    ax.set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("Worst |false-denial gap| across race/ethnicity groups (lower = smaller gap)")
    ax.set_title("Mitigation comparison, 2025 test year")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=26)
    style(ax)
    footer(fig, "Accuracy, F1 and AUC for each row are in report/phase2_tables.md.")
    fig.savefig(os.path.join(out, "fig9_mitigation_comparison.png"))
    plt.close(fig)


def fig10_proxy(proxy, out):
    sets = ["all_model_features", "geography_only", "geography_plus_tract_minority_share"]
    labels = {"all_model_features": "All model features", "geography_only": "Geography only",
              "geography_plus_tract_minority_share": "Geography + tract minority share"}
    sets = [s for s in sets if s in set(proxy["feature_set"])]
    groups = order(proxy["group"].unique())
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(groups) * len(sets) / 2 + 1.8))
    h = 0.8 / len(sets)
    for j, s in enumerate(sets):
        d = proxy[proxy["feature_set"] == s].set_index("group")
        y = np.arange(len(groups)) + (j - (len(sets) - 1) / 2) * h
        ax.plot([d.loc[g, "auc"] if g in d.index else np.nan for g in groups], y, "o", ms=9,
                color=CAT[j], mec="white", mew=2, label=labels[s])
    ax.axvline(0.5, color=REF_GRAY, lw=1, ls="--")
    ax.set_xlim(0.4, 1.0)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlabel("AUC for telling the group apart from NH White (0.5 = no group information)")
    ax.set_title("Proxy check: how much group information the features carry")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=26)
    style(ax)
    footer(fig)
    fig.savefig(os.path.join(out, "fig10_proxy_check.png"))
    plt.close(fig)


def md_table(df, cols, digits=4):
    cols = [c for c in cols if c in df.columns]
    d = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:,.{digits}f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", default="results")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    figs = os.path.join(a.out, "figures")
    os.makedirs(figs, exist_ok=True)
    T = {n: load(a.indir, n) for n in [
        "feature_leakage_screen", "model_metrics", "model_metrics_mitigated", "fairness_scorecard_baseline",
        "fairness_summary_baseline", "threshold_study", "threshold_study_overall", "mitigation_comparison",
        "sensitivity_models", "proxy_check", "feature_importance"]}

    if T["fairness_scorecard_baseline"] is not None:
        fig7_false_denial(T["fairness_scorecard_baseline"], figs)
    if T["threshold_study"] is not None and T["threshold_study_overall"] is not None:
        fig8_threshold(T["threshold_study"], T["threshold_study_overall"], figs)
    if T["mitigation_comparison"] is not None:
        fig9_mitigation(T["mitigation_comparison"], figs)
    if T["proxy_check"] is not None:
        fig10_proxy(T["proxy_check"], figs)

    md = ["# Phase 2 tables (generated by src/16_charts.py from gold/_csv)\n", f"_{CAUTION}_\n"]
    spec = [
        ("Feature leakage screen (2022-2024)", "feature_leakage_screen",
         ["feature", "not_reported_share_approved", "not_reported_share_denied", "gap", "core_control", "dropped"]),
        ("Model quality, 2025 test year (threshold 0.5)", "model_metrics",
         ["model", "n", "n_train", "auc", "pr_auc", "accuracy", "f1", "f1_denial", "params"]),
        ("Reweighed models, 2025 test year", "model_metrics_mitigated",
         ["model", "n_train", "auc", "pr_auc", "accuracy", "f1", "f1_denial"]),
        ("Fairness summary, baseline models", "fairness_summary_baseline",
         ["model", "operating_point", "threshold", "dimension", "max_abs_dp_gap", "worst_group_dp_gap",
          "max_abs_false_denial_gap", "worst_group_false_denial_gap", "min_air"]),
        ("Mitigation comparison", "mitigation_comparison",
         ["model", "method", "global_threshold_value", "auc", "accuracy", "f1_denial",
          "race_max_abs_false_denial_gap", "race_worst_group_false_denial_gap", "nh_black_false_denial_gap",
          "race_min_air"]),
        ("Sensitivity (variants A, B, C and no geography)", "sensitivity_models",
         ["spec", "model", "mitigation", "auc", "accuracy", "f1_denial", "race_max_abs_false_denial_gap",
          "nh_black_false_denial_gap", "race_min_air"]),
        ("Proxy check", "proxy_check", ["group", "feature_set", "auc", "group_share_in_pair"]),
    ]
    for title, name, cols in spec:
        df = T[name]
        if df is None:
            continue
        sort = [c for c in ["model", "operating_point", "dimension", "spec", "method", "group", "feature"]
                if c in df.columns]
        md += [f"\n## {title}\n", md_table(df.sort_values(sort) if sort else df, cols)]
    fi = T["feature_importance"]
    if fi is not None:
        for m in ["baseline_lr", "baseline_gbt"]:
            d = fi[fi["model"] == m].sort_values("abs_value", ascending=False).head(15)
            md += [f"\n## Top 15 features, {m} ({d['kind'].iloc[0] if len(d) else ''})\n",
                   md_table(d, ["feature", "value"])]
    with open(os.path.join(a.out, "phase2_tables.md"), "w") as f:
        f.write("\n".join(md))
    print(f">>> wrote {figs}/fig7..fig10 and {a.out}/phase2_tables.md")


if __name__ == "__main__":
    main()
