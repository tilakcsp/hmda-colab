"""
08_charts.py - Q7/Q8/Q9 summary charts and report tables. Runs in Cloud Shell (no cluster).

Input : results/<table>/*.csv  (downloaded from gs://BUCKET/gold/_csv/ by run_phase1_analysis.sh)
Output: report/figures/fig1..fig6 .png  and  report/phase1_tables.md (numbers for the report)

python3 src/08_charts.py --in results --out report
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# palette (validated reference palette, light mode)
BLUE = "#257de0"
REF_GRAY = "#8c8c8c"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
YEAR_RAMP = {"2022": "#84b9f3", "2023": "#338ced", "2024": "#1b64be", "2025": "#0e3d7e"}
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CAUTION = ("Approval-rate disparities only. Gaps do not establish unlawful discrimination; "
           "recorded lender decisions are not ground-truth creditworthiness.")
RE_ORDER = ["NH White", "Hispanic or Latino", "NH Black", "NH Asian", "NH AIAN", "NH NHPI",
            "NH 2+ Minority", "Joint", "Unknown"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(indir, name):
    files = glob.glob(os.path.join(indir, name, "*.csv"))
    if not files:
        raise SystemExit(f"missing {name}: run the download step first ({indir}/{name}/*.csv)")
    return pd.read_csv(files[0])


def style(ax, xgrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def footer(fig, extra=""):
    fig.text(0.0, -0.02, (extra + "\n" if extra else "") + CAUTION, fontsize=7.5,
             color=TEXT2, ha="left", va="top", wrap=True)


def order(groups):
    return [g for g in RE_ORDER if g in set(groups)] + sorted(set(groups) - set(RE_ORDER))


# ---------------------------------------------------------------- Q7 figures
def fig1_rates(desc, out):
    d = desc[(desc.dimension == "race_ethnicity") & (desc.year == "All")
             & desc.approval_rate.notna()].copy()
    d = d.set_index("group").loc[order(d.group)].reset_index()[::-1]
    se = np.sqrt(d.approval_rate * (1 - d.approval_rate) / d.n)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [REF_GRAY if r else BLUE for r in d.is_reference]
    ax.barh(d.group, d.approval_rate * 100, color=colors, height=0.6)
    ax.errorbar(d.approval_rate * 100, d.group, xerr=1.96 * se * 100, fmt="none",
                ecolor=TEXT, elinewidth=1, capsize=2)
    lo = max(0, (d.approval_rate.min() * 100) - 12)
    xmax = 100.0
    for y, (r, e, n, f) in enumerate(zip(d.approval_rate, se, d.n, d.size_flag)):
        tag = " (small n)" if f == "small_n" else ""
        ax.text((r + 1.96 * e) * 100 + 0.5, y, f"{r*100:.1f}%  n={n:,}{tag}", va="center",
                fontsize=8.5, color=TEXT)
        xmax = max(xmax, (r + 1.96 * e) * 100 + 14)
    ax.set_xlim(lo, xmax)
    ax.set_xticks([t for t in range(int(lo // 5 * 5), 101, 5) if t >= lo])
    ax.set_xlabel("Approval rate, % of decided applications (2022-2025 pooled)")
    ax.set_title("Fig 1. Approval rate by race/ethnicity group")
    style(ax)
    footer(fig, "Gray = reference group (NH White). Whiskers = 95% CI. Joint and Unknown are "
                "reported but are not comparison groups. Axis starts above 0 to show differences.")
    fig.savefig(os.path.join(out, "fig1_approval_rate_by_race_ethnicity.png"))
    plt.close(fig)


def fig2_gap_by_year(desc, out):
    d = desc[(desc.dimension == "race_ethnicity") & desc.is_comparison_group
             & (desc.year != "All") & desc.gap.notna()].copy()
    groups = [g for g in order(d.group)][::-1]
    years = sorted(d.year.astype(str).unique())
    fig, ax = plt.subplots(figsize=(8, 4.8))
    off = np.linspace(0.27, -0.27, len(years))   # first year on top
    for k, yr in enumerate(years):
        s = d[d.year.astype(str) == yr].set_index("group")
        ys, xs, lo, hi, hollow = [], [], [], [], []
        for i, g in enumerate(groups):
            if g in s.index:
                r = s.loc[g]
                ys.append(i + off[k]); xs.append(r.gap * 100)
                lo.append((r.gap - r.gap_ci_low) * 100); hi.append((r.gap_ci_high - r.gap) * 100)
                hollow.append(r.size_flag == "small_n")
        c = YEAR_RAMP.get(yr, BLUE)
        ax.errorbar(xs, ys, xerr=[lo, hi], fmt="none", ecolor=c, elinewidth=1.2)
        ax.scatter(xs, ys, s=36, color=[("white" if h else c) for h in hollow], edgecolor=c,
                   linewidth=1.5, zorder=3, label=yr)
    ax.axvline(0, color=REF_GRAY, lw=1)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    ax.set_xlabel("Approval-rate gap vs NH White, percentage points (95% CI)")
    ax.set_title("Fig 2. Approval-rate gap vs NH White, by year")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=YEAR_RAMP.get(y, BLUE), markersize=7) for y in years]
    ax.legend(handles, years, title="Year", frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1),
              fontsize=8)
    style(ax)
    footer(fig, "Hollow marker = group-year cell with fewer than 1,000 applications. "
                "Cells under 100 are suppressed.")
    fig.savefig(os.path.join(out, "fig2_gap_vs_nh_white_by_year.png"))
    plt.close(fig)


def fig3_air(desc, out):
    d = desc[desc.dimension.isin(["race_ethnicity", "derived_sex"]) & desc.is_comparison_group
             & (desc.year == "All") & desc.air.notna()].copy()
    d["label"] = np.where(d.dimension == "derived_sex", d.group + " (vs Male)", d.group + " (vs NH White)")
    d["k"] = d.group.map({g: i for i, g in enumerate(RE_ORDER)}).fillna(50) + \
        np.where(d.dimension == "derived_sex", 100, 0)
    d = d.sort_values("k", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(d))
    ax.errorbar(d.air, y, xerr=[d.air - d.air_ci_low, d.air_ci_high - d.air], fmt="none",
                ecolor=BLUE, elinewidth=1.2)
    ax.scatter(d.air, y, s=40, color=BLUE, zorder=3)
    ax.axvline(1.0, color=REF_GRAY, lw=1)
    ax.axvline(0.8, color=TEXT2, lw=1, ls="--")
    ax.text(0.8, -0.6, " 0.8 screening line", fontsize=8, color=TEXT2, va="center")
    ax.set_ylim(-0.9, len(d) - 0.4)
    for yy, a in zip(y, d.air):
        ax.text(a, yy + 0.22, f"{a:.3f}", fontsize=8, ha="center", color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(d.label)
    ax.set_xlim(min(0.75, d.air_ci_low.min() - 0.02), max(1.05, d.air_ci_high.max() + 0.02))
    ax.set_xlabel("Adverse impact ratio = group approval rate / reference approval rate (95% CI)")
    ax.set_title("Fig 3. Adverse impact ratio, 2022-2025 pooled")
    style(ax)
    footer(fig, "The 0.8 (four-fifths) line is a screening reference only, not a legal test.")
    fig.savefig(os.path.join(out, "fig3_air_pooled.png"))
    plt.close(fig)


def fig4_single_columns(desc, out):
    d = desc[desc.dimension.isin(["derived_sex", "derived_ethnicity", "derived_race"])
             & (desc.year == "All") & desc.gap.notna() & ~desc.is_reference].copy()
    titles = {"derived_race": "derived_race (vs White)",
              "derived_ethnicity": "derived_ethnicity (vs Not Hispanic)",
              "derived_sex": "derived_sex (vs Male)"}
    dims = [x for x in titles if x in set(d.dimension)]
    heights = [max(1, (d.dimension == x).sum()) for x in dims]
    fig, axes = plt.subplots(len(dims), 1, figsize=(8, 1.2 + 0.42 * sum(heights)),
                             gridspec_kw={"height_ratios": heights}, sharex=True)
    for ax, dim in zip(np.atleast_1d(axes), dims):
        s = d[d.dimension == dim].sort_values("n")
        y = np.arange(len(s))
        col = [BLUE if c else REF_GRAY for c in s.is_comparison_group]
        ax.errorbar(s.gap * 100, y, xerr=[(s.gap - s.gap_ci_low) * 100, (s.gap_ci_high - s.gap) * 100],
                    fmt="none", ecolor=col, elinewidth=1.2)
        ax.scatter(s.gap * 100, y, color=col, s=36, zorder=3)
        ax.axvline(0, color=REF_GRAY, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{g}  (n={n:,})" for g, n in zip(s.group, s.n)], fontsize=8.5)
        ax.set_title(titles[dim], fontsize=10)
        style(ax)
    np.atleast_1d(axes)[-1].set_xlabel("Approval-rate gap vs column reference, percentage points (95% CI)")
    fig.suptitle("Fig 4. Single-column views (plan Q7.1)", x=0.0, ha="left", fontweight="bold",
                 color=TEXT, fontsize=12)
    footer(fig, "Gray = not a comparison group (joint, not available, free-form).")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_single_column_gaps.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Q8 / Q9 figures
def forest(ax, frame, series, colors, labels):
    groups = [g for g in order(frame.term)][::-1]
    off = np.linspace(0.25, -0.25, len(series)) if len(series) > 1 else [0]   # first series on top
    for k, (sname, c, lab) in enumerate(zip(series, colors, labels)):
        s = frame[frame.series == sname].set_index("term")
        ys, xs, lo, hi = [], [], [], []
        for i, g in enumerate(groups):
            if g in s.index and pd.notna(s.loc[g, "odds_ratio"]):
                r = s.loc[g]
                ys.append(i + off[k]); xs.append(r.odds_ratio)
                lo.append(r.odds_ratio - r.or_ci_low); hi.append(r.or_ci_high - r.odds_ratio)
        ax.errorbar(xs, ys, xerr=[lo, hi], fmt="none", ecolor=c, elinewidth=1.2)
        ax.scatter(xs, ys, s=34, color=c, zorder=3, label=lab)
    ax.axvline(1.0, color=REF_GRAY, lw=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    lo_x, hi_x = ax.get_xlim()
    ticks = [t for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
             if lo_x <= t <= hi_x] or [1.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    style(ax)


def fig5_adjusted(adj, out):
    a = adj[(adj.term_type == "group") & (adj.dimension == "race_ethnicity")
            & ~adj.term.isin(["Joint", "Unknown"])].copy()
    a["series"] = a.model_spec
    specs = [s for s in ["M0_unadjusted", "M1_controls", "M2_controls_lender"] if s in set(a.series)]
    labels = {"M0_unadjusted": "Unadjusted (year only)", "M1_controls": "+ applicant, loan, geography controls",
              "M2_controls_lender": "+ top-N lender indicators"}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    forest(ax, a, specs, CAT[:len(specs)], [labels[s] for s in specs])
    ax.set_xlabel("Odds ratio of approval vs NH White (log scale, 95% CI)")
    ax.set_title("Fig 5. Adjusted odds of approval (Spark GLM, binomial logit)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    footer(fig, "OR < 1 = lower approval odds than NH White after the listed controls. Sex indicators in "
                "the same model. SEs assume independent applications.")
    fig.savefig(os.path.join(out, "fig5_adjusted_odds_ratios.png"))
    plt.close(fig)


def fig6_sensitivity(adj, sens_adj, out, spec="M2_controls_lender"):
    a = pd.concat([adj, sens_adj], ignore_index=True)
    a = a[(a.term_type == "group") & (a.dimension == "race_ethnicity") & (a.model_spec == spec)
          & ~a.term.isin(["Joint", "Unknown"])].copy()
    a["series"] = a.variant
    vs = [v for v in ["full", "A", "B", "C"] if v in set(a.series)]
    labels = {"full": "Full Silver", "A": "A: DTI reported", "B": "B: race known", "C": "C: trim top 1% income/loan"}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    forest(ax, a, vs, CAT[:len(vs)], [labels[v] for v in vs])
    ax.set_xlabel("Odds ratio of approval vs NH White, model with lender controls (log scale, 95% CI)")
    ax.set_title("Fig 6. Sensitivity of adjusted odds ratios to cohort variants")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    footer(fig)
    fig.savefig(os.path.join(out, "fig6_sensitivity_odds_ratios.png"))
    plt.close(fig)


# ---------------------------------------------------------------- tables for the report
def md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.get(c, str)(r[c]) if pd.notna(r[c]) else "" for c in cols) + " |")
    return "\n".join(lines)


def tables_md(desc, adj, fit, lend, sens, out):
    pct = lambda x: f"{x*100:.2f}%"  # noqa: E731
    pp = lambda x: f"{x*100:+.2f}"  # noqa: E731
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    num = lambda x: f"{int(x):,}"  # noqa: E731
    parts = ["# Phase 1 result tables (generated by 08_charts.py from gold/_csv)\n", CAUTION, ""]

    t = desc[(desc.year == "All") & desc.dimension.isin(["race_ethnicity", "derived_sex"])].copy()
    t["ci"] = t.apply(lambda r: f"[{r.gap_ci_low*100:+.2f}, {r.gap_ci_high*100:+.2f}]"
                      if pd.notna(r.gap_ci_low) else "", axis=1)
    t = t.sort_values(["dimension", "n"], ascending=[False, False])
    parts += ["## T1. Approval rate, gap and AIR, 2022-2025 pooled\n",
              md_table(t, ["dimension", "group", "n", "approval_rate", "gap", "ci", "air", "size_flag"],
                       {"n": num, "approval_rate": pct, "gap": pp, "air": f3}), ""]

    y = desc[(desc.dimension == "race_ethnicity") & desc.is_comparison_group & (desc.year != "All")]
    pv = y.pivot_table(index="group", columns="year", values="air").reindex(order(y.group))
    pv = pv.reset_index()
    parts += ["## T2. AIR vs NH White by year\n",
              md_table(pv, list(pv.columns), {c: f3 for c in pv.columns if c != "group"}), ""]

    g = adj[adj.term_type == "group"].copy()
    g["ci"] = g.apply(lambda r: f"[{r.or_ci_low:.3f}, {r.or_ci_high:.3f}]", axis=1)
    g["p"] = g.p_value.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    parts += ["## T3. Adjusted odds ratios (group terms)\n",
              md_table(g.sort_values(["dimension", "term", "model_spec"]),
                       ["model_spec", "dimension", "term", "n_group", "odds_ratio", "ci", "p"],
                       {"n_group": num, "odds_ratio": f3}), ""]
    parts += ["## T4. Model fit\n",
              md_table(fit, ["variant", "model_spec", "n_model", "n_params", "iterations", "converged",
                             "aic", "seconds"],
                       {"n_model": num, "aic": lambda x: f"{x:,.0f}", "seconds": lambda x: f"{x:.0f}"}), ""]
    parts += ["## T5. Lender sensitivity (M1 vs M2)\n",
              md_table(lend[lend.variant == "full"],
                       ["dimension", "term", "n_group", "or_no_lender", "or_with_lender", "or_change"],
                       {"n_group": num, "or_no_lender": f3, "or_with_lender": f3, "or_change": lambda x: f"{x:+.3f}"}), ""]
    if sens is not None:
        s = sens[sens.dimension.isin(["race_ethnicity", "derived_sex"])].copy()
        parts += ["## T6. Stability across variants\n",
                  md_table(s.sort_values(["metric", "dimension", "group"]),
                           ["metric", "dimension", "group", "value_full", "value_A", "value_B", "value_C",
                            "stable", "stability_note"],
                           {k: f3 for k in ["value_full", "value_A", "value_B", "value_C"]}), ""]
        n_st = int(s.stable.eq(True).sum())
        parts += [f"Stable rows: {n_st} of {int(s.stable.notna().sum())} comparable rows.", ""]
    with open(os.path.join(out, "phase1_tables.md"), "w") as fh:
        fh.write("\n".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", default="results")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)

    desc = load(a.indir, "disparity_descriptive")
    desc["year"] = desc.year.astype(str)
    for c in ["is_reference", "is_comparison_group"]:
        desc[c] = desc[c].astype(str).str.lower() == "true"
    adj = load(a.indir, "adjusted_results")
    fit = load(a.indir, "adjusted_model_fit")
    lend = load(a.indir, "adjusted_lender_comparison")
    fig1_rates(desc, figdir)
    fig2_gap_by_year(desc, figdir)
    fig3_air(desc, figdir)
    fig4_single_columns(desc, figdir)
    fig5_adjusted(adj, figdir)
    sens = None
    try:
        sens_adj = load(a.indir, "sensitivity_disparity_detail_adjusted")
        sens = load(a.indir, "sensitivity_disparity")
        sfit = load(a.indir, "sensitivity_disparity_model_fit")
        fit = pd.concat([fit, sfit], ignore_index=True)
        fig6_sensitivity(adj, sens_adj, figdir)
    except SystemExit as e:
        print(f"[skip Q9 figure] {e}")
    tables_md(desc, adj, fit, lend, sens, a.out)
    print("figures:", sorted(os.listdir(figdir)))
    print("tables :", os.path.join(a.out, "phase1_tables.md"))


if __name__ == "__main__":
    main()
