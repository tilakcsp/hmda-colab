DASH_TABLES = (
    "audit_filter_log", "disparity_descriptive", "adjusted_results",
    "fairness_scorecard_baseline", "model_metrics", "mitigation_comparison",
)
REPORT_TABLES = (
    "audit_reconciliation", "audit_variant_counts", "adjusted_model_fit",
    "adjusted_lender_comparison", "sensitivity_disparity",
    "sensitivity_disparity_detail_adjusted", "sensitivity_disparity_model_fit",
    "feature_leakage_screen", "model_metrics_mitigated", "fairness_summary_baseline",
    "threshold_study", "threshold_study_overall", "sensitivity_models", "proxy_check",
    "feature_importance",
)
if RUN_MODE != "review":
    RERUN = WORK / "rerun"
    for name in DASH_TABLES:
        export_table(name, RERUN / "results/gcp_export" / name / "data.csv")
    for name in REPORT_TABLES:
        export_table(name, RERUN / "results/gcp_export" / name / "data.csv")
    export_table("scaling_results", RERUN / "results/scaling_results/data.csv")
    export_table("monitoring_metrics_test_2025_baseline_gbt", RERUN / "results/monitoring/data.csv")
    export_table("monitoring_metrics_test_slice_baseline_gbt", RERUN / "results/monitoring_slice/data.csv")

    dashboard_source = SOURCE["dashboard/build_dashboard.py"]
    # The original HTML hardcodes the team's headline totals. Replace them with
    # observed rerun figures and label the environment.
    counts = pd.read_csv(RERUN / "results/gcp_export/audit_reconciliation/data.csv")
    metrics = pd.read_csv(RERUN / "results/gcp_export/model_metrics/data.csv")
    scaling = pd.read_csv(RERUN / "results/scaling_results/data.csv")
    monitor = pd.read_csv(RERUN / "results/monitoring/data.csv")
    audit_dir = RERUN / "results/gcp_export"
    assert set(counts.source_year) == set(YEARS)
    assert (counts.raw_rows == counts.accepted + counts.rejected + counts.excluded).all()
    assert counts.accepted.sum() == silver_rows
    held_out = int(counts.loc[counts.source_year == 2025, "accepted"].item())
    assert (metrics.n == held_out).all(), "Model test counts differ from Silver"
    baseline = metrics.loc[metrics.model == "baseline_gbt"].iloc[0]
    for dimension, groups in monitor.groupby("dimension"):
        for field in ("n", "tp", "fp", "tn", "fn"):
            assert int(groups[field].sum()) == int(baseline[field]), (dimension, field)
    print("Monitoring counts match the 2025 GBT evaluation for both audit dimensions.")
    fits = pd.concat([pd.read_csv(audit_dir / table / "data.csv")
                      for table in ("adjusted_model_fit", "sensitivity_disparity_model_fit")])
    flagged = fits.loc[fits.converged.astype(str).str.lower() != "true"]
    if len(flagged):
        print("These fits reached the iteration limit. Treat their estimates as provisional.")
        display(flagged[["variant", "model_spec", "iterations"]])
    display(counts, metrics[["model", "n", "auc", "accuracy", "f1_denial"]])
    display(scaling.groupby(["run_label", "workers"]).agg(
        n=("n_total", "first"), repeats=("t_total_s", "size"), mean_s=("t_total_s", "mean")))
    display(monitor.loc[monitor.alert_flag.fillna(False).astype(bool),
                        ["dimension", "group", "air", "false_denial_gap", "alert_reason"]])

    out = RERUN / "whatif_app/lr_coefficients.json"
    download_artifact("models/lr_coefficients.json", out)
    write_files(RERUN, {"dashboard/build_dashboard.py": dashboard_source})
    command(sys.executable, RERUN / "dashboard/build_dashboard.py", cwd=RERUN)
    page = RERUN / "dashboard/index.html"
    content = page.read_text(encoding="utf-8")
    # Use a neutral generated dashboard header and update observed KPI values.
    content = re.sub(r'(<div class="label">Silver Cohort Rows</div><div class="val">)[^<]*',
                     lambda m: m.group(1) + f"{silver_rows:,}", content)
    content = content.replace("Full (15.78M)", "Full cohort")
    content = re.sub(r'<div class="kpi"><div class="label">[^<]*</div><div class="val">[^<]*</div></div>',
                     lambda m: m.group() if "Silver Cohort Rows" in m.group() else "", content)
    heading = "Synthetic teaching rerun" if RUN_MODE == "local" else "HMDA snapshot rerun"
    heading += f" ? {int(counts.raw_rows.sum()):,} raw records ? {silver_rows:,} eligible applications"
    if not ENABLE_SCALE_MATRIX or RUN_MODE == "local":
        content = content.replace("Spark Tuning on 1M Rows (Seconds)", "Tuning matrix disabled for this run")
        content = content.replace("Scale-Up Runtime on 2 Workers (Mean Seconds)", "Benchmark runtime (seconds)")
    runtime_label = ("Local PySpark ? Synthetic data" if RUN_MODE == "local"
                     else f"Dataproc ? BigQuery dataset {BQ_DATASET}")
    content = re.sub(r"<p>GCP Dataproc .*?</p>", f"<p>{runtime_label}</p>", content)
    if len(flagged):
        heading += " ? Check convergence warnings before interpreting adjusted odds ratios"
    content = content.replace("<body>", f'<body><p style="padding:1rem">{heading}</p>', 1)
    page.write_text(content, encoding="utf-8")

    tables_dir = RERUN / "results/gcp_export"
    for chart_script in ("08_charts.py", "16_charts.py"):
        command(sys.executable, SRC / chart_script, "--in", tables_dir,
                "--out", RERUN / "report", env=ENV)
    shutil.copyfile(WORK / "stage_timings.csv", RERUN / "stage_timings.csv")
    if (WORK / "input_manifest.csv").exists():
        shutil.copyfile(WORK / "input_manifest.csv", RERUN / "input_manifest.csv")

