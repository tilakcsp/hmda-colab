def edit(path, old, new, expected=1):
    text = SOURCE[path]
    assert text.count(old) == expected, f"Unexpected source version: {path}"
    SOURCE[path] = text.replace(old, new)

original_bucket = "gs://example-project-hmda"
for path in [f"src/{name}" for name in
             ("01_bronze.py", "02_silver.py", "03_silver_full.py", "04_quality_extras.py")]:
    edit(path, f'BUCKET = "{original_bucket}"', f"BUCKET = {DATA_ROOT!r}")
edit("src/disparity_lib.py", f'"{original_bucket}"', repr(DATA_ROOT))
edit("src/disparity_lib.py", 'PROJECT_ID = "example-project"',
     f"PROJECT_ID = {PROJECT_ID!r}")
# Connector staging requires a bucket name without the run prefix.
for path in ("src/bq_load.py", "src/score_batch.py"):
    edit(path, 'L.BUCKET.replace("gs://", "")', repr(BUCKET_NAME))
edit("sql/bq_views.sql", "example-project.hmda_audit",
     f"{PROJECT_ID}.{BQ_DATASET}", expected=15)

# Make an unsuccessful parity or handoff check fail the notebook.
for path, anchor in (
    ("src/09_acceptance_test.py", "    spark.stop()"),
    ("src/15_acceptance_test_phase3.py", "    spark.stop()"),
):
    edit(path, anchor, anchor + "\n    if fails:\n        raise SystemExit(1)")
# The first handoff checks the counts actually produced by this run.
edit("src/09_acceptance_test.py", "    for v, n_exp in EXPECTED.items():",
     '''    variant_counts = {row.dataset: row.rows for row in
                      spark.read.parquet(f"{L.GOLD}/audit/variant_counts").collect()}
    expected = {"full": variant_counts["silver"],
                **{v: variant_counts[f"variant_{v}"] for v in ("A", "B", "C")}}
    for v, n_exp in expected.items():''')
edit("src/check_whatif_real.py", "    max_diff = max(diffs)",
     '    assert len(diffs) == 20, "Expected 20 parity rows"\n    max_diff = max(diffs)')
edit("src/benchmark.py", '    ap.add_argument("--rows",',
     '    ap.add_argument("--population-rows", type=int, default=0)\n'
     '    ap.add_argument("--rows",')
edit("src/benchmark.py", '            base_n = 29915 if smoke else FULL_SILVER_ROWS',
     '            base_n = args.population_rows or (29915 if smoke else FULL_SILVER_ROWS)')
# Nullable warnings and mismatches in the warehouse loader must be visible.
edit("src/bq_load.py", '    if results:\n',
     '    if len(results) != len(GOLD_TABLES) + len(AUDIT_TABLES) + len(BENCH_TABLES):\n'
     '        raise RuntimeError("One or more expected tables were not loaded")\n'
     '    if results:\n')
edit("src/bq_load.py", '    spark.stop()',
     '    spark.stop()\n    if any(r["status"] != "PASS" for r in results):\n'
     '        raise RuntimeError("BigQuery row-count verification failed")')
# ETL timings in the repository are written as CSV.
edit("src/bq_load.py", '        df = spark.read.parquet(src_path)',
     '        if src_path.endswith("/etl_timings"):\n'
     '            df = spark.read.option("header", True).option("inferSchema", True).csv(src_path)\n'
     '        else:\n            df = spark.read.parquet(src_path)')
if RUN_MODE == "local":
    edit("src/disparity_lib.py", '{"full": 1000, "smoke": 30}', '{"full": 100, "smoke": 30}', expected=2)
    edit("src/phase2_lib.py", 'for d in (4, 6) for i in (40, 80)',
         'for d in (3, 4) for i in (8,)')
    for path in ("src/03_silver_full.py", "src/04_quality_extras.py"):
        edit(path, '"spark.sql.shuffle.partitions", "64"', '"spark.sql.shuffle.partitions", "8"')

def write_files(directory, files):
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

write_files(WORK, SOURCE)
ORIGINAL = WORK / "original"
shutil.copytree(REPO / "results", ORIGINAL / "results")
write_files(ORIGINAL, {p: SOURCE[p] for p in
                       ("whatif_app/lr_coefficients.json", "dashboard/build_dashboard.py")})