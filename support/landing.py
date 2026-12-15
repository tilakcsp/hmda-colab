def publish(local_path, relative_path):
    if RUN_MODE == "gcp":
        bucket.blob(f"{RUN_NAME}/{relative_path}").upload_from_filename(
            str(local_path), timeout=600)
    else:
        destination = LOCAL_DATA / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, destination)

def prepare_landing():
    records = []
    if RUN_MODE == "gcp" and not DOWNLOAD_PUBLIC_DATA:
        names = ["landing/_manifest/manifest.csv"]
        for year in YEARS:
            names += [f"landing/_manifest/{year}_header.txt",
                      f"landing/year={year}/{year}_public_lar_pipe.txt"]
        missing = [name for name in names if not bucket.blob(f"{RUN_NAME}/{name}").exists()]
        if missing:
            raise FileNotFoundError(f"Missing staged objects: {missing}")
        manifest = bucket.blob(f"{RUN_NAME}/landing/_manifest/manifest.csv").download_as_text()
        counts = {int(r["year"]): int(r["row_count"])
                  for r in csv.DictReader(io.StringIO(manifest))}
        if set(counts) != set(YEARS) or min(counts.values()) < 1:
            raise ValueError("The staging manifest must describe all four nonempty years.")
        print("Using staged snapshots:", counts)
        return

    simulated = None
    if RUN_MODE == "local":
        # Reuse the deterministic dataset design but pass raw fields to Bronze.
        setup = SOURCE["tests/local/make_synthetic_silver.py"].split(
            "spark = (SparkSession.builder", 1)[0]
        setup = setup.replace("from pyspark.sql import SparkSession, functions as F", "")
        setup = setup.replace('root, n = sys.argv[1].rstrip("/"), int(sys.argv[2])',
                              f"n = {LOCAL_RAW_ROWS}")
        scoped = {}
        exec(compile(setup, "synthetic_raw.py", "exec"), scoped)
        simulated = scoped["df"].drop(columns=["row_id", "source_year", "label",
                                               "income_status", "loan_amount_status",
                                               "combined_loan_to_value_ratio_status"])
        simulated.loc[simulated.index % 9 == 0, "loan_purpose"] = "2"
        simulated.loc[simulated.index % 101 == 0, "lei"] = ""
        simulated.loc[simulated.index % 27 == 0, "combined_loan_to_value_ratio"] = float("nan")

    for year in YEARS:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            tmp = Path(tmp)
            filename = f"{year}_public_lar_pipe.txt"
            raw = tmp / filename
            if RUN_MODE == "local":
                url = "generated://deterministic-teaching-data"
                simulated.loc[simulated.activity_year == str(year)].to_csv(
                    raw, sep="|", index=False, na_rep="NA", lineterminator="\n")
            else:
                url = SNAPSHOT_URL_OVERRIDES.get(
                    year, f"https://files.ffiec.cfpb.gov/static-data/snapshot/{year}/{year}_public_lar_pipe.zip")
                zip_path = tmp / "lar.zip"
                request = urllib.request.Request(url, headers={"User-Agent": "HMDA coursework notebook"})
                with urllib.request.urlopen(request, timeout=120) as response, zip_path.open("wb") as out:
                    shutil.copyfileobj(response, out, 4 * 1024 * 1024)
                with zipfile.ZipFile(zip_path) as archive:
                    matches = [entry for entry in archive.namelist()
                               if Path(entry).name.lower() == filename.lower()]
                    if not matches:
                        raise ValueError(f"Expected {filename} inside {url}. Check SNAPSHOT_URL_OVERRIDES.")
                    with archive.open(matches[0]) as source, raw.open("wb") as out:
                        shutil.copyfileobj(source, out, 4 * 1024 * 1024)

            digest = hashlib.sha256()
            row_count = 0
            with raw.open("rb") as stream:
                header = stream.readline()
                digest.update(header)
                fields = header.decode("utf-8-sig").strip().split("|")
                if not {"activity_year", "loan_amount", "action_taken", "lei"}.issubset(fields):
                    raise ValueError(f"Unexpected LAR header for {year}.")
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    row_count += block.count(b"\n")
                    digest.update(block)
                if stream.tell() > len(header):
                    stream.seek(-1, os.SEEK_END)
                    row_count += stream.read(1) != b"\n"
            if row_count < 1:
                raise ValueError(f"No data rows for {year}.")
            if RUN_MODE == "gcp" and PUBLISHED_ROW_COUNTS[year] != row_count:
                print(f"{year}: snapshot has {row_count:,} rows; team export had {PUBLISHED_ROW_COUNTS[year]:,}.")
            header_file = tmp / "header.txt"
            header_file.write_text("|".join(fields) + "\n", encoding="utf-8")
            publish(raw, f"landing/year={year}/{filename}")
            publish(header_file, f"landing/_manifest/{year}_header.txt")
            records.append(dict(year=year, filename=filename, source_url=url,
                                bytes=raw.stat().st_size, row_count=row_count,
                                sha256=digest.hexdigest(), timestamp_utc=datetime.now(timezone.utc).isoformat()))
            print(f"{year}: staged {row_count:,} raw rows")

    manifest = WORK / "input_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    publish(manifest, "landing/_manifest/manifest.csv")
    display(pd.DataFrame(records)[["year", "row_count", "bytes", "sha256"]])

