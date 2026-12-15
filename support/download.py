def download_artifact(relative, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if RUN_MODE == "gcp":
        bucket.blob(f"{RUN_NAME}/{relative}").download_to_filename(str(destination))
    else:
        shutil.copyfile(LOCAL_DATA / relative, destination)

def export_table(name, destination):
    prefix = f"notebook_exports/{name}/"
    if RUN_MODE == "gcp":
        key = f"{RUN_NAME}/{prefix}"
        parts = [b.name.removeprefix(f"{RUN_NAME}/") for b in gcs.list_blobs(BUCKET_NAME, prefix=key)
                 if b.name.endswith(".csv")]
    else:
        parts = [p.relative_to(LOCAL_DATA).as_posix() for p in (LOCAL_DATA / prefix).glob("*.csv")]
    if len(parts) != 1:
        raise RuntimeError(f"Expected one CSV part for {name}, found {len(parts)}")
    download_artifact(parts[0], destination)

