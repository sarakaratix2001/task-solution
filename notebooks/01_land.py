# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Land raw files
# MAGIC Puts the Kaggle files into the raw location (UC Volume on Databricks, `data/raw` locally). Files already there are kept. Otherwise it downloads them with the Kaggle API, using credentials from the **secret scope** (Databricks) or `.env` (local). Writes `_manifest.json` with a SHA-256 checksum per file.

# COMMAND ----------
# Make src/ importable: Databricks Git folder (cwd = notebook folder) or local run.
import sys
from pathlib import Path

_start = Path(globals().get("__file__") or Path.cwd() / "nb").resolve().parent
for _p in [_start, *_start.parents]:
    if (_p / "src" / "favorita" / "utils.py").exists():
        sys.path.insert(0, str(_p / "src"))
        break

# COMMAND ----------
import hashlib
import json
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from favorita.utils import RunContext, get_logger, get_secret, task_run

KAGGLE_COMPETITION = "store-sales-time-series-forecasting"
RAW_FILES = ["train.csv", "test.csv", "stores.csv", "oil.csv", "holidays_events.csv", "transactions.csv"]

ctx = RunContext.from_params(task_key="land")
log = get_logger(ctx)
raw = Path(ctx.raw_path)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_from_kaggle(dest: Path) -> None:
    # Secrets: read at use time, passed only to the Kaggle client, never printed.
    os.environ["KAGGLE_USERNAME"] = get_secret("kaggle-username")
    os.environ["KAGGLE_KEY"] = get_secret("kaggle-key")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:  # serverless: install on demand, only when a download is needed
        import subprocess
        import sys as _sys
        subprocess.check_call([_sys.executable, "-m", "pip", "install", "-q", "kaggle"])
        from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    with tempfile.TemporaryDirectory() as tmp:
        api.competition_download_files(KAGGLE_COMPETITION, path=tmp, quiet=True)
        with zipfile.ZipFile(next(Path(tmp).glob("*.zip"))) as z:
            for name in RAW_FILES:
                z.extract(name, dest)


# COMMAND ----------
with task_run(ctx, log) as metrics:
    raw.mkdir(parents=True, exist_ok=True)
    missing = [f for f in RAW_FILES if not (raw / f).exists()]
    if missing:
        log.info(f"missing {missing} - downloading from Kaggle")
        download_from_kaggle(raw)
        source = "kaggle_api"
    else:
        log.info("all files already present - nothing to download")
        source = "already_present"
    files = {f: {"bytes": (raw / f).stat().st_size, "sha256": sha256(raw / f)} for f in RAW_FILES}
    manifest = {"landed_at": datetime.now(timezone.utc).isoformat(), "source": source,
                "job_run_id": ctx.job_run_id, "files": files}
    (raw / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    for f, v in files.items():
        log.info(f"{f:22s} {v['bytes']:>12,} bytes  sha256 {v['sha256'][:12]}")
    metrics.update({"source": source, "files": len(files)})
