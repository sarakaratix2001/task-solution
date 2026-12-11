# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Job start
# MAGIC First task of the job: writes the START row to `ops_job_runs`.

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
from favorita.utils import RunContext, get_logger, log_job_start

ctx = RunContext.from_params(task_key="job_start")
log = get_logger(ctx)
log_job_start(ctx, log)
