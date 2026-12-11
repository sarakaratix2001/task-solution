# Databricks notebook source
# MAGIC %md
# MAGIC # 99 · Job end
# MAGIC Last task (runs even if others failed): summarises every task of this run from `ops_task_runs`, writes the END row to `ops_job_runs`, and fails the job if any task failed.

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
from favorita.utils import RunContext, get_logger, get_param, is_databricks, log_job_end

ctx = RunContext.from_params(task_key="job_end")
log = get_logger(ctx)
EXPECTED = [t for t in get_param(
    "expected_tasks",
    "land,bronze_train,bronze_test,bronze_stores,bronze_oil,bronze_holidays,bronze_transactions",
).split(",") if t]
summary = log_job_end(ctx, log, expected_tasks=EXPECTED, fail_if_any_failed=False)
display(summary) if is_databricks() else summary.show(truncate=60)

# COMMAND ----------
# Fail the job last, after the summary is visible
if summary.filter("status <> 'SUCCESS'").count():
    raise RuntimeError(f"job run {ctx.job_run_id} had failed tasks - see the table above")
