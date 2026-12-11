# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze · oil
# MAGIC `oil.csv` → `bronze_oil`. Trading days only; NULL prices allowed here (filled in silver).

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
from pyspark.sql import types as T

from favorita.utils import (
    RunContext,
    apply_expectations,
    autoload_csv_to_bronze,
    get_logger,
    is_databricks,
    read_table,
    task_run,
)

ctx = RunContext.from_params(task_key="bronze_oil")
log = get_logger(ctx)

SCHEMA = T.StructType([
    T.StructField("date", T.DateType()),
    T.StructField("dcoilwtico", T.DoubleType()),
])

# COMMAND ----------
# Bronze contract: "fail" = the source is unusable, stop; "warn" = keep the raw row, count it
RULES = {"date_not_null": ("date IS NOT NULL", "fail"), "price_positive": ("dcoilwtico IS NULL OR dcoilwtico > 0", "warn"), "no_rescued_data": ("_rescued_data IS NULL", "warn")}

with task_run(ctx, log) as metrics:
    metrics.update(autoload_csv_to_bronze(ctx, log, file_name="oil.csv", table="bronze_oil", schema=SCHEMA))
    _, dq = apply_expectations(read_table(ctx, "bronze_oil"), ctx, log, "bronze_oil", RULES)
    metrics["expectations"] = dq

# COMMAND ----------
preview = read_table(ctx, "bronze_oil").limit(10)
display(preview) if is_databricks() else preview.show(5, truncate=False)
