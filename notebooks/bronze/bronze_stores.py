# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze · stores
# MAGIC `stores.csv` → `bronze_stores`. Store metadata; one row per store.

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

ctx = RunContext.from_params(task_key="bronze_stores")
log = get_logger(ctx)

SCHEMA = T.StructType([
    T.StructField("store_nbr", T.IntegerType()),
    T.StructField("city", T.StringType()),
    T.StructField("state", T.StringType()),
    T.StructField("type", T.StringType()),
    T.StructField("cluster", T.IntegerType()),
])

# COMMAND ----------
# Bronze contract: "fail" = the source is unusable, stop; "warn" = keep the raw row, count it
RULES = {"key_not_null": ("store_nbr IS NOT NULL", "fail"), "has_city": ("city IS NOT NULL AND state IS NOT NULL", "warn"), "no_rescued_data": ("_rescued_data IS NULL", "warn")}

with task_run(ctx, log) as metrics:
    metrics.update(autoload_csv_to_bronze(ctx, log, file_name="stores.csv", table="bronze_stores", schema=SCHEMA))
    _, dq = apply_expectations(read_table(ctx, "bronze_stores"), ctx, log, "bronze_stores", RULES)
    metrics["expectations"] = dq

# COMMAND ----------
preview = read_table(ctx, "bronze_stores").limit(10)
display(preview) if is_databricks() else preview.show(5, truncate=False)
