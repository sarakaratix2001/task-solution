# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze · test
# MAGIC `test.csv` → `bronze_test`. Kaggle submission rows; not used for training.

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

ctx = RunContext.from_params(task_key="bronze_test")
log = get_logger(ctx)

SCHEMA = T.StructType([
    T.StructField("id", T.LongType()),
    T.StructField("date", T.DateType()),
    T.StructField("store_nbr", T.IntegerType()),
    T.StructField("family", T.StringType()),
    T.StructField("onpromotion", T.IntegerType()),
])

# COMMAND ----------
# Bronze contract: "fail" = the source is unusable, stop; "warn" = keep the raw row, count it
RULES = {"keys_not_null": ("id IS NOT NULL AND date IS NOT NULL", "fail"), "no_rescued_data": ("_rescued_data IS NULL", "warn")}

with task_run(ctx, log) as metrics:
    metrics.update(autoload_csv_to_bronze(ctx, log, file_name="test.csv", table="bronze_test", schema=SCHEMA))
    _, dq = apply_expectations(read_table(ctx, "bronze_test"), ctx, log, "bronze_test", RULES)
    metrics["expectations"] = dq

# COMMAND ----------
preview = read_table(ctx, "bronze_test").limit(10)
display(preview) if is_databricks() else preview.show(5, truncate=False)
