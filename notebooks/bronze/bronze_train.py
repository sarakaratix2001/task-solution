# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze · train
# MAGIC `train.csv` → `bronze_train`. Largest file (~3M rows): one row per store, family and day.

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

ctx = RunContext.from_params(task_key="bronze_train")
log = get_logger(ctx)

SCHEMA = T.StructType([
    T.StructField("id", T.LongType()),
    T.StructField("date", T.DateType()),
    T.StructField("store_nbr", T.IntegerType()),
    T.StructField("family", T.StringType()),
    T.StructField("sales", T.DoubleType()),
    T.StructField("onpromotion", T.IntegerType()),
])

# COMMAND ----------
# Bronze contract: "fail" = the source is unusable, stop; "warn" = keep the raw row, count it
RULES = {"date_not_null": ("date IS NOT NULL", "fail"), "keys_not_null": ("store_nbr IS NOT NULL AND family IS NOT NULL", "fail"), "sales_not_negative": ("sales >= 0", "warn"), "no_rescued_data": ("_rescued_data IS NULL", "warn")}

with task_run(ctx, log) as metrics:
    metrics.update(autoload_csv_to_bronze(ctx, log, file_name="train.csv", table="bronze_train", schema=SCHEMA))
    _, dq = apply_expectations(read_table(ctx, "bronze_train"), ctx, log, "bronze_train", RULES)
    metrics["expectations"] = dq

# COMMAND ----------
preview = read_table(ctx, "bronze_train").limit(10)
display(preview) if is_databricks() else preview.show(5, truncate=False)
