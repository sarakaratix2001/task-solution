# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze · transactions
# MAGIC `transactions.csv` → `bronze_transactions`. Store traffic per day; missing for closed days.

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

ctx = RunContext.from_params(task_key="bronze_transactions")
log = get_logger(ctx)

SCHEMA = T.StructType([
    T.StructField("date", T.DateType()),
    T.StructField("store_nbr", T.IntegerType()),
    T.StructField("transactions", T.IntegerType()),
])

# COMMAND ----------
# Bronze contract: "fail" = the source is unusable, stop; "warn" = keep the raw row, count it
RULES = {"keys_not_null": ("date IS NOT NULL AND store_nbr IS NOT NULL", "fail"), "tx_not_negative": ("transactions >= 0", "warn"), "no_rescued_data": ("_rescued_data IS NULL", "warn")}

with task_run(ctx, log) as metrics:
    metrics.update(autoload_csv_to_bronze(ctx, log, file_name="transactions.csv", table="bronze_transactions", schema=SCHEMA))
    _, dq = apply_expectations(read_table(ctx, "bronze_transactions"), ctx, log, "bronze_transactions", RULES)
    metrics["expectations"] = dq

# COMMAND ----------
preview = read_table(ctx, "bronze_transactions").limit(10)
display(preview) if is_databricks() else preview.show(5, truncate=False)
