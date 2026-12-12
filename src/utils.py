"""Shared helpers for the notebooks: Spark session, job parameters, secrets, names,
Unity Catalog setup and CSV -> Delta bronze loading."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def is_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark() -> SparkSession:
    """On Databricks: the cluster/serverless session.
    From VS Code: Databricks Connect, so the code runs against the workspace and its Unity Catalog."""
    if is_databricks():
        return SparkSession.builder.getOrCreate()
    from databricks.connect import DatabricksSession
    return DatabricksSession.builder.serverless(True).getOrCreate()


def _dbutils():
    if not is_databricks():
        return None
    from pyspark.dbutils import DBUtils  # type: ignore
    return DBUtils(get_spark())


def get_param(name: str, default: str = "") -> str:
    """Job parameter (arrives as a notebook widget) on Databricks; env var FAVORITA_<NAME> elsewhere."""
    dbu = _dbutils()
    if dbu is not None:
        try:
            dbu.widgets.text(name, default)
            return dbu.widgets.get(name)
        except Exception:  # noqa: BLE001, S110 - widgets unavailable
            pass
    return os.environ.get(f"FAVORITA_{name.upper()}", default)


def get_secret(key: str, scope: str | None = None) -> str:
    """Secret from the Key Vault-backed scope (redacted in output). Never print it."""
    scope = scope or get_param("secret_scope", "favorita-dev")
    dbu = _dbutils()
    if dbu is not None:
        return dbu.secrets.get(scope=scope, key=key)
    value = os.environ.get(key.upper().replace("-", "_"))
    if not value:
        raise KeyError(f"Secret '{key}' not found in scope '{scope}' or the environment.")
    return value


def get_target(default_schema: str = "bronze") -> tuple[str, str]:
    """(catalog, schema) the tables are written to, from the job parameters."""
    return get_param("catalog", "favorita_dev"), get_param("schema", default_schema)


def full_name(catalog: str, schema: str, table: str) -> str:
    return f"{catalog}.{schema}.{table}"


def raw_path(catalog: str) -> str:
    """Landing volume with the source CSVs. It stays in the 'favorita' schema (job parameter raw_schema),
    separate from the schema the tables are written to."""
    return f"/Volumes/{catalog}/{get_param('raw_schema', 'favorita')}/raw"


# ------------------------------------------------------------------ Unity Catalog setup
def ensure_catalog(catalog: str, schema: str) -> None:
    """Create catalog, schema and the raw-files volume if missing (no-op when Terraform made them)."""
    spark = get_spark()
    if not spark.sql(f"SHOW CATALOGS LIKE '{catalog}'").collect():
        spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.raw "
              "COMMENT 'Landing zone for the source CSV files'")


# ------------------------------------------------------------------ CSV -> Delta (bronze)
def read_csv(spark: SparkSession, path: str) -> DataFrame:
    spark.conf.set("spark.sql.files.maxPartitionBytes", "128m") 
    return (
        get_spark().read
        .option("header", True)
        .option("delimiter", ",")
        .option("inferSchema", True)
        .option("mode", "FAILFAST")
        .option("dateFormat", "yyyy-MM-dd")
        .csv(path)
    )


def load_bronze(
    catalog: str,
    schema: str,
    table: str,
    file_glob: str,
):

    spark = get_spark()
    target = full_name(catalog, schema, table)

    source = read_csv(
        spark,
        f"{raw_path(catalog)}/{file_glob}"
    )

   

    new_count = source.count()

    # Create table if it doesn't exist.
    if not spark.catalog.tableExists(target):
        (
            source.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(target)
        )

        return spark.table(target)

    # Compare row counts.
    existing = spark.table(target)
    existing_count = existing.count()

    # No new data and same columns: return existing DataFrame.
    if new_count == existing_count and existing.columns == source.columns:
        return existing

    # New data: overwrite Delta table.
    (
        source.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(target)
    )

    return spark.table(target)


# ------------------------------------------------------------------ bronze -> silver -> gold
def last_write(table: str):
    """Timestamp of the last data change of a Delta table, None if the table does not exist.
    Maintenance (OPTIMIZE, VACUUM) also shows up in the history but is not new data."""
    spark = get_spark()
    if not spark.catalog.tableExists(table):
        return None
    history = DeltaTable.forName(spark, table).history()
    return (history.filter("operation <> 'OPTIMIZE' AND operation NOT LIKE 'VACUUM%'")
            .agg(F.max("timestamp")).first()[0])


def clean_strings(df: DataFrame) -> DataFrame:
    """Trim every string column; empty strings become NULL."""
    for name, dtype in df.dtypes:
        if dtype == "string":
            df = df.withColumn(name, F.expr(f"nullif(trim(`{name}`), '')"))
    return df


def transform(df: DataFrame, types: dict[str, str], keys: list[str] | None = None) -> DataFrame:
    """Silver step, called by every silver notebook: set the column types and remove duplicates.
    Nothing is filled and no incomplete row is dropped; missing values are handled after the train/test split.
      types: {column: type}, the columns to keep, in that order
      keys:  one row is kept per keys; rows with a NULL key are all kept, unless they are exact duplicates.
             Without keys only exact duplicates are removed."""
    df = clean_strings(df).select(*[F.col(c).cast(t).alias(c) for c, t in types.items()])
    if not keys:
        return df.dropDuplicates()
    has_null_key = F.greatest(*[F.col(k).isNull() for k in keys]) if len(keys) > 1 else F.col(keys[0]).isNull()
    return df.filter(~has_null_key).dropDuplicates(keys).unionByName(df.filter(has_null_key).dropDuplicates())


def holiday_flags(holidays: DataFrame, locale: str, flags: dict[str, str],
                  place: str | None = None) -> DataFrame:
    """Gold: True/False columns for one holiday level, one row per date (and place).
      locale: National, Regional or Local
      flags:  {column: SQL condition on the holiday rows}
      place:  store column that locale_name is matched with (state or city); none for national"""
    keys = ["date"] + ([F.col("locale_name").alias(place)] if place else [])
    return (holidays.filter(F.col("locale") == locale)
            .groupBy(*keys)
            .agg(*[F.max(F.expr(condition)).alias(name) for name, condition in flags.items()]))


def lag_days(df: DataFrame, column: str, name: str, days: int = 16) -> DataFrame:
    """Gold: shift df by a number of calendar days, so a date gets the value of column from days earlier."""
    return df.withColumn("date", F.date_add("date", days)).withColumnRenamed(column, name)


def past(days_ago: int, days: int = 1, keys: tuple[str, ...] = ("store_nbr", "family")):
    """Features: window over `days` calendar days that ends `days_ago` days before each row.
    past(21) is the single day 21 days ago, past(16, 28) the 28 days up to 16 days ago."""
    day_number = F.datediff("date", F.lit("2013-01-01"))
    return Window.partitionBy(*keys).orderBy(day_number).rangeBetween(-(days_ago + days - 1), -days_ago)


def fill_oil(oil: DataFrame) -> DataFrame:
    """One row per calendar day, weekends included; a day without a price gets the last known price.
    Only past prices are used, so nothing leaks from the future. Days before the first price stay NULL."""
    days = oil.select(F.explode(F.sequence(F.min("date"), F.max("date"))).alias("date"))
    past = Window.orderBy("date").rowsBetween(Window.unboundedPreceding, 0)
    return (days.join(oil, "date", "left")
            .withColumn("is_filled", F.col("dcoilwtico").isNull())
            .withColumn("dcoilwtico", F.last("dcoilwtico", ignorenulls=True).over(past)))


def split_by_date(df: DataFrame, train_start: str, train_end: str, days: int = 16) -> DataFrame:
    """Add the column split, from the date only:
      test:       after train_end
      validation: the last `days` days up to train_end
      train:      the days before that, from train_start
    Train and validation leave out the days before the first sale of a store and family, and series that never sold."""
    keys = ["store_nbr", "family"]
    first_sale = (df.filter((F.col("date") <= train_end) & (F.col("sales") > 0))
                  .groupBy(*keys).agg(F.min("date").alias("first_sale")))
    is_test = F.col("date") > train_end
    is_sold = (F.col("date") >= train_start) & (F.col("date") >= F.col("first_sale"))
    return (df.join(first_sale, keys, "left").filter(is_test | is_sold).drop("first_sale")
            .withColumn("split", F.when(is_test, "test")
                        .when(F.col("date") > F.date_sub(F.lit(train_end), days), "validation").otherwise("train")))


# What kind of value each gold column holds. Feature engineering picks its columns from here.
FEATURE_TYPES = {
    "identifier": ["id", "date", "split"],                    # not model inputs; date is the source of calendar features
    "target": ["sales"],
    "continuous": ["oil_lag_16"],                             # measured, any value
    "discrete": ["onpromotion", "transactions_lag_16"],       # counted, whole numbers
    "ordinal": ["day_of_week"],                               # has an order; it also repeats every 7 days
    "nominal": ["store_nbr", "family", "city", "state", "store_type", "cluster"],     # categories without an order
    "binary": ["is_weekend", "is_payday", "is_national_holiday", "is_regional_holiday", "is_local_holiday",
               "is_event", "is_earthquake", "is_work_day"],
}


def load_table(df: DataFrame, sources: list[str], target: str, primary_key: str = "",
               always: bool = False) -> DataFrame:
    """Write df to the Delta table target (overwrite); used for silver, gold and the features.
    Skipped when none of the source tables changed since target was written.
    Job parameter force=true always writes: use it after changing the notebook code.
    always=True writes every time, for tables that also depend on job parameters.
    primary_key, e.g. "store_nbr, date TIMESERIES": makes the table usable in the Databricks Feature Store."""
    spark = get_spark()
    source_times = {source: last_write(source) for source in sources}
    missing = [source for source, time in source_times.items() if time is None]
    if missing:
        raise ValueError(f"source tables {missing} do not exist - run the previous layer's job first")
    target_time = last_write(target)
    force = always or get_param("force", "false").lower() == "true"
    if not force and target_time is not None and target_time >= max(source_times.values()):
        print(f"sources unchanged since {target} was written - nothing to do")
        return spark.table(target)

    if primary_key and target_time is not None:
        spark.sql(f"ALTER TABLE {target} DROP PRIMARY KEY IF EXISTS")
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(target)
    if primary_key:
        for column in primary_key.split(","):
            spark.sql(f"ALTER TABLE {target} ALTER COLUMN {column.split()[0]} SET NOT NULL")
        spark.sql(f"ALTER TABLE {target} ADD CONSTRAINT {target.split('.')[-1]}_pk PRIMARY KEY ({primary_key})")
    return spark.table(target)


# ------------------------------------------------------------------ job log
JOB_LOG_TABLE = "job_log"


def get_job_ids() -> dict[str, str]:
    return {name: get_param(name, "manual")
            for name in ("job_id", "job_run_id", "task_key", "task_run_id")}


def _source_of(catalog: str, params: dict) -> str:
    """What a task loaded from: the raw files (bronze: 'files') or tables (silver, gold: 'source_table',
    several names separated by commas)."""
    import glob

    if "files" in params:
        return ", ".join(sorted(glob.glob(f"{raw_path(catalog)}/{params['files']}")))
    if "source_table" in params:
        source_schema = get_param("source_schema", "bronze")
        return ", ".join(full_name(catalog, source_schema, t) for t in params["source_table"].split(","))
    return ""


def get_table_tasks(job_run_id: str) -> list[dict]:
    """Every task of the job run that loads a table, i.e. has 'table' in its base_parameters
    (set in resources/*.job.yml): task_key, task_run_id, status, ended_at and params.
    A retried task is listed once, with its last attempt."""
    if not job_run_id.isdigit():
        return []
    from databricks.sdk import WorkspaceClient  # preinstalled on Databricks
    run = WorkspaceClient().jobs.get_run(int(job_run_id))
    tasks = {}
    for t in sorted(run.tasks or [], key=lambda t: t.attempt_number or 0):
        params = (t.notebook_task.base_parameters or {}) if t.notebook_task else {}
        if "table" in params:
            state = t.state.result_state or t.state.life_cycle_state      # SUCCESS, FAILED, TIMEDOUT, ...
            tasks[t.task_key] = {
                "task_key": t.task_key, "task_run_id": str(t.run_id), "status": state.value, "params": params,
                "ended_at": datetime.fromtimestamp(t.end_time / 1000, tz=timezone.utc) if t.end_time else None}
    return list(tasks.values())


def write_job_log(catalog: str, schema: str, job_id: str, job_run_id: str,
                  sources: dict[str, dict] | None = None) -> DataFrame:
    """Append one row per table to <catalog>.<schema>.job_log and return this run's rows.
    task_status is the result of the task (SUCCESS, FAILED, ...), task_ended_at when it finished.
    The log is stored next to the tables it describes; the schema is created by Terraform.
    In a job run the tables come from the tasks' parameters; for a manual run pass
    sources={table: {"files": "train*.csv"}} (bronze) or {table: {"source_table": "train"}} (silver)."""
    spark = get_spark()
    tasks = get_table_tasks(job_run_id) or [
        {"task_key": "manual", "task_run_id": "manual", "status": "manual", "ended_at": None,
         "params": {"table": table, **src}} for table, src in (sources or {}).items()]
    rows = []
    for task in tasks:
        params = task["params"]
        table = params["table"]
        target = full_name(catalog, schema, table)
        ids = (job_id, job_run_id, task["task_key"], task["task_run_id"], task["status"], task["ended_at"], table)
        source = _source_of(catalog, params)
        if spark.catalog.tableExists(target):
            df = spark.table(target)
            rows.append((*ids, df.count(), len(df.columns), ", ".join(df.columns),
                         source, last_write(target)))
        else:
            rows.append((*ids, None, None, None, source, None))

    log = (spark.createDataFrame(rows, "job_id string, _job_run_id string, task_key string, "
                                       "task_run_id string, task_status string, "
                                       "task_ended_at timestamp, table_name string, "
                                       "rows long, columns int, column_names string, "
                                       "_source_file string, _ingested_at timestamp")
           .withColumn("logged_at", F.current_timestamp()))
    target = full_name(catalog, schema, JOB_LOG_TABLE)
    log.write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(target)
    return log
