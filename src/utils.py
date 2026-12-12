"""Shared helpers for the notebooks: Spark session, job parameters, secrets, names,
Unity Catalog setup and CSV -> Delta bronze loading."""
from __future__ import annotations

import os
from os import path

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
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


def get_target() -> tuple[str, str]:
    """(catalog, schema) the tables are written to, from the job parameters."""
    return get_param("catalog", "favorita_dev"), get_param("schema", "bronze")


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


# ------------------------------------------------------------------ bronze -> silver
def last_write(table: str):
    """Timestamp of the last write to a Delta table, None if the table does not exist."""
    spark = get_spark()
    if not spark.catalog.tableExists(table):
        return None
    return DeltaTable.forName(spark, table).history(1).first()["timestamp"]


def clean_strings(df: DataFrame) -> DataFrame:
    """Trim every string column; empty strings become NULL."""
    for name, dtype in df.dtypes:
        if dtype == "string":
            df = df.withColumn(name, F.expr(f"nullif(trim(`{name}`), '')"))
    return df


def transform(df: DataFrame, types: dict[str, str], keys: list[str] | None = None,
              required: list[str] | None = None, upper: tuple | list = (), title: tuple | list = ()) -> DataFrame:
    """General silver cleaning, called by every silver notebook with its own rules.
    Missing values are NOT filled here: that happens after the train/test split, to avoid leakage.
      1. trim strings, empty strings -> NULL
      2. types: {column: type}, the columns to keep, in that order, cast to the type
      3. upper: columns to UPPER CASE, title: columns to Title Case
      4. drop rows with a NULL in required (default: keys)
      5. keep one row per keys (no keys: only exact duplicates are removed)"""
    df = clean_strings(df).select(*[F.col(c).cast(t).alias(c) for c, t in types.items()])
    for c in upper:
        df = df.withColumn(c, F.upper(c))
    for c in title:
        df = df.withColumn(c, F.initcap(c))
    required = required or keys
    if required:
        df = df.dropna(subset=required)
    return df.dropDuplicates(keys) if keys else df.dropDuplicates()


def load_silver(df: DataFrame, source: str, target: str) -> DataFrame:
    """Write the transformed df to the silver Delta table target (overwrite).
    Skipped when the bronze table source has not been written since target was."""
    spark = get_spark()
    source_time, target_time = last_write(source), last_write(target)
    if source_time is None:
        raise ValueError(f"source table {source} does not exist - run the bronze job first")
    if target_time is not None and target_time >= source_time:
        print(f"{source} unchanged since {target} was written - nothing to do")
        return spark.table(target)

    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(target)
    return spark.table(target)


# ------------------------------------------------------------------ job log
JOB_LOG_TABLE = "job_log"


def job_log_name(schema: str) -> str:
    return full_name(get_param("log_catalog", "hive_metastore"), schema, JOB_LOG_TABLE)


def get_job_ids() -> dict[str, str]:
    return {name: get_param(name, "manual")
            for name in ("job_id", "job_run_id", "task_key", "task_run_id")}


def _source_of(catalog: str, params: dict) -> str:
    """What a task loaded from: the raw files (bronze: 'files') or a table (silver: 'source_table')."""
    import glob

    if "files" in params:
        return ", ".join(sorted(glob.glob(f"{raw_path(catalog)}/{params['files']}")))
    if "source_table" in params:
        return full_name(catalog, get_param("source_schema", "bronze"), params["source_table"])
    return ""


def get_table_tasks(job_run_id: str) -> list[tuple[str, str, dict]]:
    """(task_key, task_run_id, base_parameters) for every task of the job run that loads a table,
    i.e. has 'table' in its base_parameters (set in resources/*.job.yml)."""
    if not job_run_id.isdigit():
        return []
    from databricks.sdk import WorkspaceClient  # preinstalled on Databricks
    run = WorkspaceClient().jobs.get_run(int(job_run_id))
    tasks = []
    for t in run.tasks or []:
        params = (t.notebook_task.base_parameters or {}) if t.notebook_task else {}
        if "table" in params:
            tasks.append((t.task_key, str(t.run_id), params))
    return tasks


def write_job_log(catalog: str, schema: str, job_id: str, job_run_id: str,
                  sources: dict[str, dict] | None = None) -> DataFrame:
    """Append one row per table to hive_metastore.<schema>.job_log and return this run's rows.
    The tables themselves are read from Unity Catalog (<catalog>.<schema>.<table>).
    In a job run the tables come from the tasks' parameters; for a manual run pass
    sources={table: {"files": "train*.csv"}} (bronze) or {table: {"source_table": "train"}} (silver)."""
    spark = get_spark()
    tasks = get_table_tasks(job_run_id) or [
        ("manual", "manual", {"table": table, **src}) for table, src in (sources or {}).items()]
    rows = []
    for task_key, task_run_id, params in tasks:
        table = params["table"]
        target = full_name(catalog, schema, table)
        ids = (job_id, job_run_id, task_key, task_run_id, table)
        source = _source_of(catalog, params)
        if spark.catalog.tableExists(target):
            df = spark.table(target)
            rows.append((*ids, df.count(), len(df.columns), ", ".join(df.columns),
                         source, last_write(target)))
        else:
            rows.append((*ids, None, None, None, source, None))

    log = (spark.createDataFrame(rows, "job_id string, _job_run_id string, task_key string, "
                                       "task_run_id string, table_name string, "
                                       "rows long, columns int, column_names string, "
                                       "_source_file string, _ingested_at timestamp")
           .withColumn("logged_at", F.current_timestamp()))
    target = job_log_name(schema)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {target.rsplit('.', 1)[0]}")
    log.write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(target)
    return log
