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


# ------------------------------------------------------------------ job log
JOB_LOG_TABLE = "job_log"


def get_job_ids() -> dict[str, str]:
    return {name: get_param(name, "manual")
            for name in ("job_id", "job_run_id", "task_key", "task_run_id")}


def get_task_run_ids(job_run_id: str) -> dict[str, str]:
    if not job_run_id.isdigit():
        return {}
    from databricks.sdk import WorkspaceClient  # preinstalled on Databricks
    run = WorkspaceClient().jobs.get_run(int(job_run_id))
    return {t.task_key: str(t.run_id) for t in (run.tasks or [])}


def write_job_log(catalog: str, schema: str, sources: dict[str, str],
                  job_id: str, job_run_id: str) -> DataFrame:
   
    import glob

    spark = get_spark()
    task_ids = get_task_run_ids(job_run_id)
    rows = []
    for table, file_glob in sources.items():
        target = full_name(catalog, schema, table)
        files = sorted(glob.glob(f"{raw_path(catalog)}/{file_glob}"))
        ids = (job_id, job_run_id, table, task_ids.get(table))
        if spark.catalog.tableExists(target):
            df = spark.table(target)
            last_write = DeltaTable.forName(spark, target).history(1).first()["timestamp"]
            rows.append((*ids, table, df.count(), len(df.columns),
                         ", ".join(df.columns), ", ".join(files), last_write))
        else:
            rows.append((*ids, table, None, None, None, ", ".join(files), None))

    log = (spark.createDataFrame(rows, "job_id string, _job_run_id string, task_key string, "
                                       "task_run_id string, table_name string, "
                                       "rows long, columns int, column_names string, "
                                       "_source_file string, _ingested_at timestamp")
           .withColumn("logged_at", F.current_timestamp()))
    log.write.format("delta").mode("append").option("mergeSchema", "true") \
       .saveAsTable(full_name(catalog, schema, JOB_LOG_TABLE))
    return log
