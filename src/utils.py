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
    """(catalog, schema) for this run, from the job parameters."""
    return get_param("catalog", "favorita_dev"), get_param("schema", "favorita")


def full_name(catalog: str, schema: str, table: str) -> str:
    return f"{catalog}.{schema}.{table}"


def raw_path(catalog: str, schema: str) -> str:
    return f"/Volumes/{catalog}/{schema}/raw"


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
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at", F.current_timestamp())
    )


def load_bronze(
    catalog: str,
    schema: str,
    table: str,
    file_glob: str,
    keys: list[str]
):

    spark = get_spark()
    target = full_name(catalog, schema, table)

    source = read_csv(
        spark,
        f"{raw_path(catalog, schema)}/{file_glob}"
    )

    if keys:
        source = source.dropDuplicates(keys)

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

    # No new data: return existing DataFrame.
    if new_count == existing_count:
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