"""Shared helpers for the notebooks: Spark session, job parameters, secrets, names,
Unity Catalog setup and CSV -> Delta bronze loading."""
from __future__ import annotations

import os

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def is_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


# On Databricks: the session of the notebook or job.
# From VS Code: Databricks Connect, so the code runs against the workspace and its Unity Catalog.
if is_databricks():
    spark = SparkSession.builder.getOrCreate()
else:
    from databricks.connect import DatabricksSession
    spark = DatabricksSession.builder.serverless(True).getOrCreate()


def _dbutils():
    if not is_databricks():
        return None
    from pyspark.dbutils import DBUtils  # type: ignore
    return DBUtils(spark)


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


def required_param(name: str) -> str:
    """Job parameter without a default in the code: the value is set in databricks.yml and nowhere else."""
    value = get_param(name)
    if not value:
        raise ValueError(f"parameter '{name}' is missing - run this notebook as a job task, the values come from databricks.yml")
    return value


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
    """catalog.schema.table. If table already contains its schema (evaluation.model_scores), that one is used."""
    return f"{catalog}.{table}" if "." in table else f"{catalog}.{schema}.{table}"


def raw_path(catalog: str) -> str:
    """Landing volume with the source CSVs. It stays in the 'favorita' schema (job parameter raw_schema),
    separate from the schema the tables are written to."""
    return f"/Volumes/{catalog}/{get_param('raw_schema', 'favorita')}/raw"


# ------------------------------------------------------------------ Unity Catalog setup
def create_schemas(catalog: str, schemas: list[str], raw_schema: str) -> None:
    """Create the catalog, its schemas and the volume for the CSV files. What already exists stays as it is."""
    if not catalog.replace("_", "").isalnum():
        raise ValueError(f"The name of the catalog can only have letters, numbers and _, but it is {catalog}. Use another one")
    if not spark.sql(f"SHOW CATALOGS LIKE '{catalog}'").collect():
        try:
            spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
        except Exception as error:
            existing = ", ".join(row[0] for row in spark.sql("SHOW CATALOGS").collect())
            raise RuntimeError(f"The catalog {catalog} does not exist and could not be created. Deploy again with one that "
                               f"exists: databricks bundle deploy -t own --var=\"catalog=<name>\". You have: {existing}") from error
    for schema in [raw_schema, *schemas]:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{raw_schema}.raw")


# ------------------------------------------------------------------ CSV -> Delta (bronze)
def read_csv(spark: SparkSession, path: str) -> DataFrame:
    spark.conf.set("spark.sql.files.maxPartitionBytes", "128m") 
    return (
        spark.read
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


def fill_oil(oil: DataFrame) -> DataFrame:
    """Add the missing days (weekends, holidays) and fill them with the last known price."""
    all_days = oil.select(F.explode(F.sequence(F.min("date"), F.max("date"))).alias("date"))
    until_today = Window.orderBy("date").rowsBetween(Window.unboundedPreceding, 0)
    df = all_days.join(oil, "date", "left")
    df = df.withColumn("is_filled", F.col("dcoilwtico").isNull())
    df = df.withColumn("dcoilwtico", F.last("dcoilwtico", ignorenulls=True).over(until_today))
    return df


def add_fourier(df: DataFrame, name: str, position: str, pairs: int) -> DataFrame:
    """Add sin and cos columns for a season, for example week_sin_1, week_cos_1, week_sin_2, ...
    position: SQL expression that counts full cycles, 0.5 is half a week, month or year."""
    for k in range(1, pairs + 1):
        angle = F.expr(f"2 * pi() * {k} * ({position})")
        df = df.withColumn(f"{name}_sin_{k}", F.sin(angle)).withColumn(f"{name}_cos_{k}", F.cos(angle))
    return df


def split_by_date(df: DataFrame, train_start: str, train_end: str, days: int = 16) -> DataFrame:
    """Add a split column: test = after train_end, validation = last 16 days before that, train = the rest.
    The four validation windows of the models are the last 4 x 16 days before the test."""
    keys = ["store_nbr", "family"]
    date = F.col("date")
    validation_start = F.date_sub(F.lit(train_end), days - 1)
    first_window_start = F.date_sub(F.lit(train_end), 4 * days - 1)

    df = df.withColumn("split", F.when(date > train_end, "test")
                                 .when(date >= validation_start, "validation")
                                 .otherwise("train"))

    # a store does not sell every family from day one: remove the zeros before the first sale.
    # only days before the first validation window decide this. From then on all rows stay, like in the test
    first_sale = df.filter((date < first_window_start) & (F.col("sales") > 0)).groupBy(keys).agg(F.min("date").alias("first_sale"))
    df = df.join(first_sale, keys, "left")
    df = df.filter((date >= first_window_start) | ((date >= train_start) & (date >= F.col("first_sale"))))
    return df.drop("first_sale")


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
    """Overwrite the Delta table target with df. Skipped if the sources and the columns did not change since the last write.
    always=True or job parameter force=true: write anyway.
    primary_key: needed for the Feature Store, e.g. "store_nbr, family, date TIMESERIES"."""
    force = always or get_param("force", "false").lower() == "true"
    target_time = last_write(target)

    source_times = []
    for source in sources:
        source_time = last_write(source)
        if source_time is None:
            raise ValueError(f"source table {source} does not exist - run the previous layer's job first")
        source_times.append(source_time)

    same_columns = target_time is not None and spark.table(target).columns == df.columns
    if not force and same_columns and target_time >= max(source_times):
        print(f"sources unchanged since {target} was written - nothing to do")
        return spark.table(target)

    if primary_key and target_time is not None:
        spark.sql(f"ALTER TABLE {target} DROP PRIMARY KEY IF EXISTS")
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(target)

    if primary_key:
        table_name = target.split(".")[-1]
        for column in primary_key.split(", "):
            column = column.split(" ")[0]        # "date TIMESERIES" -> "date"
            spark.sql(f"ALTER TABLE {target} ALTER COLUMN {column} SET NOT NULL")
        spark.sql(f"ALTER TABLE {target} ADD CONSTRAINT {table_name}_pk PRIMARY KEY ({primary_key})")
    return spark.table(target)
