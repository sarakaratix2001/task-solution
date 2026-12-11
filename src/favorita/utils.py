"""Shared helpers for every notebook: Spark, parameters, secrets, CSV reading,
table I/O, audit columns, logging, and job-/task-level run logs.

The same functions work on Databricks (widgets, dbutils.secrets, Unity Catalog
Delta tables) and locally (environment variables, .env file, Parquet folders).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA = Path(os.environ.get("FAVORITA_LOCAL_ROOT", PROJECT_ROOT / "data"))

JOB_LOG_TABLE = "ops_job_runs"
TASK_LOG_TABLE = "ops_task_runs"


# ======================================================================= runtime
def is_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark(app: str = "favorita") -> SparkSession:
    if is_databricks():
        return SparkSession.builder.getOrCreate()
    return (SparkSession.builder.master("local[2]").appName(app)
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def _dbutils():
    """dbutils on Databricks, None locally."""
    if not is_databricks():
        return None
    from pyspark.dbutils import DBUtils  # type: ignore
    return DBUtils(get_spark())


def _load_dotenv() -> None:
    """Locally, read KEY=VALUE lines from .env (never committed) into the environment."""
    env_file = PROJECT_ROOT / ".env"
    if not is_databricks() and env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


# ======================================================================= parameters
def get_param(name: str, default: str = "") -> str:
    """Notebook widget on Databricks (job parameters arrive as widgets);
    environment variable FAVORITA_<NAME> locally."""
    dbu = _dbutils()
    if dbu is not None:
        try:
            dbu.widgets.text(name, default)
            return dbu.widgets.get(name)
        except Exception:  # noqa: BLE001, S110 - widget API unavailable (e.g. inside a wheel task)
            pass
    return os.environ.get(f"FAVORITA_{name.upper()}", default)


# ======================================================================= secrets
def get_secret(key: str, scope: str | None = None) -> str:
    """Databricks: dbutils.secrets.get(scope, key) - the value is redacted in
    notebook output and logs. Locally: environment variable KEY (from .env).
    Never print, log or return a secret to a cell output."""
    scope = scope or get_param("secret_scope", "favorita-dev")
    dbu = _dbutils()
    if dbu is not None:
        return dbu.secrets.get(scope=scope, key=key)
    env_name = key.upper().replace("-", "_")          # kaggle-key -> KAGGLE_KEY
    value = os.environ.get(env_name)
    if not value:
        raise KeyError(f"Secret '{key}' not found. Locally set {env_name} in .env; "
                       f"on Databricks add it to the Key Vault behind scope '{scope}'.")
    return value


# ======================================================================= run context
@dataclass
class RunContext:
    """Who is running: job, job run, task, environment and target schema.
    On Databricks the job passes {{job.id}}, {{job.run_id}} and {{task.name}}
    as parameters; locally a run id is generated (or shared via env var)."""
    env: str
    catalog: str
    schema: str
    job_id: str
    job_run_id: str
    task_key: str
    git_sha: str = field(default_factory=lambda: os.environ.get("GIT_SHA", "unknown"))

    @classmethod
    def from_params(cls, task_key: str) -> RunContext:
        run_id = get_param("job_run_id", "") or os.environ.get("FAVORITA_JOB_RUN_ID") \
            or f"local-{uuid.uuid4().hex[:8]}"
        os.environ["FAVORITA_JOB_RUN_ID"] = run_id
        return cls(env=get_param("env", "local"),
                   catalog=get_param("catalog", "main"),
                   schema=get_param("schema", "favorita"),
                   job_id=get_param("job_id", "local"),
                   job_run_id=run_id,
                   task_key=get_param("task_key", "") or task_key)

    @property
    def raw_path(self) -> str:
        if is_databricks():
            return f"/Volumes/{self.catalog}/{self.schema}/raw"
        return str(LOCAL_DATA / "raw")


# ======================================================================= logging
class _ContextFilter(logging.Filter):
    def __init__(self, ctx: RunContext):
        super().__init__()
        self.ctx = ctx

    def filter(self, record):
        record.job_run_id, record.task_key = self.ctx.job_run_id, self.ctx.task_key
        return True


def get_logger(ctx: RunContext, name: str = "favorita") -> logging.Logger:
    """Console logger whose every line carries the job run and task, e.g.
    2026-12-11 15:50:02 INFO [run=812345 task=bronze_oil] read 1,218 rows"""
    log = logging.getLogger(f"{name}.{ctx.task_key}")
    log.setLevel(logging.INFO)
    log.propagate = False
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s [run=%(job_run_id)s task=%(task_key)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"))
        h.addFilter(_ContextFilter(ctx))
        log.addHandler(h)
    return log


# ======================================================================= table I/O
def full_name(ctx: RunContext, table: str) -> str:
    return f"{ctx.catalog}.{ctx.schema}.{table}"


def _local_path(table: str) -> str:
    return str(LOCAL_DATA / "tables" / table)


def write_table(df: DataFrame, ctx: RunContext, table: str, mode: str = "overwrite",
                comment: str | None = None) -> None:
    if is_databricks():
        w = df.write.format("delta").mode(mode)
        w = w.option("overwriteSchema", "true") if mode == "overwrite" else w.option("mergeSchema", "true")
        w.saveAsTable(full_name(ctx, table))
        if comment:
            get_spark().sql(f"COMMENT ON TABLE {full_name(ctx, table)} IS '{comment}'")
    elif mode == "append":
        # Local Parquet is not safe for concurrent appends from parallel tasks:
        # each append gets its own folder (Delta on Databricks handles this itself).
        df.write.mode("overwrite").parquet(f"{_local_path(table)}/batch={uuid.uuid4().hex}")
    else:
        df.write.mode(mode).parquet(_local_path(table))


def read_table(ctx: RunContext, table: str) -> DataFrame:
    spark = get_spark()
    if is_databricks():
        return spark.table(full_name(ctx, table))
    return spark.read.parquet(_local_path(table))


def table_exists(ctx: RunContext, table: str) -> bool:
    if is_databricks():
        return get_spark().catalog.tableExists(full_name(ctx, table))
    return Path(_local_path(table)).exists()


# ======================================================================= CSV -> bronze
def read_csv(path: str, schema: T.StructType, mode: str = "FAILFAST") -> DataFrame:
    """Read a CSV with an explicit schema. FAILFAST: a row that does not match
    the schema stops the task instead of silently becoming NULLs."""
    return (get_spark().read.option("header", True).option("mode", mode)
            .option("dateFormat", "yyyy-MM-dd").schema(schema).csv(path))


def add_audit_columns(df: DataFrame, ctx: RunContext, source: str) -> DataFrame:
    src = F.col("_metadata.file_path") if is_databricks() else F.lit(source)
    return (df.withColumn("_ingested_at", F.current_timestamp())
              .withColumn("_source_file", src)
              .withColumn("_job_run_id", F.lit(ctx.job_run_id)))


def autoload_csv_to_bronze(ctx: RunContext, log: logging.Logger, file_name: str, table: str,
                           schema: T.StructType) -> dict:
    """Bronze ingestion with Auto Loader (cloudFiles), the Databricks way:
      * incremental: a checkpoint remembers processed files, so a re-run only loads new ones
      * explicit schema; values that do not fit go to `_rescued_data` instead of being lost
      * trigger(availableNow=True): process everything available, then stop (batch-style job)
    Locally (no Auto Loader in open-source Spark) the same file is read in batch mode."""
    raw_dir = ctx.raw_path.rstrip("/")
    if is_databricks():
        checkpoint = f"/Volumes/{ctx.catalog}/{ctx.schema}/checkpoints/{table}"
        stream = (get_spark().readStream.format("cloudFiles")
                  .option("cloudFiles.format", "csv")
                  .option("header", "true")
                  .option("dateFormat", "yyyy-MM-dd")
                  .option("pathGlobFilter", file_name)                  # only this table's file
                  .option("cloudFiles.schemaLocation", f"{checkpoint}/_schema")
                  .option("rescuedDataColumn", "_rescued_data")
                  .schema(schema)
                  .load(raw_dir))
        stream = add_audit_columns(stream, ctx, raw_dir)
        log.info(f"auto loader: {raw_dir}/{file_name} -> {full_name(ctx, table)} (checkpoint {checkpoint})")
        q = (stream.writeStream.format("delta")
             .option("checkpointLocation", checkpoint)
             .option("mergeSchema", "true")
             .trigger(availableNow=True)
             .toTable(full_name(ctx, table)))
        q.awaitTermination()
        rows_in = sum(int(p.get("numInputRows", 0)) for p in q.recentProgress)
    else:
        path = f"{raw_dir}/{file_name}"
        log.info(f"local batch read: {path}")
        df = (get_spark().read.option("header", True).option("mode", "PERMISSIVE")
              .option("columnNameOfCorruptRecord", "_rescued_data").option("dateFormat", "yyyy-MM-dd")
              .schema(T.StructType(schema.fields + [T.StructField("_rescued_data", T.StringType())]))
              .csv(path))
        df = add_audit_columns(df, ctx, path)
        rows_in = df.count()
        write_table(df, ctx, table)
    total = read_table(ctx, table).count()
    log.info(f"rows ingested this run: {rows_in:,} | rows in {table}: {total:,}")
    return {"rows_read": rows_in, "rows_written": rows_in, "rows_in_table": total, "table": table}


# ======================================================================= expectations
def apply_expectations(df: DataFrame, ctx: RunContext, log: logging.Logger, table: str,
                       rules: dict[str, tuple[str, str]]) -> tuple[DataFrame, dict]:
    """Data quality rules, Lakeflow-style, for plain notebooks.

    rules = {"name": ("SQL condition that must be TRUE", "warn" | "drop" | "fail")}
      warn: keep the row, count the violation
      drop: remove the row and write it to <table>_quarantine with the rules it broke
      fail: stop the task if any row violates the rule
    Returns (clean DataFrame, report) - the report goes into the task log metrics."""
    flags = {name: F.coalesce(F.expr(cond), F.lit(False)) for name, (cond, _) in rules.items()}
    failed = F.filter(F.array(*[F.when(~flag, F.lit(name)) for name, flag in flags.items()]),
                      lambda x: x.isNotNull())
    checked = df.withColumn("_failed_rules", failed)
    counts = checked.agg(F.count(F.lit(1)).alias("_total"),
                         *[F.sum((~flags[n]).cast("int")).alias(n) for n in rules]).first().asDict()
    total = counts.pop("_total")
    report = {"rows_checked": total, "violations": {n: int(counts[n] or 0) for n in rules}}
    for n, (cond, action) in rules.items():
        v = report["violations"][n]
        (log.warning if v else log.info)(f"expectation {n} [{action}] '{cond}': {v:,} violations")

    hard = [n for n, (_, a) in rules.items() if a == "fail" and report["violations"][n]]
    if hard:
        raise ValueError(f"expectations failed (action=fail): {hard}")

    drop_rules = [n for n, (_, a) in rules.items() if a == "drop"]
    if drop_rules:
        bad = F.arrays_overlap(F.col("_failed_rules"), F.array(*[F.lit(n) for n in drop_rules]))
        quarantine = checked.filter(bad).withColumn("_quarantined_at", F.current_timestamp()) \
                            .withColumn("_job_run_id", F.lit(ctx.job_run_id))
        n_q = quarantine.count()
        if n_q:
            write_table(quarantine, ctx, f"{table}_quarantine", mode="append")
            log.warning(f"{n_q:,} rows quarantined to {table}_quarantine")
        checked = checked.filter(~bad)
        report["rows_quarantined"] = n_q
    return checked.drop("_failed_rules"), report


# ======================================================================= run logs
TASK_LOG_SCHEMA = T.StructType([
    T.StructField("job_run_id", T.StringType()), T.StructField("job_id", T.StringType()),
    T.StructField("task_key", T.StringType()), T.StructField("env", T.StringType()),
    T.StructField("status", T.StringType()), T.StructField("started_at", T.TimestampType()),
    T.StructField("ended_at", T.TimestampType()), T.StructField("duration_s", T.DoubleType()),
    T.StructField("rows_read", T.LongType()), T.StructField("rows_written", T.LongType()),
    T.StructField("metrics", T.StringType()), T.StructField("error", T.StringType()),
    T.StructField("git_sha", T.StringType()),
])

JOB_LOG_SCHEMA = T.StructType([
    T.StructField("job_run_id", T.StringType()), T.StructField("job_id", T.StringType()),
    T.StructField("env", T.StringType()), T.StructField("event", T.StringType()),
    T.StructField("status", T.StringType()), T.StructField("at", T.TimestampType()),
    T.StructField("tasks_total", T.IntegerType()), T.StructField("tasks_failed", T.IntegerType()),
    T.StructField("duration_s", T.DoubleType()), T.StructField("details", T.StringType()),
])


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@contextmanager
def task_run(ctx: RunContext, log: logging.Logger):
    """Wrap a notebook's work. Writes exactly one row to ops_task_runs:
    SUCCESS with metrics, or FAILED with the error - then re-raises so the
    Databricks task (and the job) shows as failed.

        with task_run(ctx, log) as metrics:
            metrics.update(ingest_csv_to_bronze(...))
    """
    metrics: dict = {}
    started, t0 = _now(), time.time()
    log.info("task started")
    status, error = "SUCCESS", None
    try:
        yield metrics
    except Exception as e:
        status, error = "FAILED", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
        log.error(f"task failed: {type(e).__name__}: {e}")
        raise
    finally:
        row = (ctx.job_run_id, ctx.job_id, ctx.task_key, ctx.env, status, started, _now(),
               round(time.time() - t0, 2), int(metrics.get("rows_read", 0) or 0),
               int(metrics.get("rows_written", 0) or 0), json.dumps(metrics, default=str), error,
               ctx.git_sha)
        write_table(get_spark().createDataFrame([row], TASK_LOG_SCHEMA), ctx, TASK_LOG_TABLE, mode="append")
        log.info(f"task {status.lower()} in {row[7]}s")


def log_job_start(ctx: RunContext, log: logging.Logger) -> None:
    row = (ctx.job_run_id, ctx.job_id, ctx.env, "START", "RUNNING", _now(), None, None, None,
           json.dumps(asdict(ctx)))
    write_table(get_spark().createDataFrame([row], JOB_LOG_SCHEMA), ctx, JOB_LOG_TABLE, mode="append")
    log.info(f"job run {ctx.job_run_id} started (env={ctx.env}, schema={ctx.catalog}.{ctx.schema})")


def log_job_end(ctx: RunContext, log: logging.Logger, expected_tasks: list[str] | None = None,
                fail_if_any_failed: bool = True) -> DataFrame:
    """Summarise this job run from the task log, write the END row, and fail
    the job if any task failed. A task in `expected_tasks` with no log row
    (crashed before it could log) is reported as MISSING and counts as failed.
    Returns the per-task summary for display()."""
    tasks = read_table(ctx, TASK_LOG_TABLE).filter(F.col("job_run_id") == ctx.job_run_id)
    summary = tasks.select("task_key", "status", "duration_s", "rows_read", "rows_written",
                           "started_at", "error")
    logged = {r.task_key for r in summary.select("task_key").collect()}
    missing = [t for t in (expected_tasks or []) if t not in logged]
    if missing:
        log.error(f"tasks with no log row: {missing}")
        extra = get_spark().createDataFrame(
            [(t, "MISSING", None, None, None, None, "no task log row - task crashed or never ran")
             for t in missing], summary.schema)
        summary = summary.unionByName(extra)
    summary = summary.orderBy(F.col("started_at").asc_nulls_last())
    n_total = summary.count()
    n_failed = summary.filter("status <> 'SUCCESS'").count()
    start = (read_table(ctx, JOB_LOG_TABLE)
             .filter((F.col("job_run_id") == ctx.job_run_id) & (F.col("event") == "START"))
             .agg(F.min("at")).first()[0])
    dur = (_now() - start).total_seconds() if start else None
    status = "FAILED" if n_failed else "SUCCESS"
    row = (ctx.job_run_id, ctx.job_id, ctx.env, "END", status, _now(), n_total, n_failed,
           round(dur, 1) if dur else None,
           json.dumps({r.task_key: r.status for r in summary.collect()}))
    write_table(get_spark().createDataFrame([row], JOB_LOG_SCHEMA), ctx, JOB_LOG_TABLE, mode="append")
    log.info(f"job run {ctx.job_run_id} {status}: {n_total - n_failed}/{n_total} tasks succeeded")
    if fail_if_any_failed and n_failed:
        raise RuntimeError(f"{n_failed} task(s) failed in job run {ctx.job_run_id}")
    return summary
