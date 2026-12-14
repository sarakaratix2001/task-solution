"""Job log: one row per table after every job run. Used by the notebook job_logs."""
from __future__ import annotations

import glob
from datetime import datetime, timezone

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from utils import full_name, get_param, last_write, raw_path, spark

JOB_LOG_TABLE = "job_log"


def get_job_ids() -> dict[str, str]:
    return {name: get_param(name, "manual")
            for name in ("job_id", "job_run_id", "task_key", "task_run_id")}


def source_of(catalog: str, params: dict) -> str:
    """What a task loaded from: the raw files (bronze: 'files') or tables (silver, gold: 'source_table',
    several names separated by commas)."""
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
    tasks = get_table_tasks(job_run_id) or [
        {"task_key": "manual", "task_run_id": "manual", "status": "manual", "ended_at": None,
         "params": {"table": table, **src}} for table, src in (sources or {}).items()]
    rows = []
    for task in tasks:
        params = task["params"]
        table = params["table"]
        target = full_name(catalog, schema, table)
        ids = (job_id, job_run_id, task["task_key"], task["task_run_id"], task["status"], task["ended_at"], table)
        source = source_of(catalog, params)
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
