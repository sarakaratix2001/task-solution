"""Table names, model names and MLflow experiment of the ML notebooks. All values come from databricks.yml."""
import mlflow

from utils import full_name, required_param

KEYS = ["store_nbr", "family", "date"]


def table_name(parameter):
    """Full name (catalog.schema.name) of the table or model in this job parameter."""
    return full_name(required_param("catalog"), required_param("schema"), required_param(parameter))


def use_experiment():
    """Log to the MLflow experiment of the job and register models in Unity Catalog."""
    mlflow.set_experiment(experiment_id=required_param("experiment_id"))
    mlflow.set_registry_uri("databricks-uc")
