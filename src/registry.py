"""Save a trained model in MLflow and in the Model Registry."""
import mlflow
from mlflow.models import infer_signature


def register(model, example, model_name, alias, tags, code_files):
    """Log the model in the active run and register it as a new version of model_name.
    alias: name for this version, e.g. "xgboost". tags: scores the evaluation needs to compare the models."""
    signature = infer_signature(example, model.predict(example))
    logged = mlflow.sklearn.log_model(model, "model", signature=signature, input_example=example,
                                      code_paths=code_files, serialization_format="cloudpickle",
                                      pip_requirements=["mlflow", "scikit-learn", "pandas", "numpy", "xgboost"])
    version = mlflow.register_model(logged.model_uri, model_name).version

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, alias, version)
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, str(value))
    return version


def delta_version(spark, table):
    """Version of a Delta table, so that we know which data a model was trained on."""
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]
