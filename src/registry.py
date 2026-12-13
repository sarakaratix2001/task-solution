"""Save a trained model in MLflow and in the Model Registry."""
import mlflow
from mlflow.models import infer_signature


def register(model, example, model_name, alias, tags, code_files, packages=("xgboost",)):
   
    signature = infer_signature(example, model.predict(example))
    logged = mlflow.sklearn.log_model(model, "model", signature=signature, input_example=example,
                                      code_paths=code_files, serialization_format="cloudpickle",
                                      pip_requirements=["mlflow", "scikit-learn", "pandas", "numpy", *packages])
    version = mlflow.register_model(logged.model_uri, model_name).version

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, alias, version)
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, str(value))
    return version


def delta_version(spark, table):
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]
