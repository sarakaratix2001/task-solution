"""Save a trained model in MLflow and in the Model Registry. Used by all training notebooks."""
import mlflow
from mlflow.models import infer_signature

from base_model import rmsle


def register(model, example, model_name, alias, tags, code_files, predict_fn="predict"):
    """predict_fn: method that makes the output, "transform" for a preprocessing pipeline."""
    signature = infer_signature(example, getattr(model, predict_fn)(example))
    logged = mlflow.sklearn.log_model(model, "model", signature=signature, input_example=example,
                                      code_paths=code_files, pyfunc_predict_fn=predict_fn,
                                      serialization_format="cloudpickle",
                                      pip_requirements=["mlflow", "scikit-learn", "pandas", "numpy", "xgboost"])
    version = mlflow.register_model(logged.model_uri, model_name).version

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, alias, version)
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, str(value))
    return version


def delta_version(spark, table):
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]


def data_params(spark, tables, history, test, n_folds):
    """What a model was trained on, for MLflow. tables: {"feature": table name, ...}"""
    params = {
        "train_start": history["date"].min(),
        "train_end": history["date"].max(),
        "test_end": test["date"].max(),
        "folds": n_folds,
    }
    for name, table in tables.items():
        params[f"{name}_table"] = table
        params[f"{name}_version"] = delta_version(spark, table)
    return params


def log_and_register(model, example, model_name, alias, metrics, test, forecast_table, code_files, overfitting=None):
    """Save the scores of a final model in the active MLflow run and register it with an alias.
    metrics: cv_rmsle, cv_rmsle_std and, if the model has them, train_rmsle and others
    test:    the test days with the columns family, sales and forecast"""
    mlflow.log_metrics(metrics)
    mlflow.log_metric("test_rmsle", rmsle(test["sales"], test["forecast"]))
    for family, rows in test.groupby("family"):
        name = family.replace(",", " ").replace("/", " ")           # not allowed in metric names
        mlflow.log_metric(f"test_rmsle_{name}", rmsle(rows["sales"], rows["forecast"]))
    if overfitting is not None:
        mlflow.log_text(overfitting.to_csv(), "overfitting.csv")

    # evaluate_models reads these tags
    tags = {name: metrics[name] for name in ["cv_rmsle", "cv_rmsle_std", "train_rmsle"] if name in metrics}
    tags["forecast_table"] = forecast_table
    version = register(model, example, model_name, alias, tags, code_files)
    print("registered version", version, "with alias", alias)
