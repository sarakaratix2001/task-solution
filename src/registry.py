"""Save a trained model in MLflow and in the Model Registry. Used by all training notebooks."""
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

import base_model
import features
import forecaster
from base_model import RAW_COLUMNS, mae, mape, rmsle, wape
from settings import table_name
from utils import spark

CODE_FILES = [base_model.__file__, features.__file__, forecaster.__file__]      # saved with every model, it needs them to load


def register(model, example, model_name, alias, tags, code_files, predict_fn="predict", packages=("xgboost",)):
    """predict_fn: method that makes the output, "transform" for a preprocessing pipeline.
    packages:   what the model needs besides scikit-learn"""
    signature = infer_signature(example, getattr(model, predict_fn)(example))
    logged = mlflow.sklearn.log_model(model, "model", signature=signature, input_example=example,
                                      code_paths=code_files, pyfunc_predict_fn=predict_fn,
                                      serialization_format="cloudpickle",
                                      pip_requirements=["mlflow", "scikit-learn", "pandas", "numpy", *packages])
    version = mlflow.register_model(logged.model_uri, model_name).version

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, alias, version)
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, str(value))
    return version


def load_registered(alias, name="model_name"):
    """Load the version with this alias, for example "xgboost". name: job parameter with the name of the registered model"""
    return mlflow.sklearn.load_model(f"models:/{table_name(name)}@{alias}")


def registered_versions(models):
    """The registered version of every model, {alias: version}. Stops if the training of a model is not finished yet."""
    client = mlflow.MlflowClient()
    versions, missing = {}, []
    for model in models:
        try:
            version = client.get_model_version_by_alias(table_name("model_name"), model)
        except MlflowException as error:
            if "DOES_NOT_EXIST" not in str(error) and "NOT_FOUND" not in str(error):
                raise
            missing.append(model)
            continue
        if spark.catalog.tableExists(version.tags["forecast_table"]):
            versions[model] = version
        else:
            missing.append(model)
    if missing:
        raise ValueError(f"not trained yet: {', '.join(missing)} - wait until the ml job and the dl job are green, then start this job again")
    return versions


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


def overfitting_table(train_folds, validation_folds, train_error, test_error):
    """RMSLE on the training rows next to RMSLE on unseen days: validation for the folds, test for the final model."""
    names = [f"fold {number}" for number in range(1, len(train_folds) + 1)] + ["final model"]
    table = pd.DataFrame({"train": [*train_folds, train_error], "unseen": [*validation_folds, test_error]}, index=names)
    table["gap"] = table["unseen"] - table["train"]
    return table


def save_model(model, alias, test, params, validation_folds, train_folds=None, train_error=None, code_files=(), packages=("xgboost",)):
    """Last step of every training notebook, inside an MLflow run: forecast the test days, save the settings and scores,
    register the model with its alias. Returns the test days with the new column forecast.
    validation_folds, train_folds: RMSLE per fold. The baseline has no training errors, because it learns nothing.
    code_files, packages:          what the model needs besides CODE_FILES and scikit-learn"""
    test = test.assign(forecast=model.predict(test[RAW_COLUMNS]))
    metrics = {
        "cv_rmsle": np.mean(validation_folds),
        "cv_rmsle_std": np.std(validation_folds),
        "test_rmsle": rmsle(test["sales"], test["forecast"]),
        "test_wape": wape(test["sales"], test["forecast"]),
        "test_mae": mae(test["sales"], test["forecast"]),
        "test_mape": mape(test["sales"], test["forecast"]),
    }
    if train_folds is not None:
        metrics["cv_train_rmsle"] = np.mean(train_folds)
        metrics["train_rmsle"] = train_error
        overfitting = overfitting_table(train_folds, validation_folds, train_error, metrics["test_rmsle"])
        print(overfitting.round(4).to_string())
        mlflow.log_text(overfitting.to_csv(), "overfitting.csv")
    for family, rows in test.groupby("family"):
        name = family.replace(",", " ").replace("/", " ")           # not allowed in metric names
        metrics[f"test_rmsle_{name}"] = rmsle(rows["sales"], rows["forecast"])
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)

    # evaluate_models reads these tags
    tags = {name: metrics[name] for name in ["cv_rmsle", "cv_rmsle_std", "train_rmsle"] if name in metrics}
    tags["forecast_table"] = table_name("table")
    version = register(model, test[RAW_COLUMNS].head(), table_name("model_name"), alias, tags, [*CODE_FILES, *code_files],
                       packages=packages)
    print("test RMSLE", round(metrics["test_rmsle"], 4), "- WAPE", round(metrics["test_wape"], 1), "- registered version", version, "with alias", alias)
    return test
