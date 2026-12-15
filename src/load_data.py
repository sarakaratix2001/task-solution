"""Load the training data and save the forecasts. Used by all ML notebooks, so every model gets the same rows."""
import mlflow
import pandas as pd
from pyspark.sql import functions as F

from base_model import time_series_folds
from feature_table import get_features, get_split, table_or_create
from features import FEATURES, build_pipeline, prepare
from registry import delta_version, load_registered, register
from settings import KEYS, table_name
from utils import load_table, spark


def load_sales(columns=None, only_test=False):
    """Sales, split and features as a pandas table. columns: only these features (KEYS are always included), all if empty."""
    sales = get_split()
    features = get_features()
    if only_test:
        sales = sales.filter("split = 'test'")
    if columns:
        features = features.select(list(dict.fromkeys(KEYS + columns)))
    return sales.join(features, KEYS).toPandas().sort_values(KEYS).reset_index(drop=True)


def load_all_days(columns):
    """Like load_sales, but with every day of every series, because the LSTM reads the days one after the other.
    Days that are not in the split table have no sales value and are no target."""
    sales = get_split().select(KEYS + ["sales", "split"])
    first_day, last_day = sales.selectExpr("min(date)", "max(date)").first()
    features = get_features().select(list(dict.fromkeys(KEYS + columns)))
    features = features.filter(f"date BETWEEN '{first_day}' AND '{last_day}'")
    return features.join(sales, KEYS, "left").toPandas().sort_values(KEYS).reset_index(drop=True)


def save_table(spark, df, sources, target):
    """Save a pandas table as Delta table. sources: the tables it was made from."""
    load_table(spark.createDataFrame(df), sources, target, always=True)
    print(len(df), "rows written to", target)


def create_prepared():
    """Fit the preprocessing, save the prepared table and register the fitted preprocessing."""
    history, test = history_and_test(load_sales(FEATURES))

    # fit: only on training days before the first validation fold, so nothing leaks into the validation and test scores
    fit_rows = history.loc[time_series_folds(history["date"])[0][0]]
    preprocessing = build_pipeline().fit(fit_rows[FEATURES])
    print("fitted on", fit_rows["date"].min(), "-", fit_rows["date"].max())

    split_table, feature_table, target = table_name("split_table"), table_name("feature_table"), table_name("prepared_table")
    # transform: training and test days with the values learned above, nothing is fitted again
    parts = [pd.concat([rows[KEYS + ["sales", "split"]], prepare(preprocessing, rows)], axis=1) for rows in (history, test)]
    prepared = pd.concat(parts)
    save_table(spark, prepared, [split_table, feature_table], target)

    with mlflow.start_run(run_name="preprocessing", nested=True):
        mlflow.log_params({
            "feature_version": delta_version(spark, feature_table),
            "split_version": delta_version(spark, split_table),
            "fit_start": fit_rows["date"].min(),
            "fit_end": fit_rows["date"].max(),
        })
        version = register(preprocessing, fit_rows[FEATURES].head(), table_name("preprocessing_name"), "current",
                           {"table": target}, [], predict_fn="transform")
        print("registered version", version, "with alias current")


def get_prepared():
    """The prepared table. It is built if it does not exist or if the split or the features are newer."""
    return table_or_create("prepared_table", [table_name("split_table"), table_name("feature_table")], create_prepared)


def load_preprocessing():
    """The fitted preprocessing from the Model Registry, the same for XGBoost, the hybrids and the LSTM. Only for transform."""
    get_prepared()          # fits and registers it, if that was not done yet for this data
    return load_registered("current", "preprocessing_name")


def load_prepared(condition, base_join=""):
    """Sales, split and the features from the preprocessing notebook.
    condition: which rows, for example "split = 'test'"
    base_join: "inner" or "left" adds the column base_forecast (as log1p, like the target), inner keeps only days with a base forecast"""
    df = get_prepared().filter(condition)
    if base_join:
        base = spark.table(table_name("base_table")).select(*KEYS, F.log1p("forecast").alias("base_forecast"))
        df = df.join(base, KEYS, base_join)
    return df.toPandas().sort_values(KEYS).reset_index(drop=True)


def history_and_test(df):
    """Split into history (train + validation, for tuning and training) and test (only for the final score)."""
    history = df[df["split"] != "test"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(len(history), "rows history,", len(test), "rows test")
    return history, test


def save_forecasts(fold_forecasts, test, sources, target):
    """Save the forecasts of the folds and of the test days in one table. Returns them as a pandas table."""
    forecasts = pd.concat([*fold_forecasts, test[KEYS + ["sales", "forecast", "split"]]])
    forecasts["forecast"] = forecasts["forecast"].astype(float)
    save_table(spark, forecasts, sources, target)
    return forecasts
