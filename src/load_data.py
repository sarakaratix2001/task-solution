"""Load the training data and save the forecasts. Used by all ML notebooks, so every model gets the same rows."""
import pandas as pd
from pyspark.sql import functions as F

from settings import KEYS, gold_name
from utils import get_spark, load_table


def load_sales(columns=None, only_test=False):
    """Sales, split and features as a pandas table. columns: only these features, all if empty."""
    sales = get_spark().table(gold_name("split_table"))
    features = get_spark().table(gold_name("feature_table"))
    if only_test:
        sales = sales.filter("split = 'test'")
    if columns:
        features = features.select(columns)
    return sales.join(features, KEYS).toPandas().sort_values(KEYS).reset_index(drop=True)


def load_prepared(condition, base_join=""):
    """Sales, split and the features from the preprocessing notebook.
    condition: which rows, for example "split = 'test'"
    base_join: "inner" or "left" adds the column base_forecast (as log1p, like the target), inner keeps only days with a base forecast"""
    df = get_spark().table(gold_name("prepared_table")).filter(condition)
    if base_join:
        base = get_spark().table(gold_name("base_table")).select(*KEYS, F.log1p("forecast").alias("base_forecast"))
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
    load_table(get_spark().createDataFrame(forecasts), sources, target, always=True)
    print(len(forecasts), "rows written to", target)
    return forecasts
