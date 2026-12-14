"""Feature columns and preprocessing for the training notebooks."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

NUMBERS = ["oil_lag_16", "days_since_start", "zero_share_28"]

# many small and a few very large values, so log1p first
SKEWED = ["onpromotion", "onpromotion_avg_28", "transactions_lag_16",
          "sales_lag_21", "sales_lag_28", "sales_lag_35", "sales_lag_42",
          "sales_avg_7", "sales_avg_28", "sales_avg_91", "sales_std_28", "sales_weekday_avg"]

ONE_HOT = ["store_type"]     # only 5 values
LABELS = ["store_nbr", "family", "city", "state", "cluster", "day_of_week", "month", "day_of_month"]

BINARY = ["is_weekend", "is_payday", "is_national_holiday", "is_regional_holiday", "is_local_holiday",
          "is_event", "is_earthquake", "is_work_day"]

FEATURES = NUMBERS + SKEWED + ONE_HOT + LABELS + BINARY


def build_pipeline() -> Pipeline:
    """Preprocessing pipeline. Fit it on the training rows only."""
    numbers = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    skewed = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # OrdinalEncoder = label encoding for features (sklearn's LabelEncoder is only for the target)
    labels = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    preprocess = ColumnTransformer([
        ("numbers", numbers, NUMBERS),
        ("skewed", skewed, SKEWED),
        ("one_hot", one_hot, ONE_HOT),
        ("labels", labels, LABELS),
        ("binary", "passthrough", BINARY),
    ], verbose_feature_names_out=False)
    preprocess.set_output(transform="pandas")

    return Pipeline([("preprocess", preprocess)])


def prepare(preprocessing, df):
    """Finished model inputs. The encoded store and family get new names, because the table also keeps the real ones.
    float32 is what XGBoost uses inside, and it needs half the memory."""
    inputs = preprocessing.transform(df[FEATURES]).astype("float32")
    return inputs.rename(columns={"store_nbr": "store_code", "family": "family_code"})


def feature_group(name):
    """Group of a feature, to add up the importance of similar features."""
    if name == "base_forecast":
        return "base forecast"
    if name.startswith("sales_") or name == "zero_share_28":
        return "sales features"
    if name.startswith("onpromotion"):
        return "promotion"
    if name.startswith("store_") or name in ["city", "state", "cluster", "transactions_lag_16"]:
        return "store"
    if name.endswith("_holiday") or name in ["is_event", "is_earthquake", "is_work_day"]:
        return "holidays and events"
    if name in ["family", "family_code"]:
        return "family"
    if name == "oil_lag_16":
        return "oil"
    return "calendar and trend"
