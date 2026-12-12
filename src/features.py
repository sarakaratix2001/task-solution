"""Model features and their sklearn preprocessing, shared by the training notebooks."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from utils import FEATURE_TYPES

# Columns of the feature table by the way they are prepared
NUMBERS = ["oil_lag_16", "days_since_start", "zero_share_28"]
SKEWED = ["onpromotion", "onpromotion_avg_28", "transactions_lag_16",
          "sales_lag_21", "sales_lag_28", "sales_lag_35", "sales_lag_42",
          "sales_avg_7", "sales_avg_28", "sales_avg_91", "sales_std_28", "sales_weekday_avg"]
ONE_HOT = ["store_type"]                                  # no order and only 5 values: 5 small columns
LABELS = ["store_nbr", "family", "city", "state", "cluster", "day_of_week", "month", "day_of_month"]   # many values or an order
BINARY = FEATURE_TYPES["binary"]
FEATURES = [*NUMBERS, *SKEWED, *ONE_HOT, *LABELS, *BINARY]


def build_pipeline() -> Pipeline:
    """The preprocessing as one sklearn Pipeline, not fitted yet. Fit it on training rows only:
    that is where it learns the medians, averages and categories."""
    numbers = Pipeline(steps=[("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    skewed = Pipeline(steps=[("impute", SimpleImputer(strategy="median")),
                             ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())])
    # OrdinalEncoder is the label encoder for features: LabelEncoder only takes the target column
    label_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocess = ColumnTransformer([("numbers", numbers, NUMBERS),
                                    ("skewed", skewed, SKEWED),
                                    ("one_hot", one_hot_encoder, ONE_HOT),
                                    ("labels", label_encoder, LABELS),
                                    ("binary", "passthrough", BINARY)],
                                   verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline(steps=[("preprocess", preprocess)])
