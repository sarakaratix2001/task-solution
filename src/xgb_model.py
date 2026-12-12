"""XGBoost model for sales: alone, or combined with the base model (hybrid)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from features import FEATURES, SKEWED, build_pipeline


class XGBSales(RegressorMixin, BaseEstimator):
    """Preprocessing and XGBoost, trained on log1p(sales).

    hybrid="":         XGBoost alone
    hybrid="residual": XGBoost learns the error of the base model, the forecast is base forecast + correction
    hybrid="feature":  the base forecast is one more input column
    Both hybrids need the column base_forecast."""

    def __init__(self, hybrid="", n_estimators=300, max_depth=8, learning_rate=0.05, min_child_weight=10,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0):
        self.hybrid = hybrid
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight    # minimum number of rows in a leaf
        self.subsample = subsample                  # share of the rows per tree
        self.colsample_bytree = colsample_bytree    # share of the features per tree
        self.reg_lambda = reg_lambda                # L2 penalty
        self.reg_alpha = reg_alpha                  # L1 penalty
        self.gamma = gamma                          # minimum gain for a split

    def fit(self, X, y):
        target = np.log1p(np.asarray(y, dtype=float))
        if self.hybrid == "residual":
            target = target - np.log1p(X["base_forecast"].to_numpy())

        self.columns_ = FEATURES
        skewed_columns = SKEWED
        if self.hybrid == "feature":
            self.columns_ = FEATURES + ["base_forecast"]
            skewed_columns = SKEWED + ["base_forecast"]

        xgb = XGBRegressor(n_estimators=self.n_estimators, max_depth=self.max_depth,
                           learning_rate=self.learning_rate, min_child_weight=self.min_child_weight,
                           subsample=self.subsample, colsample_bytree=self.colsample_bytree,
                           reg_lambda=self.reg_lambda, reg_alpha=self.reg_alpha, gamma=self.gamma,
                           tree_method="hist", random_state=1)
        preprocessing = build_pipeline(skewed_columns)
        rows = preprocessing.fit_transform(X[self.columns_])
        xgb.fit(rows, target)
        self.sigma_ = float(np.sqrt(np.mean((target - xgb.predict(rows)) ** 2)))     # RMSLE on the training rows
        self.pipeline_ = Pipeline(preprocessing.steps + [("xgboost", xgb)])
        return self

    def predict(self, X):
        log_forecast = self.pipeline_.predict(X[self.columns_])
        if self.hybrid == "residual":
            log_forecast = log_forecast + np.log1p(X["base_forecast"].to_numpy())
        return np.maximum(np.expm1(log_forecast), 0)                         # back to sales, never negative

    def feature_importance(self):
        names = self.pipeline_.named_steps["preprocess"].get_feature_names_out()
        importance = pd.Series(self.pipeline_.named_steps["xgboost"].feature_importances_, index=names)
        return importance.sort_values(ascending=False)


class RawForecaster(BaseEstimator):
    """Forecast from raw input: store_nbr, family, date and onpromotion.
    The features of the 16 forecast days are saved with the model, because they come from past sales."""

    def __init__(self, model, features, base_model=None):
        self.model = model
        self.features = features
        self.base_model = base_model

    def predict(self, X):
        keys = ["store_nbr", "family", "date"]
        raw = X[keys + ["onpromotion"]].copy()
        raw["date"] = pd.to_datetime(raw["date"])
        features = self.features.drop(columns="onpromotion")
        features["date"] = pd.to_datetime(features["date"])

        df = raw.merge(features, on=keys, how="left", indicator=True)
        if (df["_merge"] != "both").any():
            raise ValueError("this model can only forecast the 16 days after its training data")
        if self.base_model is not None:
            df["base_forecast"] = self.base_model.predict(raw)
        return self.model.predict(df)
