"""Wrapper for the registered models: raw input in, sales forecast out."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from features import prepare


class RawForecaster(BaseEstimator):
    """Forecast from raw input: store_nbr, family, date and onpromotion.

    features:       rows of the feature table for the 16 forecast days, saved with the model because they come from past sales
    preprocessing:  fitted pipeline from the preprocessing notebook, only for XGBoost and the hybrids
    base_model:     fitted base model, only for the hybrids
    residual:       True if the model forecasts the error of the base model"""

    def __init__(self, model, features, preprocessing=None, base_model=None, residual=False):
        self.model = model
        self.features = features
        self.preprocessing = preprocessing
        self.base_model = base_model
        self.residual = residual

    def predict(self, X):
        keys = ["store_nbr", "family", "date"]
        raw = X[keys + ["onpromotion"]].copy()
        raw["date"] = pd.to_datetime(raw["date"])
        features = self.features.drop(columns="onpromotion")
        features["date"] = pd.to_datetime(features["date"])

        df = raw.merge(features, on=keys, how="left", indicator=True)
        if (df["_merge"] != "both").any():
            raise ValueError("this model can only forecast the 16 days after its training data")

        inputs = df
        if self.preprocessing is not None:
            inputs = prepare(self.preprocessing, df)
            if self.base_model is not None:
                inputs["base_forecast"] = self.base_model.predict(df)
            inputs = inputs[self.model.feature_names_in_]
        log_forecast = self.model.predict(inputs)
        if self.residual:
            log_forecast = log_forecast + self.base_model.predict(df)
        return np.maximum(np.expm1(log_forecast), 0)               # back to sales, never negative
