"""Baseline and base model. Both work with log1p(sales), like XGBoost: log1p(sales) in, log1p(forecast) out.
MLflow saves this file with the model, so it must not import other project files."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

SERIES = ["store_nbr", "family"]
RAW_COLUMNS = ["store_nbr", "family", "date", "onpromotion"]
HOLIDAYS = ["is_national_holiday", "is_regional_holiday", "is_local_holiday", "is_event", "is_earthquake"]


def rmsle(actual, forecast):
    """Root mean squared log error."""
    error = np.log1p(forecast) - np.log1p(actual)
    return float(np.sqrt(np.mean(error ** 2)))


def wape(actual, forecast):
    """Total absolute error as percent of total sales."""
    return float(np.abs(forecast - actual).sum() / np.sum(actual) * 100)


def mae(actual, forecast):
    """Mean absolute error, in units per store, family and day."""
    return float(np.abs(forecast - actual).mean())


def mape(actual, forecast):
    """Mean absolute error as percent of the real sales. Only days with sales, because it divides by them."""
    sold = np.asarray(actual) > 0
    return float((np.abs(forecast - actual)[sold] / actual[sold]).mean() * 100)


def sold_series(past):
    """Stores and families with at least one sale in the past days. past: only days before the forecast, never the test days"""
    sold = past.loc[past["sales"] > 0, SERIES].drop_duplicates()
    return set(zip(sold["store_nbr"], sold["family"]))


def zero_if_never_sold(forecast, rows, sold):
    """Forecast 0 for series that never sold anything before the forecast days. sold: result of sold_series"""
    has_sold = [series in sold for series in zip(rows["store_nbr"], rows["family"])]
    return np.where(has_sold, forecast, 0)


def time_series_folds(dates, n_folds=4, horizon=16):
    """Expanding windows as (train rows, validation rows), oldest fold first.
    Split by date and not by row, because every date has one row per series."""
    dates = pd.to_datetime(dates).to_numpy()
    one_day = np.timedelta64(1, "D")
    folds = []
    for i in range(n_folds, 0, -1):
        validation_end = dates.max() - (i - 1) * horizon * one_day
        train_end = validation_end - horizon * one_day
        train_rows = np.where(dates <= train_end)[0]
        validation_rows = np.where((dates > train_end) & (dates <= validation_end))[0]
        folds.append((train_rows, validation_rows))
    return folds


def fourier_columns(name, pairs):
    """Names of the sin and cos columns in the feature table, for example week_sin_1 and week_cos_1."""
    return [f"{name}_{wave}_{k}" for k in range(1, pairs + 1) for wave in ["sin", "cos"]]


# columns of the feature table for the base model
WEEK = fourier_columns("week", 3)                              # 3 pairs are enough for any weekly pattern
CALENDAR = ["days_since_start", *WEEK, *fourier_columns("month", 2), *fourier_columns("year", 2), "is_new_year"]
BASE_FEATURES = CALENDAR + ["onpromotion"] + HOLIDAYS


class SeasonalNaive(RegressorMixin, BaseEstimator):
    """Baseline: repeat the last 7 days of each series."""

    def fit(self, X, y):
        df = X[SERIES].copy()
        df["log_sales"] = np.asarray(y)
        dates = pd.to_datetime(X["date"])
        df["weekday"] = dates.dt.dayofweek
        df = df[dates > dates.max() - pd.Timedelta(days=7)]
        self.last_week_ = df
        return self

    def predict(self, X):
        df = X[SERIES].copy()
        df["weekday"] = pd.to_datetime(X["date"]).dt.dayofweek
        df = df.merge(self.last_week_, on=SERIES + ["weekday"], how="left")
        return df["log_sales"].fillna(0).to_numpy()


class TrendFourierModel(RegressorMixin, BaseEstimator):
    """One ridge regression per store and family.
    Inputs from the feature table: linear trend, Fourier terms (week, month, year), promotion and holidays.

    half_life:      a training day this many days ago counts half as much as the last one
    alpha:          ridge penalty
    monthly_order:  number of sin/cos pairs for the month, 0 = none
    yearly_order:   number of sin/cos pairs for the year, 0 = none
    """

    def __init__(self, half_life=20, alpha=1.0, monthly_order=0, yearly_order=0):
        self.half_life = half_life
        self.alpha = alpha
        self.monthly_order = monthly_order
        self.yearly_order = yearly_order

    def columns(self):
        return ["days_since_start", *WEEK, *fourier_columns("month", self.monthly_order),
                *fourier_columns("year", self.yearly_order), "onpromotion", "is_new_year", *HOLIDAYS]

    def make_inputs(self, X):
        inputs = X[self.columns()].astype(float)
        inputs["days_since_start"] = inputs["days_since_start"] / 365.25             # trend per year
        inputs["onpromotion"] = np.log1p(inputs["onpromotion"])
        return inputs.to_numpy()

    def fit(self, X, y):
        inputs = self.make_inputs(X)
        target = np.asarray(y)
        days_ago = (X["days_since_start"].max() - X["days_since_start"]).to_numpy()
        weights = 0.5 ** (days_ago / self.half_life)

        self.models_ = {}
        for series, rows in X.groupby(SERIES).indices.items():
            self.models_[series] = Ridge(alpha=self.alpha).fit(inputs[rows], target[rows], sample_weight=weights[rows])
        return self

    def predict(self, X):
        inputs = self.make_inputs(X)
        forecast = np.zeros(len(X))                                # 0 for series that never sold
        for series, rows in X.groupby(SERIES).indices.items():
            if series in self.models_:
                forecast[rows] = self.models_[series].predict(inputs[rows])
        return np.maximum(forecast, 0)                             # sales are never negative
