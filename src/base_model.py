"""Baseline and base model. MLflow saves this file with the model, so it must not import other project files."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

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


def neg_log_likelihood(actual, forecast, sigma):
    """Mean negative log-likelihood of log1p(sales) for normal errors with standard deviation sigma.
    Lower is better. Unlike RMSLE it also punishes a model that is too sure of itself (sigma too small)."""
    error = np.log1p(forecast) - np.log1p(actual)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + error ** 2 / (2 * sigma ** 2)))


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


def fourier(position, order):
    """sin and cos columns. position counts full cycles: 0.5 is half a week, month or year."""
    columns = []
    for k in range(1, order + 1):
        columns.append(np.sin(2 * np.pi * k * position))
        columns.append(np.cos(2 * np.pi * k * position))
    return columns


class SeasonalNaive(RegressorMixin, BaseEstimator):
    """Baseline: repeat the last 7 days of each series."""

    def fit(self, X, y):
        df = X[SERIES].copy()
        df["sales"] = np.asarray(y)
        dates = pd.to_datetime(X["date"])
        df["weekday"] = dates.dt.dayofweek
        df = df[dates > dates.max() - pd.Timedelta(days=7)]
        self.last_week_ = df
        return self

    def predict(self, X):
        df = X[SERIES].copy()
        df["weekday"] = pd.to_datetime(X["date"]).dt.dayofweek
        df = df.merge(self.last_week_, on=SERIES + ["weekday"], how="left")
        return df["sales"].fillna(0).to_numpy()


class TrendFourierModel(RegressorMixin, BaseEstimator):
    """One ridge regression per store and family on log1p(sales).
    Inputs: linear trend, Fourier terms (week, month, year), promotion and holidays.

    half_life:      a training day this many days ago counts half as much as the last one
    alpha:          ridge penalty
    monthly_order:  number of sin/cos pairs for the month, 0 = none
    yearly_order:   number of sin/cos pairs for the year, 0 = none
    holidays:       table with store_nbr, date and the HOLIDAYS columns
    """

    def __init__(self, holidays=None, half_life=20, alpha=1.0, monthly_order=0, yearly_order=0):
        self.holidays = holidays
        self.half_life = half_life
        self.alpha = alpha
        self.monthly_order = monthly_order
        self.yearly_order = yearly_order

    def make_inputs(self, X):
        dates = pd.to_datetime(X["date"])
        days = (dates - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
        years = days / 365.25
        weeks = dates.dt.dayofweek.to_numpy() / 7
        months = (dates.dt.day / dates.dt.days_in_month).to_numpy()

        columns = [years]                                          # trend
        columns += fourier(weeks, 3)                               # 3 pairs are enough for any weekly pattern
        columns += fourier(months, self.monthly_order)
        columns += fourier(years, self.yearly_order)
        columns.append(np.log1p(X["onpromotion"].to_numpy(dtype=float)))
        columns.append((dates.dt.dayofyear == 1).to_numpy(dtype=float))      # stores closed on 1 January

        if self.holidays is not None:
            holidays = self.holidays.copy()
            holidays["date"] = pd.to_datetime(holidays["date"])
            rows = pd.DataFrame({"store_nbr": X["store_nbr"].to_numpy(), "date": dates.to_numpy()})
            rows = rows.merge(holidays, on=["store_nbr", "date"], how="left")
            for name in HOLIDAYS:
                columns.append(rows[name].fillna(0).to_numpy(dtype=float))

        return days, np.column_stack(columns)

    def fit(self, X, y):
        days, inputs = self.make_inputs(X)
        target = np.log1p(np.asarray(y, dtype=float))
        weights = 0.5 ** ((days.max() - days) / self.half_life)
        penalty = self.alpha * np.eye(inputs.shape[1])

        squared_error = 0
        self.models_ = {}
        for series, rows in X.groupby(SERIES).indices.items():
            w = weights[rows]
            x_mean = np.average(inputs[rows], axis=0, weights=w)
            y_mean = np.average(target[rows], weights=w)
            x = inputs[rows] - x_mean
            xw = x.T * w
            # weighted ridge regression: (X'WX + penalty) * coef = X'Wy
            coef = np.linalg.solve(xw @ x + penalty, xw @ (target[rows] - y_mean))
            intercept = y_mean - x_mean @ coef
            self.models_[series] = (intercept, coef)
            squared_error += np.sum(w * (target[rows] - intercept - inputs[rows] @ coef) ** 2)
        self.sigma_ = float(np.sqrt(squared_error / weights.sum()))          # RMSLE on the training rows, recent days count more
        return self

    def predict(self, X):
        _, inputs = self.make_inputs(X)
        forecast = np.zeros(len(X))                                # 0 for series that never sold
        for series, rows in X.groupby(SERIES).indices.items():
            if series in self.models_:
                intercept, coef = self.models_[series]
                forecast[rows] = np.expm1(intercept + inputs[rows] @ coef)
        return np.maximum(forecast, 0)
