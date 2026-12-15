"""Sales forecast with MyLSTM: one network for all stores and families."""
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from torch import nn

from base_model import rmsle, wape
from features import FEATURES, LABELS
from MyLSTM import MyLSTM

PAST = 56          # days the LSTM reads (8 weeks)
HORIZON = 16       # days it forecasts
EMBEDDING = 6      # numbers the network learns per store, family, weekday, ...


def split_columns(prepared):
    """Columns the network can calculate with, and label codes. Code 0 is for unknown labels."""
    numbers = prepared.drop(columns=LABELS).astype("float32")
    labels = (prepared[LABELS] + 1).astype("int32")
    return numbers, labels


class SalesData:
    """All days as tensors: series x days. A series is one store and family.

    df needs store_nbr, family, date, sales and all FEATURES. Days without sales value are no target.
    preprocessing: already fitted, the same as for XGBoost. Here it is only used for transform."""

    def __init__(self, df, preprocessing, first_forecast_day):
        dates = pd.to_datetime(df["date"])
        self.series = df[["store_nbr", "family"]].drop_duplicates().sort_values(["store_nbr", "family"]).reset_index(drop=True)
        self.dates = pd.date_range(dates.min(), dates.max())
        self.first_forecast_day = self.day(first_forecast_day)

        train_rows = (dates < pd.Timestamp(first_forecast_day)) & df["sales"].notna()

        # A closed store says nothing about demand, so these days are no target. On 1 January all stores are closed, that stays.
        store_sales = df.groupby(["store_nbr", "date"])["sales"].transform("sum")
        is_closed = train_rows & (store_sales == 0) & (dates.dt.dayofyear > 1)
        self.preprocessing = preprocessing
        numbers, labels = split_columns(preprocessing.transform(df[FEATURES]))
        self.number_names = list(numbers.columns)
        self.label_sizes = (labels.max() + 1).tolist()

        row = df.merge(self.series.reset_index(names="row"), on=["store_nbr", "family"], how="left")["row"].to_numpy()
        day = (dates - self.dates[0]).dt.days.to_numpy()
        shape = (len(self.series), len(self.dates))
        self.sales = self.to_tensor(shape, row, day, np.log1p(df["sales"].fillna(0)), "float32")
        self.known = self.to_tensor(shape, row, day, df["sales"].notna() & ~is_closed, "bool")
        self.numbers = self.to_tensor((*shape, numbers.shape[1]), row, day, numbers, "float32")
        self.labels = self.to_tensor((*shape, labels.shape[1]), row, day, labels, "int32")

    def to_tensor(self, shape, row, day, values, dtype):
        array = np.zeros(shape, dtype=dtype)
        array[row, day] = values.to_numpy()
        return torch.tensor(array)

    def to(self, device):
        for name in ["sales", "known", "numbers", "labels"]:
            setattr(self, name, getattr(self, name).to(device))
        return self

    def day(self, date):
        return (pd.Timestamp(date) - self.dates[0]).days

    def windows(self, last_day, step):
        """(series, first forecast day) for training. All forecast days are on or before last_day.
        step: days between two windows of the same series."""
        first_days = torch.arange(last_day - HORIZON + 1, PAST - 1, -step)
        series = torch.arange(len(self.series))
        windows = torch.cartesian_prod(series, first_days)
        has_target = torch.stack([self.known[:, d:d + HORIZON].any(dim=1).cpu() for d in first_days], dim=1)
        return windows[has_target.flatten()]

    def rows(self, windows, from_day, to_day):
        """Series and days of the windows, as index. Day 0 is the first forecast day."""
        windows = windows.to(self.sales.device)
        return windows[:, :1], windows[:, 1:] + torch.arange(from_day, to_day, device=self.sales.device)

    def batch(self, windows):
        """Past sales, then numbers and labels of the past days and of the forecast days."""
        past, future = self.rows(windows, -PAST, 0), self.rows(windows, 0, HORIZON)
        return self.sales[past], self.numbers[past], self.labels[past], self.numbers[future], self.labels[future]

    def target(self, windows):
        future = self.rows(windows, 0, HORIZON)
        return self.sales[future], self.known[future]

    def sold_before(self):
        """1 for series with at least one sale before the first forecast day, 0 for the others: they get the forecast 0."""
        return (self.sales[:, :self.first_forecast_day] > 0).any(dim=1).cpu().numpy().astype(float)

    def all_series(self, first_day):
        """One window per series."""
        return torch.cartesian_prod(torch.arange(len(self.series)), torch.tensor([first_day]))


class SalesLSTM(nn.Module):
    """MyLSTM reads the past days and goes on through the 16 forecast days. One linear layer turns its output of each
    forecast day into sales. The sales of the forecast days are unknown, so that column is 0 there."""

    def __init__(self, n_numbers, label_sizes, hidden_size=64, peephole=False):
        super().__init__()
        # label codes are no amounts: store 40 is not twice store 20. So every label gets a few learned numbers.
        self.embeddings = nn.ModuleList([nn.Embedding(size, EMBEDDING) for size in label_sizes])
        self.lstm = MyLSTM(2 + n_numbers + EMBEDDING * len(label_sizes), hidden_size, peephole)
        self.output = nn.Linear(hidden_size, 1)

    def embed(self, labels):
        return torch.cat([embedding(labels[:, :, i]) for i, embedding in enumerate(self.embeddings)], dim=2)

    def forward(self, sales, past_numbers, past_labels, future_numbers, future_labels):
        return self.forecast(sales, past_numbers, self.embed(past_labels), future_numbers, self.embed(future_labels))

    def forecast(self, sales, past_numbers, past_vectors, future_numbers, future_vectors):
        # the LSTM sees the sales compared with the average of the last 4 weeks, so large and small series look alike
        level = sales[:, -28:].mean(dim=1, keepdim=True)
        sales_column = nn.functional.pad(sales - level, (0, HORIZON))
        days_ahead = nn.functional.pad(torch.arange(1, HORIZON + 1, device=sales.device) / HORIZON, (PAST, 0))
        days = torch.cat([
            sales_column[:, :, None],
            days_ahead[None, :, None].expand(len(sales), -1, 1),
            torch.cat([past_numbers, future_numbers], dim=1),
            torch.cat([past_vectors, future_vectors], dim=1),
        ], dim=2)
        outputs, _ = self.lstm(days)
        return self.output(outputs[:, PAST:]).squeeze(2) + level


def evaluate(network, data, windows, batch_size=4096):
    """RMSLE and WAPE of the network on these windows.
    The target is log1p(sales), so the root of the squared error is the RMSLE. For the WAPE both go back to sales."""
    network.eval()
    squared_error, count, absolute_error, total_sales = 0.0, 0, 0.0, 0.0
    with torch.no_grad():
        for rows in windows.split(batch_size):
            target, known = data.target(rows)
            forecast, target = network(*data.batch(rows)).clamp(min=0)[known], target[known]
            squared_error += ((forecast - target) ** 2).sum().item()
            count += len(target)
            absolute_error += (forecast.expm1() - target.expm1()).abs().sum().item()
            total_sales += target.expm1().sum().item()
    return float(np.sqrt(squared_error / count)), absolute_error / total_sales * 100


def train_epochs(network, data, step, epochs, validate=True, learning_rate=0.002, batch_size=1024):
    """Train and give back (epoch, errors, forecast) after every epoch.
    errors: RMSLE and WAPE on the training days and on the 16 validation days
    validate: False for the final model. The 16 days after its training days are the test period, and that is scored only once, at the end
    step: days between two training windows of the same series.
    The training error is measured like the validation error and like in the other models: after the epoch, on all training days,
    every day once (windows that do not overlap)."""
    last_day = data.first_forecast_day - 1
    windows, all_days = data.windows(last_day, step), data.windows(last_day, HORIZON)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)      # smaller steps every epoch
    for epoch in range(1, epochs + 1):
        network.train()
        for rows in torch.randperm(len(windows)).split(batch_size):
            target, known = data.target(windows[rows])
            error = (network(*data.batch(windows[rows])) - target)[known]
            loss = (error ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
        schedule.step()

        train, train_wape = evaluate(network, data, all_days)
        errors, forecast = {"train": train, "train_wape": train_wape}, None
        if validate:
            forecast = predict_window(network, data)
            errors["validation"] = rmsle(forecast["sales"], forecast["forecast"])
            errors["validation_wape"] = wape(forecast["sales"], forecast["forecast"])
        yield epoch, errors, forecast


def predict_window(network, data):
    """Sales forecast of all series for the 16 days after the training days, as table. Only days with a sales value."""
    first_day = data.first_forecast_day
    windows = data.all_series(first_day)
    network.eval()
    with torch.no_grad():
        forecast = network(*data.batch(windows)).cpu().numpy()
    target, known = (x.cpu().numpy() for x in data.target(windows))

    table = data.series.loc[np.repeat(data.series.index, HORIZON)].reset_index(drop=True)
    table["date"] = np.tile(data.dates[first_day:first_day + HORIZON], len(data.series))
    table["sales"] = np.expm1(target.flatten().astype(float))
    table["forecast"] = np.maximum(np.expm1(forecast.flatten().astype(float)), 0)      # never negative
    table["forecast"] *= np.repeat(data.sold_before(), HORIZON)                        # never sold = 0
    return table[known.flatten()].reset_index(drop=True)


class LSTMForecaster(BaseEstimator):
    """Forecast from raw input: store_nbr, family, date and onpromotion.
    The preprocessing, the past days and the features of the 16 forecast days are saved with the model."""

    def __init__(self, network, data, features):
        self.network = network.cpu().eval()
        self.series = data.series
        self.sold = data.sold_before()
        self.preprocessing = data.preprocessing
        self.past = [x.cpu() for x in data.batch(data.all_series(data.first_forecast_day))[:3]]
        self.features = features.assign(date=pd.to_datetime(features["date"])).reset_index(drop=True)

    def predict(self, X):
        keys = ["store_nbr", "family", "date"]
        raw = X[keys + ["onpromotion"]].assign(date=pd.to_datetime(X["date"]))
        df = self.features.merge(raw, on=keys, how="left", suffixes=("_saved", ""))
        df["onpromotion"] = df["onpromotion"].fillna(df["onpromotion_saved"])
        df = df.merge(self.series.reset_index(names="row"), on=["store_nbr", "family"])
        df["day"] = (df["date"] - df["date"].min()).dt.days

        numbers, labels = split_columns(self.preprocessing.transform(df[FEATURES]))
        future_numbers = torch.zeros(len(self.series), HORIZON, numbers.shape[1])
        future_labels = torch.zeros(len(self.series), HORIZON, labels.shape[1], dtype=torch.int32)
        rows, days = df["row"].to_numpy(), df["day"].to_numpy()
        future_numbers[rows, days] = torch.tensor(numbers.to_numpy())
        future_labels[rows, days] = torch.tensor(labels.to_numpy())
        with torch.no_grad():
            forecast = self.network(*self.past, future_numbers, future_labels).numpy()
        df["forecast"] = np.maximum(np.expm1(forecast[rows, days].astype(float)), 0) * self.sold[rows]      # never sold = 0

        result = raw.merge(df[keys + ["forecast"]], on=keys, how="left")["forecast"]
        if result.isna().any():
            raise ValueError("this model can only forecast the 16 days after its training data")
        return result.to_numpy()
