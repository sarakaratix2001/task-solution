"""MinT reconciliation: makes the total, store and family forecasts match the sum of the series forecasts."""
import numpy as np
import pandas as pd

from settings import KEYS


def min_trace(series_forecast, total_forecast, belongs_to, series_variance, total_variance):
    difference = total_forecast - series_forecast @ belongs_to.T

    # W = variance matrix: adjustment = difference * (S W S' + W_total)^-1 * S W
    sw = belongs_to * series_variance
    weights = np.linalg.solve(sw @ belongs_to.T + np.diag(total_variance), sw)
    return np.maximum(series_forecast + difference @ weights, 0)


def to_rows(values, days, columns, method):
    """One row per day and column (store, family), ready to save."""
    table = pd.DataFrame(values, index=days, columns=columns)
    table = table.stack(["store_nbr", "family"], future_stack=True).rename("forecast").reset_index()
    table["date"] = table["date"].dt.date
    table["method"] = method
    return table


def check_totals(series, totals):
    """Stop if a total is not the sum of its series. Store 0 = all stores, family ALL = all families."""
    sums = pd.concat([
        series.groupby("date", as_index=False)["forecast"].sum().assign(store_nbr=0, family="ALL"),
        series.groupby(["store_nbr", "date"], as_index=False)["forecast"].sum().assign(family="ALL"),
        series.groupby(["family", "date"], as_index=False)["forecast"].sum().assign(store_nbr=0),
    ])
    check = totals.merge(sums, on=KEYS, suffixes=("", "_sum"))
    gap = (check["forecast"] - check["forecast_sum"]).abs().max()
    print(len(check), "totals checked, largest difference to the sum of the series:", round(gap, 6))
    if len(check) != len(sums) or len(check) != len(totals) or gap > 0.01:
        raise ValueError("a total is not the sum of its series")
