"""MinT reconciliation: makes the total, store and family forecasts match the sum of the series forecasts."""
import numpy as np


def min_trace(series_forecast, total_forecast, belongs_to, series_variance, total_variance):
    difference = total_forecast - series_forecast @ belongs_to.T

    # W = variance matrix: adjustment = difference * (S W S' + W_total)^-1 * S W
    sw = belongs_to * series_variance
    weights = np.linalg.solve(sw @ belongs_to.T + np.diag(total_variance), sw)
    return np.maximum(series_forecast + difference @ weights, 0)
