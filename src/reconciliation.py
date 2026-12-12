"""MinT reconciliation: makes the total, store and family forecasts match the sum of the series forecasts."""
import numpy as np


def min_trace(series_forecast, total_forecast, belongs_to, series_variance, total_variance):
    """Adjust the series forecasts so that their sums get closer to the direct forecasts of the totals.

    series_forecast:  days x series
    total_forecast:   days x totals (all sales, each store, each family)
    belongs_to:       totals x series, 1 if the series is part of the total
    series_variance:  error variance per series
    total_variance:   error variance per total

    Uncertain forecasts are moved more than certain ones. Only the variances are used, not the covariances."""
    difference = total_forecast - series_forecast @ belongs_to.T

    # W = variance matrix: adjustment = difference * (S W S' + W_total)^-1 * S W
    sw = belongs_to * series_variance
    weights = np.linalg.solve(sw @ belongs_to.T + np.diag(total_variance), sw)
    return np.maximum(series_forecast + difference @ weights, 0)
