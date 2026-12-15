# Forecast data contract

## Holdout and modelling grain

Use data from 2013-01-01 through 2017-07-30 for model development. The holdout is 2017-07-31 through 2017-08-15 inclusive (16 dates). The split validation in `src/feature_table.py` checks these boundaries and that every store-family series is present on each holdout date. Holdout targets are for final scoring only; do not use them for fitting, tuning, feature selection, or preprocessing statistics.

The modelling table has one row per store, family, and date. Join sales and promotion to store metadata, transactions by store and date, oil by date, and calendar features by date and the applicable store location. Check that joins preserve uniqueness at this grain. The gold table supplies the holiday and event flags used by ML and DL; keep that gold implementation as the source of truth.

## Missing dates and series

25 December is absent because stores are closed. Leave it out rather than inserting zero: zero would represent observed demand when no sales could occur. Time windows and lags use calendar-day distances, not row offsets. Keep observed zero sales on dates when stores are open.

Zeros before a series' first sale, when they occur before the first validation window, are omitted from training. This avoids treating pre-opening or not-yet-carried products as observed demand. Keep validation and holdout rows for every series, including series with no positive sale in the earlier history. A series with only zero history should have zero as its demand forecast; do not use holdout sales to decide whether a series is all-zero.

## Oil and holiday features

Expand `oil.csv` to every calendar date, including weekends, and carry the last observed price forward across gaps. Shift this filled series by 16 calendar days before joining it as `oil_lag_16`; future oil prices are not available at forecast time.

Use the locale-aware flags already built in the gold table. National holidays apply to all stores, Regional holidays match state, and Local holidays match city. A transferred holiday is absent on its official date and is represented on the matching `Transfer` date. `Additional` and `Bridge` rows remain part of the gold holiday flags. `Work Day` entries override weekend status for the affected stores. Keep the earthquake's event and earthquake indicators as defined by gold; do not reconstruct them independently in ML or DL.

## Feature availability at forecast time

| Feature | Known for the forecast dates? | Use |
|---|---|---|
| Date, weekday, month, day of month, Fourier terms | Yes | Calculate from the forecast date. |
| Payday | Yes | Flag the 15th and the final calendar day of each month. |
| Store/family IDs and store metadata | Yes | Use the known dimensions. |
| `onpromotion` | Yes | Use planned promotion values for each holdout date. |
| Holiday, event, Work Day flags | Yes | Use the gold table's location-aware calendar flags. |
| Earthquake | No as a future event | Preserve historical indicators; set future rows to zero absent a known event. |
| Sales and sales-derived lags/statistics | No | Every target-date feature must use sales from at least 16 days earlier. |
| Transactions | No | Use a lag of at least 16 days. |
| Oil | No | Use a lag of at least 16 days. |
| Imputation, scaling, and encoding statistics | No holdout data | Fit on training rows only, then transform validation and holdout rows. |

Any multi-step strategy must document how predictions feed later steps and must not use actual holdout sales, transactions, or oil.
