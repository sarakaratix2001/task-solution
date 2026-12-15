# Store sales forecast: summary

Forecast of the daily sales of Corporación Favorita for every store and family, 16 days ahead. The required period is 1 January 2013 to 30 July 2017, with a 16-day holdout from 31 July to 15 August 2017. The results below are from the previous 1 June 2015 training start and must be recomputed before they are reported for the required period.

## What the data shows

| Finding | Decision |
|---|---|
| Sales are very skewed: median 11, highest 124,717 | Train on `log1p(sales)` |
| Sunday sells 64% more than Thursday, December is the strongest month | Weekday and month as features |
| Sales are 9% above normal on days 1 to 7 of the month, the 15th shows no peak | Day of month as feature, not only the payday |
| Promotion days sell 15% more | Planned promotions as feature |
| The same weekday 21 to 42 days ago helps most | Four lags and their average |
| 31% of the rows are zero, 53 of 1,782 series never sold | Zeros before the first sale are removed, never sold means forecast 0 |
| Up to 10 families show zero sales in all stores for whole months in 2014 and early 2015 | Keep the requested period; report this as a data-quality risk and compare sensitivity |
| Earthquake in April 2016: sales 45% higher in the first week, then close to normal | Own flag for these days |
| Oil price and sales only seem related, the monthly changes are not (0.06) | Kept as a weak feature, gaps filled with the last known price |

## Approach

- **Data:** Azure Databricks with PySpark, in the layers bronze, silver and gold. One job per layer.
- **No test leakage:** past sales, oil and transactions are at least 16 days old. Promotions and the calendar are known in advance. Scaling and encoding are learned only from pre-validation training rows. The test is scored only once, at the end, also for the LSTM.
- **Baseline:** repeats the last known week.
- **Base model:** linear trend and Fourier terms, one model per series. It is fast enough to tune all 1,782 series.
- **Regression model:** XGBoost, one model for all series, so rare events are learned from all stores together.
- **Hybrids:** XGBoost corrects the errors of the base model (`hybrid_residual`), or gets the base forecast as a feature (`hybrid_feature`).
- **Deep learning:** an LSTM that reads the last 56 days.
- **Tuning:** Grid Search and HyperOpt on four time windows of 16 days each. HyperOpt is recommended for XGBoost, because it can tune nine settings. Grid Search is recommended for the base model, which has only four. The differences in score were small.
- **Reconciliation:** MinT or bottom-up, whichever is better on the validation days. Store, family and overall totals are then exactly the sum of the series.

## Previous run results (not verified for the required dates)

These figures used the earlier 2015-06-01 start. They are historical only; the 2013-01-01 setup has not been trained and scored yet. The result table shared separately also reports different hybrid test scores, so confirm both tables against a single MLflow evaluation run before publishing.


| Model | Validation RMSLE | Test RMSLE | Test WAPE | Better than baseline (test RMSLE) |
|---|---|---|---|---|
| Seasonal-naive baseline | 0.531 | 0.617 | 20.7% | |
| Base model | 0.403 | 0.455 | 16.6% | 26% |
| XGBoost | 0.394 | 0.410 | 15.8% | 34% |
| Hybrid, residual | 0.393 | 0.418 | 17.3% | 32% |
| **Hybrid, feature (champion)** | **0.390** | **0.411** | **16.7%** | **33%** |
| LSTM | 0.402 | 0.427 | 16.5% | 31% |

The champion should be chosen by the average validation error; do not choose it from the test scores. Recompute the ranking after retraining on the required date range.

- **Holidays are harder:** test RMSLE of the champion 0.444 on holidays and 0.408 on other days. Paydays show no difference (0.411).
- **Hardest series:** SCHOOL AND OFFICE SUPPLIES. Sales jump when school starts, and features that are 16 days old cannot show this yet. The worst 5% of the series cause 26% of the squared error.
- **Feature importance:** in XGBoost, past sales make up 80%, promotions 10%, oil less than 1%. This matches the data analysis.

## Limits

- The test period is only 16 summer days. Christmas and most holidays are not tested.
- The champion forecasts 5.5% too much in total on the test days.
- The back-to-school jump is missed. Features from the same weeks of last year could help.
- A trained model can only forecast the 16 days after its training data.

## Next steps

1. Add sales of the same weeks of last year for seasonal families.
2. Train again every two weeks with new data.
3. Monitor the forecast error and alert when it rises.

## How to run it

Every layer has its own branch and its own Databricks job. Run them in this order: `bronze`, `silver`, `gold`, `ml`, `dl`. The data analysis is a job on the branch `ml`. All runs are in MLflow, and the best model is registered as `favorita_sales_forecast` with the alias `champion`.
