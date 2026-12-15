# Guide: run the project and check the results

## Where to find what

Every layer has its own branch in GitHub and its own job in Databricks. Run them in this order:

| Step | Branch | Databricks job | Result |
|---|---|---|---|
| 1 | `bronze` | `favorita-bronze-dev` | raw files as tables |
| 2 | `silver` | `favorita-silver-dev` | correct column types, no duplicates |
| 3 | `gold` | `favorita-gold-dev` | one table for the models |
| 4 | `ml` | `favorita-eda-dev` | data analysis |
| 5 | `ml` | `favorita-ml-dev` | features, training, evaluation, reconciliation |
| 6 | `dl` | `favorita-dl-dev` | LSTM, compared with all other models |

In Databricks the job names start with `[dev ...]`.

## Run the notebooks

1. Open Databricks and go to **Jobs & Pipelines**.
2. Open a job, for example `favorita-ml-dev`, and click **Run now**.
3. To run only some notebooks, open the arrow next to **Run now** and select the tasks.

Please start the notebooks through the jobs. Table names, dates and model names are job parameters from `databricks.yml`. A notebook that is opened and run by hand does not have them and stops with the message `parameter '...' is missing`.

Before a notebook reads the features, the code checks the tables (`table_or_create` in `src/feature_table.py`):

- the table does not exist: it is built, with all features
- the source tables have newer data: it is built again
- otherwise the existing table is used

This is the case for the split, the feature table and the prepared table. The first time, run the whole job, because the hybrids also need the forecasts of the base model.

## New data

1. Run the jobs `bronze`, `silver` and `gold`.
2. Run `favorita-ml-dev`, then `favorita-dl-dev`.

The code sees that the gold table is newer and builds the features again. The dates stay the ones of the exercise: training from 1 January 2013 to 30 July 2017, test from 31 July to 15 August 2017. They are set in `databricks.yml` (`train_start`, `train_end`) and checked by `create_split` in `src/feature_table.py`. The job stops with an error if they are different.

The modeling decisions for missing dates, oil gaps, transferred holidays, zero-history series, and feature leakage are recorded in [the forecast data contract](forecast_data_contract.md).

## Install the packages

- **In a job:** nothing to do, also not on the first run. Before a notebook starts, Databricks installs everything from `requirements.txt` (see `environments` in `resources/ml.job.yml`). If a package cannot be installed, the task stops with an error before the notebook runs.
- **On your own computer:** `pip install -r requirements.txt`. For Spark and MLflow also `pip install databricks-connect mlflow`, and a login to the workspace.

The versions in `requirements.txt` are fixed, so every run uses the same packages. To add a package, add a line with its version and push. The next run uses it.

## Check the results in Databricks

### Runs, notebooks and charts
**Jobs & Pipelines** → open a job → **Runs** → click a run → click a task. The notebook opens with its code, tables and charts.

| Part of the exercise | Task or job |
|---|---|
| 3.1 Data analysis | `favorita-eda-dev` |
| Joined table, holidays | `favorita-gold-dev` |
| Features, no leakage | `sales_features`, `train_test_split` |
| 3.2 Baseline | `train_baseline` |
| 3.2 Time series model | `train_base_model` |
| 3.2 Regression model and hybrids | `train_xgboost`, `train_hybrid_residual`, `train_hybrid_feature` |
| 3.3 Grid Search and HyperOpt | section "Grid Search or HyperOpt?" in `train_base_model` and `train_xgboost` |
| 3.4 Comparison and error analysis | `evaluate_models` |
| 3.5 Charts | `evaluate_models`, `feature_importance` |
| 3.6 Forecast with the registered model | last section of `evaluate_models` |
| Bonus 1: PySpark | `favorita-bronze-dev`, `favorita-silver-dev`, `favorita-gold-dev`, `sales_features` |
| Bonus 2: deep learning | `favorita-dl-dev` |
| Bonus 3: Azure and Databricks | `infra/terraform` in GitHub |
| Bonus 4: consistent totals | `reconcile_forecasts` |

### Charts as files
Every job saves its charts as PNG. Open **Catalog** → `favorita_dev` → `gold` → **Volumes** → `figures`:

| Folder | Charts |
|---|---|
| `eda` | data analysis |
| `ml/train_base_model`, `ml/train_xgboost`, `ml/train_hybrid_...` | tuning, learning and validation curves, training curves |
| `ml/evaluate_models`, `dl/evaluate_models` | model comparison, error analysis, actual against forecast |
| `ml/feature_importance` | coefficients, SHAP, LIME, permutation importance |
| `dl/train_lstm`, `dl/explain_lstm` | training curves, effects, SHAP and LIME of the LSTM |

Copy all of them to your computer, for example for a report:

```
databricks fs cp -r dbfs:/Volumes/favorita_dev/gold/figures figures --overwrite
```

### Experiments
**Experiments** → search for `favorita`. There is one experiment per model family: `favorita-baseline`, `favorita-base-model`, `favorita-xgboost`, `favorita-hybrid`, `favorita-lstm`, plus `favorita-preprocessing`, `favorita-evaluation` and `favorita-eda`. Every run has its parameters, scores (also per family), charts and files.

### Registered model
**Catalog** → `favorita_dev` → `gold` → **Models** → `favorita_sales_forecast`. The alias `champion` marks the best model. The other aliases are `baseline`, `base`, `xgboost`, `hybrid_residual`, `hybrid_feature` and `lstm`.

### Tables
**Catalog** → `favorita_dev` → `gold`:

| Table | Content |
|---|---|
| `gold_ml_sales_forecast` | joined table |
| `gold_sales_features` | feature table |
| `gold_sales_split` | training, validation and test days |
| `gold_model_scores` | scores of all models |
| `gold_sales_forecast` | final forecast per store and family |
| `gold_sales_forecast_totals` | totals per store, per family and of all sales |

This query compares all models:

```sql
SELECT model, cv_rmsle, test_rmsle, test_wape_percent
FROM favorita_dev.gold.gold_model_scores
ORDER BY cv_rmsle
```

This query checks that the store totals are the sum of the series. The difference has to be 0:

```sql
SELECT max(abs(t.forecast - s.forecast)) AS largest_difference
FROM favorita_dev.gold.gold_sales_forecast_totals t
JOIN (SELECT store_nbr, date, sum(forecast) AS forecast
      FROM favorita_dev.gold.gold_sales_forecast
      GROUP BY store_nbr, date) s
  ON t.store_nbr = s.store_nbr AND t.date = s.date
WHERE t.family = 'ALL'
```
