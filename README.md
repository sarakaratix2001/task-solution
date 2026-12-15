# Store sales forecast for Corporación Favorita

Daily sales forecast for 54 stores and 33 product families, 16 days ahead (31 July to 15 August 2017).

This page shows how to run the jobs and where to find all results in Databricks. You do not have to install anything.

## 1. Open Databricks

Open the link to the workspace `dbw-favorita` and sign in with the email address that was invited.

## 2. Run the data analysis

1. Click **Jobs & Pipelines** on the left and open `favorita-eda-prod`.
2. Click **Run now**. It takes about 2 minutes.
3. Open the new run and click the task `eda`. You see the code with all tables and charts.

The earlier runs are in the same list, so you can compare the charts.

## 3. See the results of the other jobs

All jobs have already run. Open a job, then the newest run, then a task. You see the code with its output.

| Part of the exercise | Job | Task |
|---|---|---|
| Load the data | `favorita-bronze-prod`, `favorita-silver-prod` | one task per file |
| Join the tables, holidays | `favorita-gold-prod` | `gold_sales` |
| 3.1 Data analysis | `favorita-eda-prod` | `eda` |
| 3.1 Second check after the preprocessing | `favorita-ml-prod` | `preprocessing` |
| Features and train-test split | `favorita-ml-prod` | `sales_features`, `train_test_split` |
| 3.2 Baseline | `favorita-ml-prod` | `train_baseline` |
| 3.2 Time series model | `favorita-ml-prod` | `train_base_model` |
| 3.2 Regression model and hybrids | `favorita-ml-prod` | `train_xgboost`, `train_hybrid_residual`, `train_hybrid_feature` |
| 3.3 Grid Search and HyperOpt | `favorita-ml-prod` | `train_base_model`, `train_xgboost` |
| 3.4 Comparison and error analysis | `favorita-dl-prod` | `evaluate_models` |
| 3.5 Feature importance, SHAP and LIME | `favorita-ml-prod` | `feature_importance` |
| 3.6 Forecast with the registered model | `favorita-dl-prod` | `evaluate_models`, at the end |
| Bonus 1: PySpark | `favorita-bronze-prod`, `favorita-silver-prod`, `favorita-gold-prod` | all |
| Bonus 2: LSTM | `favorita-dl-prod` | `train_lstm`, `explain_lstm` |
| Bonus 3: Azure and Databricks | no job | folder `infra/terraform` in this repo |
| Bonus 4: totals that add up | `favorita-dl-prod` | `reconcile_forecasts` |

The DL job uses the same features and the same train-test split as the ML job.

## 4. Run the jobs again

This is not needed to see the results. You can start every job that ends with `-prod` with **Run now**, in this order:

| Job | Time |
|---|---|
| 1. `favorita-bronze-prod` | 1 to 2 minutes |
| 2. `favorita-silver-prod` | 1 to 2 minutes |
| 3. `favorita-gold-prod` | 1 to 2 minutes |
| 4. `favorita-eda-prod` | 2 minutes |
| 5. `favorita-ml-prod` | about 4 hours |
| 6. `favorita-dl-prod` | about 4 hours |

Please wait until a job has finished before you start the next one. The DL job needs the tables of the ML job, so never run these two at the same time.

## 5. Tables, models and charts

| What | Where |
|---|---|
| Tables | **Catalog** → `favorita_prod` |
| Scores of all models | **Catalog** → `favorita_prod` → `evaluation` → `model_scores` |
| Best model | **Catalog** → `favorita_prod` → `results` → **Models** → `favorita_sales_forecast`, alias `champion` |
| Tuning and saved runs | **Experiments** → search for `favorita` |
| Charts as files | **Catalog** → `favorita_prod` → `eda` or `results` → **Volumes** → `figures` |

## 6. See the code

The code is on the branch `main`. The data analysis is on the branch `eda`, in `notebooks/eda/eda_sales.ipynb`.

| Folder | Content |
|---|---|
| `notebooks/` | one folder per step: bronze, silver, gold, ml, dl |
| `src/` | functions that several notebooks use. The LSTM is in `MyLSTM.py` |
| `resources/` | the jobs |

To open the repo in Databricks:

1. Click your name at the top right → **Settings** → **Linked accounts** and connect your GitHub account.
2. Click **Workspace** on the left, go to your own folder and click **Create** → **Git folder**.
3. Paste the HTTPS address from the green button **Code** on GitHub and click **Create Git folder**.

The Git folder shows the code without results. To run it, use the jobs, because they pass on the table names and dates.
