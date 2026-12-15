# Store sales forecast for Corporación Favorita

Daily sales forecast for 54 stores and 33 product families (1,782 series), 16 days ahead.
Everything runs in Azure Databricks: the CSV files are loaded and joined, then a baseline, a time series model, XGBoost, two hybrids and an LSTM are trained and compared.

- Training: 1 January 2013 to 30 July 2017
- Test: 31 July to 15 August 2017

## What is where

| Folder or file | Content |
|---|---|
| `notebooks/` | one folder per step: bronze, silver, gold, ml, dl |
| `src/` | functions that several notebooks use |
| `resources/` | the jobs: which notebook runs when, with which parameters |
| `databricks.yml` | all names of catalogs, schemas and tables, and the dates |
| `infra/terraform/` | the Azure and Databricks setup |
| `requirements.txt`, `requirements-lstm.txt` | packages. The jobs install them |

The branch `main` has the whole pipeline. The data analysis (EDA) is on the branch `eda`, in `notebooks/eda/`.

## Open the repo in Databricks

1. Only for a private repo: click your name at the top right → **Settings** → **Linked accounts** and connect your GitHub account.
2. Open **Workspace** on the left and go to your own folder.
3. Click **Create** → **Git folder**.
4. Paste the HTTPS address of this repo (green button **Code** on GitHub), choose **GitHub** and click **Create Git folder**.
5. To see the data analysis, click the branch name next to the folder name and choose `eda`.

The notebooks in the Git folder show the code without results. The results are in the job runs (next section).

Please start the notebooks through the jobs, because the jobs pass on the table names and dates. If you start the EDA or a model notebook by hand, it stops with `parameter '...' is missing`.

## See the results in our workspace

You need an account in the workspace `dbw-favorita`.

| What | Where |
|---|---|
| Notebooks with tables and charts | **Jobs & Pipelines** → job → **Runs** → a run → a task |
| Tables and models | **Catalog** → `favorita_prod` |
| All charts as PNG | **Catalog** → `favorita_prod` → `eda` or `results` → **Volumes** → `figures` |
| Tuning, scores and saved models | **Experiments** → search for `favorita` |

The names of the final version end with `-prod`, the names for development with `-dev`.

## Run the data analysis

1. Open **Jobs & Pipelines** and click `favorita-eda-prod`.
2. Click **Run now**. It takes about 2 minutes.
3. Open the new run and click the task `eda`. The notebook opens with all charts.

Every user of the workspace can start this job. It only reads the tables and writes charts.

## Run everything

Run the jobs in this order. Wait until one has finished before you start the next one.

| Job | What it does | Time |
|---|---|---|
| `favorita-bronze-prod` | loads the CSV files into tables | 1 to 2 minutes |
| `favorita-silver-prod` | sets the column types, removes duplicates | 1 to 2 minutes |
| `favorita-gold-prod` | joins everything into one table | 1 to 2 minutes |
| `favorita-eda-prod` | data analysis | 2 minutes |
| `favorita-ml-prod` | features, split, training and comparison of the models | about 4 hours |
| `favorita-dl-prod` | LSTM, comparison with the other models | about 4 hours |

## Run it in your own Databricks workspace

The workspace needs Unity Catalog and serverless compute.

1. Create the catalog, the schemas and the folder for the CSV files. Run this in the SQL editor:

   ```sql
   CREATE CATALOG IF NOT EXISTS favorita_dev;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.favorita;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.bronze;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.silver;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.gold;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.eda;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.preprocessing;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.results;
   CREATE SCHEMA IF NOT EXISTS favorita_dev.evaluation;
   CREATE VOLUME IF NOT EXISTS favorita_dev.favorita.raw;
   ```

2. Download the data of the Kaggle competition "Store Sales - Time Series Forecasting". Upload `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv` and `transactions.csv` to **Catalog** → `favorita_dev` → `favorita` → **Volumes** → `raw`.
3. Open the repo as a Git folder (see above), branch `main`.
4. Open `databricks.yml` in the Git folder, click the deployments icon on the left, choose the target `dev` and click **Deploy**. This creates the jobs.
5. Run the jobs in the order of the table above. Here their names end with `-dev`.
6. For the data analysis, change to the branch `eda`, deploy again and start `favorita-eda-dev`. It needs the table of the gold job.

Steps 3 to 5 also work in a terminal with the Databricks CLI, in the folder of the repo:

```bash
databricks auth login --host https://<your-workspace>
databricks bundle deploy -t dev
databricks bundle run -t dev favorita_bronze
databricks bundle run -t dev favorita_silver
databricks bundle run -t dev favorita_gold
databricks bundle run -t dev favorita_ml
databricks bundle run -t dev favorita_dl
```

## Deployment with GitHub Actions

| Action | Result |
|---|---|
| Push to any branch except `main` | the jobs of this branch are updated in dev |
| Tag `v*` on `main`, for example `v1.1` | all jobs except the EDA are updated in prod |
| Tag `v*-eda` on `eda`, for example `v1.0-eda` | the EDA job is updated in prod |

A deployment only updates the jobs. It does not start them.
