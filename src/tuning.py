"""Grid Search and HyperOpt on the same time-series folds, with the same scores.
The target is log1p(sales), so the normal RMSE of sklearn is the RMSLE of the sales."""
import time
from functools import partial

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_validate

from plots import tuning_plots
from settings import KEYS

SCORING = "neg_root_mean_squared_error"       # sklearn maximises scores, so the error is negative


def make_row(params, train_folds, validation_folds):
    """One trial as dictionary: settings, scores per fold, mean and standard deviation."""
    row = dict(params)
    for number, (train, validation) in enumerate(zip(train_folds, validation_folds), 1):
        row[f"train_fold_{number}"] = train
        row[f"rmsle_fold_{number}"] = validation
        # negative log-likelihood for normal errors with the training error as standard deviation
        row[f"nll_fold_{number}"] = 0.5 * np.log(2 * np.pi * train ** 2) + validation ** 2 / (2 * train ** 2)
    for score in ["train", "rmsle", "nll"]:
        folds = [row[f"{score}_fold_{number}"] for number in range(1, len(train_folds) + 1)]
        row[f"{score}_mean"], row[f"{score}_std"] = np.mean(folds), np.std(folds)
    return row


def grid_search(model, param_grid, X, y, folds):
    """Try every combination in the dictionary param_grid. Returns (trials, best settings, seconds)."""
    start = time.time()
    search = GridSearchCV(model, param_grid, cv=folds, scoring=SCORING, refit=False,
                          return_train_score=True, error_score="raise")
    search.fit(X, y)
    seconds = time.time() - start

    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        train_folds = [-results[f"split{fold}_train_score"][i] for fold in range(len(folds))]
        validation_folds = [-results[f"split{fold}_test_score"][i] for fold in range(len(folds))]
        rows.append(make_row(params, train_folds, validation_folds))
    trials = pd.DataFrame(rows)
    return trials, results["params"][trials["rmsle_mean"].idxmin()], seconds


def hyperopt_search(model, space, X, y, folds, max_evals, random_trials=20):
    """Let HyperOpt choose max_evals settings from the dictionary space. Returns (trials, best settings, seconds).
    The first random_trials settings are random, after that HyperOpt learns from the scores."""
    from hyperopt import STATUS_OK, fmin, tpe

    rows, tried = [], []

    def objective(params):
        scores = cross_validate(clone(model).set_params(**params), X, y, cv=folds, scoring=SCORING,
                                return_train_score=True, error_score="raise")
        row = make_row(params, -scores["train_score"], -scores["test_score"])
        rows.append(row)
        tried.append(params)
        return {"loss": row["rmsle_mean"], "status": STATUS_OK}

    start = time.time()
    algorithm = partial(tpe.suggest, n_startup_jobs=random_trials)
    fmin(objective, space, algo=algorithm, max_evals=max_evals, rstate=np.random.default_rng(1), show_progressbar=False)
    seconds = time.time() - start
    trials = pd.DataFrame(rows)
    return trials, tried[trials["rmsle_mean"].idxmin()], seconds


def compare_searches(searches):
    """Compare the searches on the same scores and choose the best one.
    searches: dictionary with name -> (trials, best settings, seconds), as returned by the two functions above.
    Returns (table, name of the best search)."""
    columns = {}
    for name, (trials, _, seconds) in searches.items():
        best = trials.loc[trials["rmsle_mean"].idxmin()]
        columns[name] = {
            "best mean rmsle": best["rmsle_mean"],          # mean over the folds
            "train rmsle": best["train_mean"],
            "std over folds": best["rmsle_std"],
            "neg log-likelihood": best["nll_mean"],
            "trials": len(trials),
            "seconds": seconds,
        }
    table = pd.DataFrame(columns)
    return table, table.loc["best mean rmsle"].idxmin()


def log_searches(searches, comparison, params, prefix=""):
    """One MLflow run per search: scores, all trials and the plots."""
    for name, (trials, best_params, _) in searches.items():
        with mlflow.start_run(run_name=prefix + name):
            mlflow.log_params(params)
            for metric, value in comparison[name].items():
                mlflow.log_metric(metric.replace(" ", "_"), value)
            mlflow.log_text(trials.to_csv(index_label="trial"), "trials.csv")
            tuning_plots(trials, list(best_params), prefix + name)


def forecast_folds(model, history, X, y, folds, base=0):
    """Train the model on every fold and forecast the days after it. Returns one table with sales forecasts per fold.
    base: log forecast of the base model, if the model only forecasts the correction"""
    forecasts = []
    for train_rows, forecast_rows in folds:
        log_forecast = pd.Series(clone(model).fit(X.loc[train_rows], y[train_rows]).predict(X.loc[forecast_rows]), forecast_rows)
        part = history.loc[forecast_rows, KEYS + ["sales"]].copy()
        part["forecast"] = np.expm1(log_forecast + base).clip(lower=0)
        part["split"] = "history"
        forecasts.append(part)
    return forecasts


def overfitting_table(train_folds, validation_folds, train_error, test_error):
    """RMSLE on the training rows next to RMSLE on unseen days: validation for the folds, test for the final model."""
    names = [f"fold {number}" for number in range(1, len(train_folds) + 1)] + ["final model"]
    table = pd.DataFrame({"train": [*train_folds, train_error], "unseen": [*validation_folds, test_error]}, index=names)
    table["gap"] = table["unseen"] - table["train"]
    return table
