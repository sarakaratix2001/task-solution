import time
from functools import partial

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_validate, learning_curve, validation_curve

from base_model import rmsle, sold_series, zero_if_never_sold
from plots import bar_chart, curve_chart, tuning_plots
from registry import data_params, save_model
from settings import KEYS
from utils import spark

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


def show_best(trials):
    print(trials.sort_values("rmsle_mean").head().round(4).to_string(index=False))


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
    show_best(trials)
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
    show_best(trials)
    return trials, tried[trials["rmsle_mean"].idxmin()], seconds


def best_trial(searches, comparison):
    """Name of the search with the lowest error and the scores of its best trial."""
    winner = comparison.loc["best mean rmsle"].idxmin()
    trials = searches[winner][0]
    return winner, trials.loc[trials["rmsle_mean"].idxmin()]


def compare_searches(searches):
    """Compare the searches on the same scores and choose the best one.
    searches: dictionary with name -> (trials, best settings, seconds), as returned by the two functions above.
    Returns (table, best settings)."""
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
    print(table.round(4).to_string())

    winner, _ = best_trial(searches, table)
    best_params = searches[winner][1]
    print("best:", winner, best_params)
    return table, best_params


def log_searches(searches, comparison, params, prefix=""):
    """One MLflow run per search: scores, all trials and the plots."""
    for name, (trials, best_params, _) in searches.items():
        with mlflow.start_run(run_name=prefix + name):
            mlflow.log_params(params)
            for metric, value in comparison[name].items():
                mlflow.log_metric(metric.replace(" ", "_"), value)
            mlflow.log_text(trials.to_csv(index_label="trial"), "trials.csv")
            tuning_plots(trials, list(best_params), prefix + name)


def show_curves(model, X, y, folds, setting, values, name):
    """Validation curve and learning curve of scikit-learn, on the same folds as the tuning. Shows over- and underfitting.
    validation curve: one setting changes, the others stay at their best value
    learning curve:   a random part of the training rows, always from the days before the validation days"""
    options = {"cv": folds, "scoring": SCORING, "error_score": "raise"}
    train, validation = validation_curve(model, X, y, param_name=setting, param_range=values, **options)
    rows, size_train, size_validation = learning_curve(model, X, y, train_sizes=[0.1, 0.3, 0.6, 1.0], shuffle=True,
                                                       random_state=1, **options)
    with mlflow.start_run(run_name=f"{name}_curves"):
        for title, xlabel, steps, train_scores, validation_scores in [
            ("validation curve", setting, values, train, validation),
            ("learning curve", "thousand training rows", (rows / 1000).round().astype(int), size_train, size_validation),
        ]:
            curve = pd.DataFrame({"train": -train_scores.mean(axis=1), "validation": -validation_scores.mean(axis=1)}, index=steps)
            print(f"{title}, {xlabel}:\n{curve.round(4).to_string()}")
            curve_chart(curve, "validation", f"{name}: {title}", curve["validation"].idxmin(), xlabel=xlabel)
            mlflow.log_text(curve.to_csv(index_label=xlabel), f"{title.replace(' ', '_')}.csv")


def forecast_folds(model, history, X, y, folds, base=0):
    """Train the model on every fold and forecast the days after it. Returns one table with sales forecasts per fold.
    base: log forecast of the base model, if the model only forecasts the correction"""
    forecasts = []
    for train_rows, forecast_rows in folds:
        log_forecast = pd.Series(clone(model).fit(X.loc[train_rows], y[train_rows]).predict(X.loc[forecast_rows]), forecast_rows)
        part = history.loc[forecast_rows, KEYS + ["sales"]].copy()
        part["forecast"] = np.expm1(log_forecast + base).clip(lower=0)
        part["forecast"] = zero_if_never_sold(part["forecast"], part, sold_series(history.loc[train_rows]))
        part["split"] = "history"
        forecasts.append(part)
    return forecasts


def rmsle_per_fold(fold_forecasts):
    """RMSLE of the tables from forecast_folds, as a list."""
    errors = [rmsle(part["sales"], part["forecast"]) for part in fold_forecasts]
    print("RMSLE per fold:", np.round(errors, 4), "- mean", round(np.mean(errors), 4))
    return errors


def save_tuned_model(raw_model, alias, history, test, X, y, tables, searches, comparison, validation_folds, settings, importance=None):
    """Last step of every training notebook with tuning: save the searches and the final model in MLflow and register the model.
    Returns the test days with the new column forecast.
    X, y:             what the model was trained on, for the training error
    tables:           {"feature": table name, ...}, the tables it was trained on
    validation_folds: RMSLE per fold, from rmsle_per_fold
    settings:         settings of the final model
    importance:       importance per feature for a chart, only for XGBoost and the hybrids"""
    tuning, best = best_trial(searches, comparison)
    train_folds = best.filter(like="train_fold_").astype(float).tolist()
    train_error = root_mean_squared_error(y, raw_model.model.predict(X))

    params = data_params(spark, tables, history, test, len(train_folds))
    log_searches(searches, comparison, params, prefix=f"{alias}_")
    with mlflow.start_run(run_name=alias):
        mlflow.log_metric("cv_nll", best["nll_mean"])
        if importance is not None:
            bar_chart(importance.head(15), f"{alias}: 15 most important features", "importance", fmt="{:.3f}", horizontal=True)
        return save_model(raw_model, alias, test, {**params, **settings, "tuning": tuning}, validation_folds, train_folds, train_error)
