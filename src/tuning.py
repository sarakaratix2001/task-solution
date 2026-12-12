"""Grid Search and HyperOpt on the same time-series folds, with the same scores."""
import time
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_validate

from base_model import neg_log_likelihood, rmsle


# sklearn maximises scores, so the errors are returned negative
def rmsle_score(model, X, y):
    return -rmsle(y, model.predict(X))


def nll_score(model, X, y):
    return -neg_log_likelihood(y, model.predict(X), model.sigma_)


def train_score(model, X, y):
    return -model.sigma_            # RMSLE on the training rows, the model saves it in fit


SCORING = {"rmsle": rmsle_score, "nll": nll_score, "train": train_score}


def make_row(params, rmsle_folds, nll_folds, train_folds):
    """One trial as dictionary: settings, score per fold, mean and standard deviation."""
    row = dict(params)
    for number, score in enumerate(rmsle_folds, 1):
        row[f"rmsle_fold_{number}"] = score
    for number, score in enumerate(nll_folds, 1):
        row[f"nll_fold_{number}"] = score
    for number, score in enumerate(train_folds, 1):
        row[f"train_fold_{number}"] = score
    row["rmsle_mean"] = np.mean(rmsle_folds)
    row["rmsle_std"] = np.std(rmsle_folds)
    row["nll_mean"] = np.mean(nll_folds)
    row["nll_std"] = np.std(nll_folds)
    row["train_mean"] = np.mean(train_folds)
    return row


def grid_search(model, param_grid, X, y, folds):
    """Try every combination in the dictionary param_grid. Returns (trials, best settings, seconds)."""
    start = time.time()
    search = GridSearchCV(model, param_grid, cv=folds, scoring=SCORING, refit=False, error_score="raise")
    search.fit(X, y)
    seconds = time.time() - start

    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        rmsle_folds = [-results[f"split{fold}_test_rmsle"][i] for fold in range(len(folds))]
        nll_folds = [-results[f"split{fold}_test_nll"][i] for fold in range(len(folds))]
        train_folds = [-results[f"split{fold}_test_train"][i] for fold in range(len(folds))]
        rows.append(make_row(params, rmsle_folds, nll_folds, train_folds))
    trials = pd.DataFrame(rows)
    return trials, results["params"][trials["rmsle_mean"].idxmin()], seconds


def hyperopt_search(model, space, X, y, folds, max_evals, random_trials=20):
    """Let HyperOpt choose max_evals settings from the dictionary space. Returns (trials, best settings, seconds).
    The first random_trials settings are random, after that HyperOpt learns from the scores."""
    from hyperopt import STATUS_OK, fmin, tpe

    rows, tried = [], []

    def objective(params):
        scores = cross_validate(clone(model).set_params(**params), X, y, cv=folds, scoring=SCORING, error_score="raise")
        row = make_row(params, -scores["test_rmsle"], -scores["test_nll"], -scores["test_train"])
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
    """Table to compare the searches. searches: dictionary with name -> (trials, seconds)."""
    columns = {}
    for name, (trials, seconds) in searches.items():
        best = trials.loc[trials["rmsle_mean"].idxmin()]
        columns[name] = {
            "best rmsle": best["rmsle_mean"],
            "train rmsle": best["train_mean"],
            "std over folds": best["rmsle_std"],
            "neg log-likelihood": best["nll_mean"],
            "trials": len(trials),
            "seconds": seconds,
        }
    return pd.DataFrame(columns)


def overfitting_table(train_folds, validation_folds, train_error, test_error):
    """RMSLE on the training rows next to RMSLE on unseen days: validation for the folds, test for the final model."""
    names = [f"fold {number}" for number in range(1, len(train_folds) + 1)] + ["final model"]
    table = pd.DataFrame({"train": [*train_folds, train_error], "unseen": [*validation_folds, test_error]}, index=names)
    table["gap"] = table["unseen"] - table["train"]
    return table
