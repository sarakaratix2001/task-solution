"""Charts shared by all notebooks. Every chart is shown, saved as PNG in the figures folder and added to the MLflow run."""
from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import DateFormatter, YearLocator

from utils import get_param, spark

BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#c9c9c9"
GREEN, PURPLE = "#0f9d6b", "#9b3fb5"
INK, INK_LIGHT, GRID = "#191919", "#666666", "#e6e6e6"
# Correlations: orange = negative, grey = none, blue = positive
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#a8430f", ORANGE, "#f0f0f0", BLUE, "#0e3d7e"])
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])


def canvas(title: str, size: tuple[float, float] = (11, 3.6), rows: int = 1, cols: int = 1, **kwargs):
    """Figure and axes in the common style. Returns (fig, ax) or (fig, array of axes)."""
    fig, axes = plt.subplots(rows, cols, figsize=size, dpi=100, **kwargs)
    fig.suptitle(title, x=0.01, y=1 - 0.1 / size[1], ha="left", va="top", fontsize=12, color=INK)
    for ax in np.atleast_1d(axes).flat:
        ax.tick_params(colors=INK_LIGHT, length=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


@cache
def figures_folder() -> Path | None:
    """Folder for the charts of this task, for example /Volumes/favorita_dev/gold/figures/ml/evaluate_models.
    It is created if it does not exist. None if the job parameter figures_folder is missing."""
    folder = get_param("figures_folder")
    if not folder:
        return None
    catalog, schema, volume = folder.split("/")[2:5]
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume}")
    path = Path(folder) / get_param("task_key")
    path.mkdir(parents=True, exist_ok=True)
    return path


def finish(fig) -> None:
    """Show the chart and save it, named after its title: in the figures folder and, inside an MLflow run, also there."""
    fig.tight_layout()
    name = re.sub(r"[^a-z0-9]+", "_", fig.get_suptitle().lower()).strip("_")[:80]
    if figures_folder():
        fig.savefig(figures_folder() / f"{name}.png", dpi=200)
    if mlflow.active_run():
        mlflow.log_figure(fig, f"figures/{name}.png")
    plt.show()
    plt.close(fig)


def line_chart(data: pd.Series, title: str, ylabel: str, marks: dict[str, str] | None = None,
               band: tuple[pd.Series, pd.Series] | None = None, step: bool = False) -> None:
    """One line over time. marks: {date: label} vertical lines. band: (low, high) shaded range. step: changes in jumps."""
    fig, ax = canvas(title)
    if band:
        ax.fill_between(data.index, band[0], band[1], color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(data.index, data, color=BLUE, linewidth=1.6, drawstyle="steps-post" if step else "default")
    ax.set_ylabel(ylabel, color=INK_LIGHT)
    ax.set_ylim(0, (band[1] if band else data).max() * 1.12)
    for date, label in (marks or {}).items():
        ax.axvline(pd.Timestamp(date), color=INK_LIGHT, linewidth=1.2, linestyle=(0, (5, 3)))
        ax.annotate(label, (pd.Timestamp(date), 1), xycoords=("data", "axes fraction"), xytext=(5, -10),
                    textcoords="offset points", fontsize=9, color=INK)
    finish(fig)


def panels(data: pd.DataFrame, title: str, cols: int = 3) -> None:
    """One small line chart per column, each with its own scale."""
    rows = -(-len(data.columns) // cols)
    fig, axes = canvas(title, (11, 1.9 * rows + 0.6), rows, cols, sharex=True, squeeze=False)
    for ax, name in zip(axes.flat, data.columns):
        ax.plot(data.index, data[name], color=BLUE, linewidth=1.5)
        ax.set_title(name, loc="left", fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
        ax.locator_params(axis="y", nbins=4)
        ax.xaxis.set_major_locator(YearLocator())
        ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    for ax in axes.flat[len(data.columns):]:
        ax.set_visible(False)
    finish(fig)


def bar_chart(data: pd.Series, title: str, ylabel: str = "", fmt: str = "{:,.0f}", highlight: list | None = None,
              baseline: float | None = None, horizontal: bool = False, labels: bool = True) -> None:
    """One bar per index value. highlight: these bars in colour, the rest grey. baseline: dashed reference line."""
    size = (9, 0.34 * len(data) + 1.3) if horizontal else (11 if len(data) > 12 else 8, 3.6)
    fig, ax = canvas(title, size)
    names = [str(i) for i in data.index]
    colors = [BLUE if highlight is None or i in highlight else MUTED for i in data.index]
    if horizontal:
        bars = ax.barh(names, data.values, color=colors, height=0.6)
        ax.invert_yaxis()
        ax.grid(visible=False)
        ax.set_xlabel(ylabel, color=INK_LIGHT)
        ax.set_xticks([])
        ax.margins(x=0.12)
    else:
        bars = ax.bar(names, data.values, color=colors, width=0.6)
        ax.set_ylabel(ylabel, color=INK_LIGHT)
        ax.margins(y=0.15)
    if labels:
        ax.bar_label(bars, [fmt.format(v) for v in data.values], padding=3, fontsize=9, color=INK,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=5)
    if baseline is not None:
        (ax.axvline if horizontal else ax.axhline)(baseline, color=INK_LIGHT, linewidth=1.5, linestyle=(0, (6, 4)))
    finish(fig)


def distribution(groups: dict[str, np.ndarray], title: str, ylabel: str, kind: str = "box") -> None:
    """Compare the distribution of several groups. kind: box (middle 50%, whiskers 5-95%) or violin."""
    fig, ax = canvas(title, (11 if len(groups) > 8 else 8, 3.8))
    values, positions = list(groups.values()), range(1, len(groups) + 1)
    if kind == "violin":
        parts = ax.violinplot(values, positions, widths=0.8, showmedians=True, showextrema=False)
        for body in parts["bodies"]:
            body.set(facecolor=BLUE, alpha=0.45)
        parts["cmedians"].set(color=INK, linewidth=1.5)
    else:
        ax.boxplot(values, positions=positions, widths=0.5, whis=(5, 95), showfliers=False, patch_artist=True,
                   boxprops={"facecolor": BLUE, "alpha": 0.45, "linewidth": 0},
                   medianprops={"color": INK, "linewidth": 1.5},
                   whiskerprops={"color": INK_LIGHT}, capprops={"linewidth": 0})
    ax.set_xticks(list(positions), [str(g) for g in groups])
    ax.set_ylabel(ylabel, color=INK_LIGHT)
    finish(fig)


def heatmap(data: pd.DataFrame, title: str, label: str, size: tuple[float, float] = (11, 3.8),
            fmt: str | None = None, correlation: bool = False) -> None:
    """Colour per cell, darker = higher, white = no value. fmt also writes the value in each cell.
    correlation: fixed scale from -1 (orange) over 0 (grey) to 1 (blue)."""
    fig, ax = canvas(title, size)
    ax.grid(visible=False)
    scale = {"cmap": DIVERGING, "vmin": -1, "vmax": 1} if correlation else {"cmap": BLUES}
    image = ax.imshow(data.to_numpy(dtype=float), aspect="auto", **scale)
    ax.set_xticks(range(len(data.columns)), [str(c) for c in data.columns], rotation=90 if len(data.columns) > 12 else 0,
                  fontsize=8)
    ax.set_yticks(range(len(data.index)), [str(i) for i in data.index], fontsize=8)
    if fmt:
        middle = (data.min().min() + data.max().max()) / 2
        for (y, x), value in np.ndenumerate(data.to_numpy(dtype=float)):
            ax.text(x, y, fmt.format(value), ha="center", va="center", fontsize=8,
                    color="white" if (abs(value) > 0.6 if correlation else value > middle) else INK)
    bar = fig.colorbar(image, ax=ax, pad=0.01)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_LIGHT, length=0)
    bar.set_label(label, color=INK_LIGHT)
    finish(fig)


def acf_pacf(series: dict[str, pd.Series], title: str, lags: int = 42) -> None:
    """ACF (left) and PACF (right) per series. Shaded: values this small can be chance.
    Use it on sales to choose ARIMA settings, and on the errors of a model: there nothing should stick out."""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, axes = canvas(title, (11, 2.1 * len(series) + 0.6), len(series), 2, squeeze=False, sharex=True)
    for row, (name, values) in zip(axes, series.items()):
        for ax, plot, kind in zip(row, (plot_acf, plot_pacf), ("ACF", "PACF")):
            plot(values.dropna(), ax=ax, title="", lags=lags, zero=False, color=BLUE, vlines_kwargs={"colors": BLUE}, markersize=3)
            ax.set_title(f"{kind}: {name}", loc="left", fontsize=9, color=INK)
            ax.set_ylim(-0.8, 1)
            ax.set_xticks(range(0, lags + 1, 7))
    for ax in axes[-1]:
        ax.set_xlabel("days", color=INK_LIGHT)
    finish(fig)


def tuning_plots(trials: pd.DataFrame, param_names: list[str], name: str, top: int = 10) -> None:
    """Best settings of a search: mean and standard deviation of both scores, and RMSLE per fold."""
    best = trials.sort_values("rmsle_mean").head(top)
    labels = []
    for number, row in best.iterrows():
        if len(param_names) > 4:
            labels.append(f"trial {number}")          # too many settings for a label, see trials.csv
        else:
            labels.append(", ".join(f"{param}={row[param]:.3g}" for param in param_names))

    fig, axes = canvas(f"{name}: mean and standard deviation over the folds", (11, 0.36 * len(best) + 1.4), 1, 2, sharey=True)
    for ax, score, label in [(axes[0], "rmsle", "RMSLE"), (axes[1], "nll", "negative log-likelihood")]:
        ax.errorbar(best[f"{score}_mean"], range(len(best)), xerr=best[f"{score}_std"], fmt="o", color=BLUE,
                    ecolor=MUTED, elinewidth=3, markersize=6)
        ax.set_xlabel(f"{label}, lower is better", color=INK_LIGHT)
    axes[0].set_yticks(range(len(best)), labels, fontsize=8)
    axes[0].invert_yaxis()
    finish(fig)

    folds = best[[column for column in best.columns if column.startswith("rmsle_fold_")]].copy()
    folds.index = labels
    folds.columns = [column.replace("rmsle_fold_", "fold ") for column in folds.columns]
    heatmap(folds, f"{name}: RMSLE per fold", "RMSLE", (11, 0.36 * len(best) + 1.2), fmt="{:.3f}")


def shap_chart(shap_values: pd.DataFrame, inputs: pd.DataFrame, title: str, no_order: list[str], top: int = 15) -> None:
    """Left: mean absolute SHAP value per feature. Right: one dot per row, the colour shows if the feature is low or high.
    no_order: categories like store or family, where low and high mean nothing. Their dots are grey."""
    importance = shap_values.abs().mean().sort_values(ascending=False).head(top)
    fig, axes = canvas(title, (12, 0.36 * len(importance) + 1.5), 1, 2, sharey=True)
    bars = axes[0].barh(range(len(importance)), importance, color=BLUE, height=0.6)
    axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=INK)
    axes[0].set_xlabel("importance: mean absolute SHAP value", color=INK_LIGHT)
    axes[0].margins(x=0.15)

    random = np.random.default_rng(1)
    rows = random.choice(len(shap_values), min(2000, len(shap_values)), replace=False)      # enough dots for the chart
    for position, name in enumerate(importance.index):
        rank = inputs[name].rank(pct=True).iloc[rows]
        color = {"color": MUTED} if name in no_order else {"c": rank, "cmap": DIVERGING, "vmin": 0, "vmax": 1}
        axes[1].scatter(shap_values[name].iloc[rows], position + random.uniform(-0.25, 0.25, len(rows)), s=4, linewidths=0, **color)
    axes[1].axvline(0, color=INK_LIGHT, linewidth=1)
    axes[1].set_xlabel("effect on the forecast (log scale)\norange = low value, blue = high value, grey = category", color=INK_LIGHT)
    axes[0].set_yticks(range(len(importance)), importance.index, fontsize=9)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(visible=False)
    finish(fig)


def coefficient_chart(coefficients: pd.DataFrame, title: str, xlabel: str) -> None:
    """One row per column: the dot is the median over all series, the line the middle 50% of the series."""
    middle = coefficients.median()
    low, high = coefficients.quantile(0.25), coefficients.quantile(0.75)
    fig, ax = canvas(title, (9, 0.36 * len(middle) + 1.3))
    ax.grid(visible=False)
    ax.axvline(0, color=INK_LIGHT, linewidth=1)
    ax.hlines(range(len(middle)), low, high, color=MUTED, linewidth=4)
    ax.scatter(middle, range(len(middle)), color=BLUE, s=40, zorder=3)
    for position, value in enumerate(middle):
        ax.annotate(f"{value:.3f}", (value, position), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(middle)), middle.index, fontsize=9)
    ax.set_xlabel(xlabel, color=INK_LIGHT)
    ax.invert_yaxis()
    finish(fig)


def importance_chart(table: pd.DataFrame, title: str, labels: dict[str, str], error: str = "") -> None:
    """One panel of bars per column in labels ({column: axis label}), the features in the same order in every panel.
    error: column with the standard deviation, drawn as a thin line on the bars of the first panel."""
    table = table.iloc[::-1]                                   # barh starts at the bottom
    fig, axes = canvas(title, (12, 0.3 * len(table) + 1.3), 1, len(labels), sharey=True)
    for number, (ax, (column, label)) in enumerate(zip(axes, labels.items())):
        has_error = bool(error) and number == 0
        ax.barh(table.index, table[column], height=0.65, color=BLUE,
                xerr=table[error] if has_error else None, error_kw={"ecolor": INK, "elinewidth": 1})
        ax.set_xlabel(label, color=INK_LIGHT)
        ax.grid(False, axis="y")
    finish(fig)


def curve_chart(curve: pd.DataFrame, second: str, title: str, best: int, xlabel: str = "epoch") -> None:
    """Training error (grey) and validation or test error (blue) per training step, for every model trained in steps.
    curve:  one row per epoch or tree, columns train and second, optional also train_wape and second_wape
    second: "validation" or "test"
    best:   chosen number of steps, drawn as dashed line"""
    metrics = {"": "RMSLE"}
    if "train_wape" in curve:
        metrics["_wape"] = "WAPE (percent)"
    few_steps = len(curve) <= 20

    fig, axes = canvas(title, (6 * len(metrics), 3.6), 1, len(metrics))
    for ax, (ending, label) in zip(np.atleast_1d(axes), metrics.items()):
        for name, color in [("train", INK_LIGHT), (second, BLUE)]:
            ax.plot(curve.index, curve[name + ending], color=color, linewidth=2, marker="o" if few_steps else None, label=name)
        ax.axvline(best, color=INK_LIGHT, linewidth=1, linestyle="--")
        if few_steps:
            ax.set_xticks(curve.index)
        ax.set_xlabel(xlabel, color=INK_LIGHT)
        ax.set_ylabel(label, color=INK_LIGHT)
        ax.legend(frameon=False)
    finish(fig)
