"""Charts shared by the EDA and ML notebooks, so they all look the same."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#c9c9c9"
INK, INK_LIGHT, GRID = "#191919", "#666666", "#e6e6e6"


def _axes(title: str, ylabel: str, size: tuple[float, float]):
    fig, ax = plt.subplots(figsize=size, dpi=110)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_ylabel(ylabel, color=INK_LIGHT)
    ax.tick_params(colors=INK_LIGHT, length=0)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


def line_chart(data: pd.Series, title: str, ylabel: str, marks: dict[str, str] | None = None) -> None:
    """One line over time. marks = {date: label} draws a labelled vertical line."""
    fig, ax = _axes(title, ylabel, (11, 3.4))
    ax.plot(data.index, data.values, color=BLUE, linewidth=1.6)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylim(bottom=min(0, data.min()), top=data.max() * 1.12)
    for date, label in (marks or {}).items():
        ax.axvline(pd.Timestamp(date), color=INK_LIGHT, linewidth=1.2, linestyle=(0, (5, 3)))
        ax.annotate(label, (pd.Timestamp(date), 1), xycoords=("data", "axes fraction"), xytext=(5, -10),
                    textcoords="offset points", fontsize=9, color=INK)
    fig.tight_layout()
    plt.show()


def bar_chart(data: pd.Series, title: str, ylabel: str = "", fmt: str = "{:,.0f}", highlight: list | None = None,
              baseline: float | None = None, horizontal: bool = False, labels: bool = True) -> None:
    """One bar per index value. highlight: these bars in colour, the rest grey. baseline: dashed reference line."""
    size = (9, 0.36 * len(data) + 1.2) if horizontal else (11 if len(data) > 12 else 8, 3.4)
    fig, ax = _axes(title, "" if horizontal else ylabel, size)
    names = [str(i) for i in data.index]
    colors = [BLUE if highlight is None or i in highlight else MUTED for i in data.index]
    if horizontal:
        bars = ax.barh(names, data.values, color=colors, height=0.6)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel, color=INK_LIGHT)
        ax.set_xticks([])
        ax.margins(x=0.12)
    else:
        bars = ax.bar(names, data.values, color=colors, width=0.6)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.margins(y=0.15)
    if labels:
        ax.bar_label(bars, [fmt.format(v) for v in data.values], padding=3, fontsize=9, color=INK,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=5)
    if baseline is not None:
        (ax.axvline if horizontal else ax.axhline)(baseline, color=INK_LIGHT, linewidth=1.5, linestyle=(0, (6, 4)))
    fig.tight_layout()
    plt.show()
