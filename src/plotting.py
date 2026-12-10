"""Shared chart style and helpers for the notebook figures.

Design rules followed by every figure:

* one y-axis per chart (no dual axes);
* colour carries identity: highlighted countries take the categorical
  slots in a fixed order, all other countries are recessive grey;
* highlighted lines are labelled directly at their end, so identity never
  depends on colour alone;
* magnitudes (heatmaps) use a single-hue light-to-dark blue scale.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots, used in this order (colour-blind-safe for up to 3 series).
SERIES = ["#257de0", "#f47230", "#00b894"]
CONTEXT = "#c8c8c8"   # non-highlighted countries
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

# Two shades of one hue for before/after comparisons (dumbbell charts).
BEFORE, AFTER = "#84b9f3", "#1757ac"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def use_style() -> None:
    """Apply the project's matplotlib defaults."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "font.size": 10,
            "legend.frameon": False,
        }
    )


def highlight_lines(
    ax: plt.Axes,
    wide: pd.DataFrame,
    highlight: list[str],
    label_format: str = "{name}",
) -> None:
    """Plot every column of ``wide`` (index = x) as a line, emphasising ``highlight``.

    Context lines are thin and grey and drawn first; highlighted lines take
    the categorical slots in order and get a direct label at their last point.
    """
    if len(highlight) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} highlighted series are supported.")

    for name in wide.columns.difference(highlight):
        ax.plot(wide.index, wide[name], color=CONTEXT, linewidth=1, zorder=1)

    for color, name in zip(SERIES, highlight):
        series = wide[name].dropna()
        ax.plot(series.index, series.values, color=color, linewidth=2.2, zorder=3)
        ax.annotate(
            label_format.format(name=name, value=series.iloc[-1]),
            xy=(series.index[-1], series.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.margins(x=0.02)


def dumbbell(
    ax: plt.Axes,
    before: pd.Series,
    after: pd.Series,
    before_label: str,
    after_label: str,
) -> None:
    """Horizontal before/after chart, one row per index entry, sorted by ``after``."""
    order = after.sort_values().index
    y = range(len(order))
    ax.hlines(y, before[order], after[order], color=CONTEXT, linewidth=2, zorder=1)
    ax.scatter(before[order], y, s=40, color=BEFORE, label=before_label, zorder=2,
               edgecolor="white", linewidth=1)
    ax.scatter(after[order], y, s=40, color=AFTER, label=after_label, zorder=3,
               edgecolor="white", linewidth=1)
    ax.set_yticks(list(y), order)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
