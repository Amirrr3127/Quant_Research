"""Figures for the survivorship estimate. Presentation only: every number comes from
quant_research.common.preprocessing (survivorship_gap and vanished_names).

Two separate figures, one question each:
  plot_gap       how much of the point-in-time universe a survivor-only list misses over time
  plot_vanished  how many names stopped trading in each year

Uses matplotlib's Figure directly, not pyplot, so it works without a display (tests, CI).
"""
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

SURFACE = "#ffffff"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"    # series 1 of the default categorical palette
ORANGE = "#f47230"  # series 2


def _new_axes() -> tuple[Figure, object]:
    fig = Figure(figsize=(10, 5), facecolor=SURFACE, layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: Figure, path) -> None:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor=SURFACE)


def _vanished_per_year(gap: pd.DataFrame, vanished: pd.DataFrame) -> pd.Series:
    """Names that stopped trading, by calendar year of their last trading date.

    Years with none are kept as zeros so the gaps are visible.
    """
    gone = vanished.loc[vanished["vanished"], "last_date"]
    first_year = gap["month_end"].min().year
    last_year = gap["month_end"].max().year
    if not gone.empty:
        last_year = max(last_year, gone.max().year)
    years = list(range(first_year, last_year + 1))
    if gone.empty:
        return pd.Series(0, index=years)
    return gone.dt.year.value_counts().reindex(years, fill_value=0)


def plot_gap(gap: pd.DataFrame, path=None) -> Figure:
    """What a survivor-only universe leaves out at each month-end, as a share of the names and
    as a share of the traded value of the point-in-time universe. Saves a PNG if path is given.
    """
    fig, ax = _new_axes()
    ax.plot(gap["month_end"], gap["pct_missing"], color=BLUE, linewidth=1.8,
            label="Names missing")
    ax.plot(gap["month_end"], gap["pct_tv_missing"], color=ORANGE, linewidth=1.8,
            label="Traded value missing")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("% of point-in-time universe", color=INK_SOFT, fontsize=9)
    ax.set_title("What a survivor-only universe leaves out, at each month-end",
                 loc="left", color=INK, fontsize=11)
    # Upper right: the lines are close to zero there, so the legend covers nothing.
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)
    _save(fig, path)
    return fig


def plot_vanished(gap: pd.DataFrame, vanished: pd.DataFrame, path=None) -> Figure:
    """Names that stopped trading, by calendar year of their last trade. gap only sets the first
    year. Saves a PNG if path is given.
    """
    fig, ax = _new_axes()
    counts = _vanished_per_year(gap, vanished)
    ax.bar(list(counts.index), counts.values, color=BLUE, width=0.7)
    ax.set_ylim(0, max(counts.max(), 1) * 1.12)  # headroom so the tallest bar isn't flush
    ax.set_xticks(list(counts.index))
    ax.set_ylabel("names", color=INK_SOFT, fontsize=9)
    ax.set_title("Names that stopped trading, by year of their last trade",
                 loc="left", color=INK, fontsize=11)
    _save(fig, path)
    return fig
