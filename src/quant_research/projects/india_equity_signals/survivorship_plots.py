"""Figures for the survivorship estimate. Presentation only: every number comes from
quant_research.common.preprocessing (survivorship_gap and vanished_names).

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


def _tidy(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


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


def plot_survivorship(gap: pd.DataFrame, vanished: pd.DataFrame, path=None) -> Figure:
    """Two panels. Top: how much of the point-in-time universe a survivor-only list misses, as a
    share of names and as a share of traded value, at each month-end. Bottom: how many names
    stopped trading in each year. Saves a PNG if path is given. Returns the Figure.
    """
    fig = Figure(figsize=(11, 8), facecolor=SURFACE, layout="constrained")
    top, bottom = fig.subplots(2, 1)

    series = [("pct_missing", "Names missing", BLUE),
              ("pct_tv_missing", "Traded value missing", ORANGE)]
    for column, label, color in series:
        top.plot(gap["month_end"], gap[column], color=color, linewidth=1.8, label=label)

    # Direct labels at the right-hand end; nudge them apart when the two ends are close.
    last = gap.iloc[-1]
    higher = max(series, key=lambda s: last[s[0]])
    close_together = abs(last["pct_missing"] - last["pct_tv_missing"]) < 5
    for column, label, _ in series:
        nudge = 0
        if close_together:
            nudge = 6 if (column, label, _) == higher else -6
        top.annotate(label, (gap["month_end"].iloc[-1], last[column]), xytext=(6, nudge),
                     textcoords="offset points", va="center", fontsize=9, color=INK)
    start, end = gap["month_end"].min(), gap["month_end"].max()
    top.set_xlim(start, end + max(end - start, pd.Timedelta(days=30)) * 0.18)
    top.set_ylim(bottom=0)
    top.set_ylabel("% of point-in-time universe", color=INK_SOFT, fontsize=9)
    top.set_title("What a survivor-only universe leaves out, at each month-end",
                  loc="left", color=INK, fontsize=11)
    top.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
    _tidy(top)

    counts = _vanished_per_year(gap, vanished)
    bottom.bar(list(counts.index), counts.values, color=BLUE, width=0.7)
    bottom.set_xticks(list(counts.index))
    bottom.set_ylabel("names", color=INK_SOFT, fontsize=9)
    bottom.set_title("Names that stopped trading, by year of their last trade",
                     loc="left", color=INK, fontsize=11)
    _tidy(bottom)

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor=SURFACE)
    return fig
