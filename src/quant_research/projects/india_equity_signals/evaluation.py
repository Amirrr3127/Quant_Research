"""Deciles, rank IC, long-short returns, H6 volatility scaling and the crash-month table.

Spec: docs/specs/signals.md. A frame here is the output of signals.build_signal_frame: one row
per (month_end, isin) with signal columns and fwd_ret.
"""
import numpy as np
import pandas as pd

from quant_research.projects.india_equity_signals import signals as sig

MIN_NAMES = 100          # a month needs this many valid names to be used
H6_WINDOW = 126          # market days of long-short returns for the volatility estimate
H6_MIN_OBS = 100
H6_TARGET = 0.12         # annual volatility target
H6_CAP = 2.0             # leverage cap


def deciles(values: pd.Series, n: int = 10) -> pd.Series:
    """Bin 1 to n by rank, bin sizes differing by at most one. Ties are split by order, so the
    counts stay equal. Missing values stay missing."""
    rank = values.rank(method="first")
    count = rank.notna().sum()
    if count == 0:
        return rank
    return np.floor((rank - 1) * n / count) + 1


def _sign(signal: str, sign):
    return sign if sign is not None else sig.ORIENTATION.get(signal, 1)


def monthly_rank_ic(frame: pd.DataFrame, signal: str, fwd: str = "fwd_ret", sign=None,
                    min_names: int = MIN_NAMES) -> pd.Series:
    """Spearman rank correlation of the oriented signal with the forward return, per month_end.

    Months with fewer than min_names valid names have no IC. Missing values are left out.
    """
    s = _sign(signal, sign)
    out = {}
    for month, g in frame[["month_end", signal, fwd]].groupby("month_end"):
        g = g.dropna()
        out[month] = (s * g[signal].rank().corr(g[fwd].rank())) if len(g) >= min_names else np.nan
    return pd.Series(out, dtype=float).rename_axis("month_end")


def long_short_returns(frame: pd.DataFrame, signal: str, fwd: str = "fwd_ret", sign=None,
                       n: int = 10, min_names: int = MIN_NAMES) -> pd.Series:
    """Equal-weight top decile minus bottom decile of the oriented signal, per month_end."""
    s = _sign(signal, sign)
    out = {}
    for month, g in frame[["month_end", signal, fwd]].groupby("month_end"):
        g = g.dropna()
        if len(g) < min_names:
            out[month] = np.nan
            continue
        d = deciles(s * g[signal], n)
        out[month] = g.loc[d == n, fwd].mean() - g.loc[d == 1, fwd].mean()
    return pd.Series(out, dtype=float).rename_axis("month_end")


def daily_long_short(returns: pd.DataFrame, frame: pd.DataFrame, signal: str, sign=None,
                     n: int = 10, min_names: int = MIN_NAMES) -> pd.Series:
    """Daily return of the long-short portfolio, indexed by market day.

    The portfolio chosen at a month-end d (top and bottom decile of the oriented signal) is held
    from the close of the next market day to the close of the next month-end's next market day,
    so its first return is the day after that. Each day it is the average return of the long
    names minus that of the short names (equal weights reset daily, a simplification). Days
    before the first portfolio are missing. The last portfolio runs to the end of the data.
    """
    s = _sign(signal, sign)
    ret = returns.pivot(index="date", columns="isin", values="ret").sort_index()
    calendar = ret.index
    ends = sig.month_ends(calendar)
    pos = calendar.get_indexer(ends)
    values = ret.to_numpy(dtype=float)
    out = np.full(len(calendar), np.nan)
    by_month = {m: g for m, g in frame.groupby("month_end")}
    for k, d in enumerate(ends):
        g = by_month.get(d)
        if g is None:
            continue
        g = g[["isin", signal]].dropna()
        if len(g) < min_names:
            continue
        dec = deciles(s * g[signal], n)
        longs = ret.columns.get_indexer(g.loc[dec == n, "isin"])
        shorts = ret.columns.get_indexer(g.loc[dec == 1, "isin"])
        first = pos[k] + 2
        last = (pos[k + 1] + 1) if k + 1 < len(ends) else len(calendar) - 1
        last = min(last, len(calendar) - 1)
        if first > last:
            continue
        block = values[first:last + 1]
        long_leg = pd.DataFrame(block[:, longs[longs >= 0]]).mean(axis=1).to_numpy()
        short_leg = pd.DataFrame(block[:, shorts[shorts >= 0]]).mean(axis=1).to_numpy()
        out[first:last + 1] = long_leg - short_leg
    return pd.Series(out, index=calendar)


def vol_scaled_weights(ls_daily: pd.Series, decisions, window: int = H6_WINDOW,
                       min_obs: int = H6_MIN_OBS, target: float = H6_TARGET,
                       cap: float = H6_CAP) -> pd.Series:
    """H6 weight at each decision date: the daily volatility target over the standard deviation
    of the long-short returns in the window of market days ending on that date, capped at cap.
    Uses nothing after the decision date. Missing until min_obs days exist."""
    sigma = ls_daily.rolling(window, min_periods=min_obs).std().reindex(decisions)
    return (target / np.sqrt(252) / sigma).clip(upper=cap)


def monthly_market_returns(market_daily: pd.Series) -> pd.Series:
    """Market return over each decision's holding period (same days as the forward return),
    indexed by month-end. The last month-end and any incomplete period have none."""
    calendar = market_daily.index
    ends = sig.month_ends(calendar)
    pos = calendar.get_indexer(ends)
    out = pd.Series(np.nan, index=ends)
    for k in range(len(ends) - 1):
        t0, t1 = pos[k] + 1, pos[k + 1] + 1
        if t1 >= len(calendar):
            continue
        out.iloc[k] = float(np.prod(1.0 + market_daily.iloc[t0 + 1:t1 + 1].fillna(0.0)) - 1.0)
    return out


def crash_months(ls: pd.Series, market_monthly: pd.Series, in_sample_end, n: int = 10
                 ) -> pd.DataFrame:
    """The n worst in-sample months of a long-short series, with the market around them.

    sharp_rebound follows the hypothesis log: the market's return that month is above the 90th
    percentile of in-sample monthly market returns and the market fell over the 12 months before.
    """
    ls = ls.dropna()
    common = ls.index.intersection(market_monthly.index)
    common = common[common <= pd.Timestamp(in_sample_end)]
    prior = ((1.0 + market_monthly).rolling(12).apply(np.prod, raw=True).shift(1) - 1.0)
    threshold = market_monthly.loc[common].quantile(0.9)
    table = pd.DataFrame({
        "ls_return": ls.loc[common],
        "market_return": market_monthly.loc[common],
        "market_prior_12m": prior.loc[common],
    })
    table["sharp_rebound"] = ((table["market_return"] > threshold)
                              & (table["market_prior_12m"] < 0))
    table.index.name = "month_end"
    return table.sort_values("ls_return").head(n).reset_index()


def sharpe_with_se(monthly_returns: pd.Series) -> dict:
    """Annualised Sharpe ratio of monthly returns with its standard error (Lo, 2002, no
    autocorrelation correction) and the number of months."""
    r = pd.Series(monthly_returns).dropna()
    n = len(r)
    monthly = r.mean() / r.std()
    return {"sharpe": float(monthly * np.sqrt(12)),
            "se": float(np.sqrt((1.0 + 0.5 * monthly ** 2) / n) * np.sqrt(12)),
            "n": n}
