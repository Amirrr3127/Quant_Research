"""Vectorised signals H1 to H5 and forward returns, as defined in docs/specs/signals.md.

Everything works on dates-by-companies matrices. A row is one market day (a date present in the
panel), so "60 days" means 60 rows. Nothing here looks past the decision date: every window ends
on the month-end row, and the market proxy at day t uses only universes from month-ends before t.
tests/test_signals.py checks the matrices against plain loops written straight from the spec.
"""
import numpy as np
import pandas as pd

WINDOW = 60          # market days for volatility, beta and idiosyncratic volatility
MIN_OBS = 50         # valid daily returns needed inside the window
SHRINK = 2 / 3       # weight on the raw beta; the rest goes to 1
FALLBACK_DAYS = 5    # a month-end price may be this many market days stale
MIN_MARKET_NAMES = 50

# +1: higher value, higher expected return. From the hypothesis log.
ORIENTATION = {"mom_12_1": 1, "rev_1m": -1, "vol_60d": -1, "beta_60d": -1, "ivol_60d": -1}


def month_ends(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last market day of each calendar month in the calendar."""
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby(s.dt.to_period("M")).max().to_numpy())


def month_end_prices(adj_close: pd.DataFrame, fallback_days: int = FALLBACK_DAYS) -> pd.DataFrame:
    """Adjusted close on each month's last market day. A name that did not trade that day uses
    its latest close from the previous fallback_days market days, else it is missing."""
    filled = adj_close.ffill(limit=fallback_days)
    return filled.loc[month_ends(adj_close.index)]


def market_returns(ret: pd.DataFrame, universe: pd.DataFrame,
                   min_names: int = MIN_MARKET_NAMES) -> pd.Series:
    """Daily market proxy: the traded-value-weighted average return of the names in the most
    recent month-end universe strictly before each day (the first universe for earlier days).

    Names with no return that day are left out and the weights renormalised. A day with fewer
    than min_names names has no market return.
    """
    ends = pd.DatetimeIndex(sorted(universe["month_end"].unique()))
    weights = np.zeros((len(ends), ret.shape[1]))
    rows = ends.get_indexer(universe["month_end"])
    cols = ret.columns.get_indexer(universe["isin"])
    ok = cols >= 0
    weights[rows[ok], cols[ok]] = universe["avg_traded_value"].to_numpy(dtype=float)[ok]
    k = np.searchsorted(ends.to_numpy(), ret.index.to_numpy(), side="left") - 1
    w = weights[np.clip(k, 0, None)]
    r = ret.to_numpy(dtype=float)
    valid = ~np.isnan(r)
    num = (w * np.where(valid, r, 0.0)).sum(axis=1)
    den = (w * valid).sum(axis=1)
    n = ((w > 0) & valid).sum(axis=1)
    good = (n >= min_names) & (den > 0)
    out = np.full(len(ret), np.nan)
    out[good] = num[good] / den[good]
    return pd.Series(out, index=ret.index)


def rolling_regression(ret: pd.DataFrame, mkt: pd.Series, window: int = WINDOW,
                       min_obs: int = MIN_OBS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling OLS of each name's daily return on the market return, on days where both exist.

    Returns raw beta and the standard deviation of the residuals (ddof 2), both NaN when fewer
    than min_obs joint days are in the window. Built from rolling sums, so it stays fast.
    """
    m = mkt.to_numpy(dtype=float)[:, None]
    r = ret.to_numpy(dtype=float)
    valid = ~np.isnan(r) & ~np.isnan(m)

    def frame(values):
        return pd.DataFrame(values, index=ret.index, columns=ret.columns)

    y = frame(np.where(valid, r, np.nan))
    x = frame(np.where(valid, m, np.nan))

    def roll(df):
        return df.rolling(window, min_periods=1).sum()

    n = roll(frame(valid.astype(float)))
    sx, sy = roll(x), roll(y)
    sxx, sxy, syy = roll(x * x), roll(x * y), roll(y * y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cxx = sxx - sx * sx / n
        cxy = sxy - sx * sy / n
        cyy = syy - sy * sy / n
        beta = cxy / cxx
        resid_ss = (cyy - beta * cxy).clip(lower=0.0)
        ivol = np.sqrt(resid_ss / (n - 2))
    ok = (n >= min_obs) & (cxx > 1e-12)
    return beta.where(ok), ivol.where(ok)


def forward_returns(adj_close: pd.DataFrame) -> pd.DataFrame:
    """Forward return of each decision: close of the next market day after the month-end to the
    close of the next market day after the following month-end. A name that did not trade on
    either day has none, and neither does the last month-end."""
    calendar = adj_close.index
    ends = month_ends(calendar)
    pos = calendar.get_indexer(ends)
    t0 = pos + 1
    t1 = np.append(pos[1:] + 1, len(calendar))
    px = adj_close.to_numpy(dtype=float)
    out = np.full((len(ends), adj_close.shape[1]), np.nan)
    ok = (t0 < len(calendar)) & (t1 < len(calendar))
    out[ok] = px[t1[ok]] / px[t0[ok]] - 1.0
    return pd.DataFrame(out, index=ends, columns=adj_close.columns)


def _wide(returns: pd.DataFrame, column: str, isins: list) -> pd.DataFrame:
    sub = returns[returns["isin"].isin(isins)]
    return (sub.pivot(index="date", columns="isin", values=column).sort_index()
               .reindex(columns=isins))


def build_signal_frame(returns: pd.DataFrame, universe: pd.DataFrame, last_decision=None,
                       min_market_names: int = MIN_MARKET_NAMES) -> pd.DataFrame:
    """One row per (month_end, isin) in the universe with H1 to H5 and the forward return.

    returns has date, isin, adj_close, ret (the company panel's adjusted returns). universe has
    month_end, isin, avg_traded_value. Month-ends after last_decision are dropped.
    """
    isins = sorted(universe["isin"].unique())
    adj = _wide(returns, "adj_close", isins)
    ret = _wide(returns, "ret", isins)
    ends = month_ends(adj.index)

    px = month_end_prices(adj)
    mkt = market_returns(ret, universe, min_market_names)
    beta_raw, ivol = rolling_regression(ret, mkt)
    vol = ret.rolling(WINDOW, min_periods=MIN_OBS).std()
    pieces = {
        "mom_12_1": px.shift(1) / px.shift(12) - 1.0,
        "rev_1m": px / px.shift(1) - 1.0,
        "vol_60d": vol.loc[ends],
        "beta_60d": (SHRINK * beta_raw + (1.0 - SHRINK)).loc[ends],
        "ivol_60d": ivol.loc[ends],
        "fwd_ret": forward_returns(adj),
    }

    base = universe[["month_end", "isin", "avg_traded_value"]].copy()
    r = ends.get_indexer(base["month_end"])
    c = pd.Index(isins).get_indexer(base["isin"])
    if (r < 0).any():
        raise ValueError("a universe month_end is not the last market day of its month")
    for name, df in pieces.items():
        base[name] = df.reindex(index=ends, columns=isins).to_numpy(dtype=float)[r, c]
    if last_decision is not None:
        base = base[base["month_end"] <= pd.Timestamp(last_decision)]
    return base.sort_values(["month_end", "isin"]).reset_index(drop=True)
