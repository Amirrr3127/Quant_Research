"""Synthetic panels shared by the signal tests.

Most use a calendar with exactly 20 market days in every month (dates 1 to 20), so month lengths
do not blur the planted answers. Month m, day i (0-based) is row 20*m + i of the calendar.
"""
import numpy as np
import pandas as pd

START = "2012-01-01"


def uniform_calendar(n_months, days=20, start=START):
    starts = [pd.Timestamp(start) + pd.DateOffset(months=m) for m in range(n_months)]
    return pd.DatetimeIndex([s + pd.Timedelta(days=i) for s in starts for i in range(days)])


def last_per_month(calendar):
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby(s.dt.to_period("M")).max().to_numpy())


def to_long(ret):
    """Long returns table (date, isin, adj_close, ret) from a wide daily return matrix.

    A NaN return means the name did not trade that day, so it has no row, except on the first day.
    """
    traded = ret.notna()
    traded.iloc[0] = True
    adj = (100.0 * (1.0 + ret.fillna(0.0)).cumprod()).where(traded)
    a = (adj.rename_axis(index="date", columns="isin").reset_index()
            .melt(id_vars="date", value_name="adj_close"))
    r = (ret.rename_axis(index="date", columns="isin").reset_index()
            .melt(id_vars="date", value_name="ret"))
    out = a.merge(r, on=["date", "isin"]).dropna(subset=["adj_close"])
    return out[["date", "isin", "adj_close", "ret"]].reset_index(drop=True)


def full_universe(calendar, isins, values=None):
    rows = []
    for d in last_per_month(calendar):
        for k, isin in enumerate(isins):
            rows.append((d, isin, (values or {}).get(isin, 1e6 * (k + 1))))
    return pd.DataFrame(rows, columns=["month_end", "isin", "avg_traded_value"])


def constant_rate_panel(rates, n_months=18):
    """Every stock earns its own constant daily return."""
    calendar = uniform_calendar(n_months)
    isins = [f"S{i:03d}" for i in range(len(rates))]
    ret = pd.DataFrame(np.tile(np.asarray(rates, dtype=float), (len(calendar), 1)),
                       index=calendar, columns=isins)
    ret.iloc[0] = np.nan
    return to_long(ret), full_universe(calendar, isins), ret


def monthly_rate_panel(rates_by_month, values=None):
    """rates_by_month is months by stocks: each stock's constant daily return within each month."""
    rates = np.asarray(rates_by_month, dtype=float)
    calendar = uniform_calendar(rates.shape[0])
    isins = [f"S{i:03d}" for i in range(rates.shape[1])]
    ret = pd.DataFrame(np.repeat(rates, 20, axis=0), index=calendar, columns=isins)
    ret.iloc[0] = np.nan
    return to_long(ret), full_universe(calendar, isins, values), ret


def random_panel(n_stocks=8, n_months=15, seed=0, missing=0.04):
    rng = np.random.default_rng(seed)
    calendar = uniform_calendar(n_months)
    isins = [f"R{i:02d}" for i in range(n_stocks)]
    ret = pd.DataFrame(rng.normal(0.0005, 0.01, (len(calendar), n_stocks)),
                       index=calendar, columns=isins)
    ret = ret.mask(rng.random(ret.shape) < missing)
    ret.iloc[0] = np.nan
    values = {i: float(rng.uniform(1e5, 1e7)) for i in isins}
    return to_long(ret), full_universe(calendar, isins, values), ret
