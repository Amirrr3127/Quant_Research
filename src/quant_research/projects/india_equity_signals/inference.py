"""Inference for the signals: Newey-West tests, Holm and Benjamini-Hochberg corrections,
Fama-MacBeth, the IC decay curve with a half-life, and decile spreads with turnover.

Spec: docs/specs/inference.md. Everything here is a statistic on results that are already
trials in the registry. Nothing in this module logs a trial.
"""
import itertools
import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from quant_research.common import trial_registry
from quant_research.projects.india_equity_signals import evaluation as ev
from quant_research.projects.india_equity_signals import signals as sig

NW_LAGS = 3
MIN_NAMES = 100
NO_DECAY_LAMBDA = 2e-3      # a fitted decay rate below this (half-life over 346 days) is "no decay"


def _sign(signal: str, sign):
    return sign if sign is not None else sig.ORIENTATION.get(signal, 1)


# ---------------------------------------------------------------- Newey-West

def newey_west_se(x, lags: int = NW_LAGS) -> float:
    """Standard error of the mean of x, robust to autocorrelation (Newey and West, 1987).

    Bartlett weights 1 - l / (lags + 1) on the autocovariances of the demeaned series, all
    divided by n. Missing values are dropped first. lags=0 gives sqrt(gamma0 / n).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan")
    u = x - x.mean()
    long_run = float(u @ u) / n
    for lag in range(1, lags + 1):
        if lag >= n:
            break
        long_run += 2.0 * (1.0 - lag / (lags + 1)) * float(u[lag:] @ u[:-lag]) / n
    return math.sqrt(max(long_run, 0.0) / n)


def nw_t_test(x, lags: int = NW_LAGS) -> dict:
    """Mean, Newey-West standard error, t-statistic and two-sided Student-t p-value (n - 1 df)."""
    values = pd.Series(x, dtype=float).dropna().to_numpy()
    n = len(values)
    if n < 2:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"),
                "p": float("nan"), "n": n, "lags": lags}
    mean = float(values.mean())
    se = newey_west_se(values, lags)
    t = mean / se if se > 0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), df=n - 1)) if se > 0 else float("nan")
    return {"mean": mean, "se": se, "t": t, "p": p, "n": n, "lags": lags}


# ------------------------------------------------ multiple-testing corrections

def _check_family(p: pd.Series, m: int) -> None:
    if m < len(p):
        raise ValueError(f"the family size {m} is smaller than the {len(p)} tested p-values")


def holm(p, m: int) -> pd.Series:
    """Holm step-down adjusted p-values for a family of m tests, of which the given ones were
    tested. The m - k untested trials are treated as p = 1, so they sit after every tested one."""
    p = pd.Series(p, dtype=float)
    _check_family(p, m)
    values = p.to_numpy()
    order = np.argsort(values, kind="stable")
    factors = m - np.arange(len(values))
    adjusted = np.minimum(1.0, np.maximum.accumulate(factors * values[order]))
    out = np.empty_like(values)
    out[order] = adjusted
    return pd.Series(out, index=p.index)


def benjamini_hochberg(p, m: int) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (q-values) for a family of m tests, with the
    untested ones treated as p = 1."""
    p = pd.Series(p, dtype=float)
    _check_family(p, m)
    values = p.to_numpy()
    order = np.argsort(values, kind="stable")
    scaled = m / np.arange(1, len(values) + 1) * values[order]
    adjusted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    out = np.empty_like(values)
    out[order] = adjusted
    return pd.Series(out, index=p.index)


def adjusted_pvalues(p, registry_path=trial_registry.DEFAULT_PATH) -> pd.DataFrame:
    """Raw, Holm and Benjamini-Hochberg p-values with the family size read from the registry."""
    p = pd.Series(p, dtype=float)
    m = trial_registry.count_trials(registry_path)
    _check_family(p, m)
    return pd.DataFrame({"p": p, "holm": holm(p, m), "bh": benjamini_hochberg(p, m), "m": m})


# --------------------------------------------------------------- Fama-MacBeth

def fama_macbeth(frame: pd.DataFrame, signal: str, fwd: str = "fwd_ret", sign=None,
                 min_names: int = MIN_NAMES, lags: int = NW_LAGS) -> dict:
    """Monthly regressions of the forward return on the percentile rank of the oriented signal
    (rescaled to run from -0.5 to 0.5), then the mean slope with a Newey-West t-statistic.

    The slope is the return gap between the top and bottom of the ranking. Months with fewer
    than min_names valid names are skipped.
    """
    s = _sign(signal, sign)
    slopes = {}
    for month, g in frame[["month_end", signal, fwd]].groupby("month_end"):
        g = g.dropna()
        if len(g) < min_names:
            continue
        u = (s * g[signal]).rank()
        u = (u - 0.5) / len(g) - 0.5
        uc = u - u.mean()
        slopes[month] = float((uc * (g[fwd] - g[fwd].mean())).sum() / (uc ** 2).sum())
    series = pd.Series(slopes, dtype=float)
    return {**nw_t_test(series, lags), "slopes": series}


# ------------------------------------------------------------------ decay curve

def decay_lags(horizon: int) -> int:
    """Newey-West lags for an IC series at this horizon: at least 3, and one per month the
    horizon reaches into, because horizons beyond a month overlap with the next decision."""
    return max(NW_LAGS, math.ceil(horizon / 21))


def horizon_ics(adj_close: pd.DataFrame, frame: pd.DataFrame, signal: str, horizons, sign=None,
                min_names: int = MIN_NAMES) -> pd.DataFrame:
    """Mean rank IC between the oriented signal and the h-day return, for each horizon h.

    The h-day return runs from the close of the market day after the month-end to h market
    days later (adjusted closes). Decisions whose horizon runs past the end of the data have no
    IC. Returns mean_ic, a Newey-West standard error (decay_lags) and the number of months.
    """
    s = _sign(signal, sign)
    calendar = adj_close.index
    ends = sig.month_ends(calendar)
    pos = calendar.get_indexer(ends)
    px = adj_close.to_numpy(dtype=float)
    by_month = {m: g for m, g in frame[["month_end", "isin", signal]].groupby("month_end")}
    rows = {}
    for h in horizons:
        ics = []
        for k, d in enumerate(ends):
            g = by_month.get(d)
            t0 = pos[k] + 1
            t1 = t0 + h
            if g is None or t1 >= len(calendar):
                continue
            cols = adj_close.columns.get_indexer(g["isin"])
            ok = cols >= 0
            values = pd.DataFrame({
                "signal": s * g[signal].to_numpy()[ok],
                "ret": px[t1, cols[ok]] / px[t0, cols[ok]] - 1.0,
            }).dropna()
            if len(values) >= min_names:
                ics.append(values["signal"].rank().corr(values["ret"].rank()))
        ics = np.array(ics, dtype=float)
        rows[h] = {"mean_ic": float(ics.mean()) if len(ics) else float("nan"),
                   "se": newey_west_se(ics, decay_lags(h)) if len(ics) else float("nan"),
                   "n_months": len(ics)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mean_ic", "se", "n_months"]
                                  ).rename_axis("horizon")


def _decay_model(h, a, lam):
    return a * (1.0 - np.exp(-lam * h))


def fit_half_life(horizons, ics) -> dict:
    """Half-life of the signal's predictive power from the decay curve.

    If the daily predictive correlation decays like exp(-lambda * k), the IC of the h-day
    return satisfies IC(h) * sqrt(h) = a * (1 - exp(-lambda * h)). Fit a and lambda by nonlinear
    least squares; the half-life is ln(2) / lambda. If lambda comes out below NO_DECAY_LAMBDA the
    curve shows no decay in this range and the half-life is NaN with that status.
    """
    h = np.asarray(horizons, dtype=float)
    y = np.asarray(ics, dtype=float) * np.sqrt(h)
    ok = ~np.isnan(y)
    h, y = h[ok], y[ok]
    if len(h) < 5:
        return {"status": "too few points", "half_life": float("nan"),
                "lam": float("nan"), "a": float("nan")}
    start = [y[-1] / (1.0 - math.exp(-0.05 * h[-1])), 0.05]
    try:
        (a, lam), _ = optimize.curve_fit(_decay_model, h, y, p0=start,
                                         bounds=([-np.inf, 1e-3], [np.inf, 1.0]))
    except (RuntimeError, ValueError):
        return {"status": "fit failed", "half_life": float("nan"),
                "lam": float("nan"), "a": float("nan")}
    if lam < NO_DECAY_LAMBDA:
        return {"status": "no decay detected", "half_life": float("nan"),
                "lam": float(lam), "a": float(a)}
    if lam > 0.99:      # the fit ran into its upper bound: the curve is flat from the first day
        return {"status": "fit at upper bound", "half_life": float("nan"),
                "lam": float(lam), "a": float(a)}
    return {"status": "ok", "half_life": math.log(2.0) / float(lam),
            "lam": float(lam), "a": float(a)}


# ----------------------------------------------------------------- decile spreads

def decile_report(frame: pd.DataFrame, signal: str, fwd: str = "fwd_ret", sign=None,
                  n: int = 10, min_names: int = MIN_NAMES, lags: int = NW_LAGS) -> dict:
    """Equal-weight forward return of each decile of the oriented signal, the top-minus-bottom
    spread, and the one-way turnover of each leg.

    Returns decile_means (average over months, index 1..n), spread (per month), summary (mean
    spread, Newey-West t, annualised Sharpe with its standard error, months) and turnover:
    the average share of each leg's names that were not in it the month before.
    """
    s = _sign(signal, sign)
    means, spread, longs, shorts = [], {}, {}, {}
    for month, g in frame[["month_end", "isin", signal, fwd]].groupby("month_end"):
        g = g.dropna()
        if len(g) < min_names:
            continue
        d = ev.deciles(s * g[signal], n)
        by_decile = g.groupby(d)[fwd].mean().reindex(range(1, n + 1))
        means.append(by_decile)
        spread[month] = by_decile.iloc[-1] - by_decile.iloc[0]
        longs[month] = set(g.loc[d == n, "isin"])
        shorts[month] = set(g.loc[d == 1, "isin"])
    spread = pd.Series(spread, dtype=float)
    test = nw_t_test(spread, lags)
    sharpe = ev.sharpe_with_se(spread)
    return {
        "decile_means": (pd.concat(means, axis=1).mean(axis=1) if means
                         else pd.Series(np.nan, index=range(1, n + 1))),
        "spread": spread,
        "summary": {"mean_spread": test["mean"], "t": test["t"], "sharpe": sharpe["sharpe"],
                    "sharpe_se": sharpe["se"], "n": test["n"]},
        "turnover": {"long": _turnover(longs), "short": _turnover(shorts)},
    }


def _turnover(legs: dict) -> float:
    """Average over consecutive months of the share of this month's names not held last month."""
    months = sorted(legs)
    shares = [1.0 - len(legs[b] & legs[a]) / len(legs[b])
              for a, b in itertools.pairwise(months) if legs[b]]
    return float(np.mean(shares)) if shares else float("nan")
