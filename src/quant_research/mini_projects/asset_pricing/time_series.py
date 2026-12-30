"""Time-series regressions of portfolio excess returns on factors, and the Gibbons-Ross-Shanken
(GRS) test of whether the alphas are jointly zero. Spec: docs/specs/asset_pricing.md.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class TSResult:
    alpha: pd.Series        # intercept of each portfolio
    betas: pd.DataFrame     # portfolios by factors
    t_alpha: pd.Series      # t-statistic of the intercept (classical OLS standard error)
    r2: pd.Series
    resid: pd.DataFrame     # months by portfolios


def ts_regressions(excess: pd.DataFrame, factors: pd.DataFrame) -> TSResult:
    """OLS of each portfolio's excess return on the factors, with an intercept.

    excess is months by portfolios, factors is months by factors, on the same index.
    """
    if not excess.index.equals(factors.index):
        raise ValueError("excess returns and factors must have the same index")
    r = excess.to_numpy(dtype=float)
    f = factors.to_numpy(dtype=float)
    months, k = f.shape
    x = np.column_stack([np.ones(months), f])
    coef = np.linalg.lstsq(x, r, rcond=None)[0]                   # (1 + K) by N
    resid = r - x @ coef
    ssr = (resid ** 2).sum(axis=0)
    sigma2 = ssr / (months - k - 1)
    var_alpha = sigma2 * np.linalg.inv(x.T @ x)[0, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_alpha = coef[0] / np.sqrt(var_alpha)
        r2 = 1.0 - ssr / ((r - r.mean(axis=0)) ** 2).sum(axis=0)
    return TSResult(
        alpha=pd.Series(coef[0], index=excess.columns),
        betas=pd.DataFrame(coef[1:].T, index=excess.columns, columns=factors.columns),
        t_alpha=pd.Series(t_alpha, index=excess.columns),
        r2=pd.Series(r2, index=excess.columns),
        resid=pd.DataFrame(resid, index=excess.index, columns=excess.columns),
    )


def grs_test(excess: pd.DataFrame, factors: pd.DataFrame) -> dict:
    """GRS test that all N alphas are zero (Gibbons, Ross and Shanken, 1989).

    F = (T - N - K) / N * (a' S^-1 a) / (1 + m' W^-1 m), with a the alphas, S the residual
    covariance and W the factor covariance (both divided by T) and m the factor means. Under the
    null with normal, independent errors F has an F distribution with N and T - N - K degrees
    of freedom. Needs T > N + K.
    """
    months, n = excess.shape
    k = factors.shape[1]
    if months <= n + k:
        raise ValueError(f"need more months than portfolios plus factors, got T={months}, "
                         f"N={n}, K={k}")
    res = ts_regressions(excess, factors)
    a = res.alpha.to_numpy()
    resid = res.resid.to_numpy()
    sigma = resid.T @ resid / months
    f = factors.to_numpy(dtype=float)
    mu = f.mean(axis=0)
    omega = np.atleast_2d(np.cov(f, rowvar=False, ddof=0))
    quad = a @ np.linalg.solve(sigma, a) / (1.0 + mu @ np.linalg.solve(omega, mu))
    df1, df2 = n, months - n - k
    stat = df2 / df1 * quad
    return {
        "stat": float(stat), "p": float(stats.f.sf(stat, df1, df2)), "df1": df1, "df2": df2,
        "n_portfolios": n, "n_factors": k, "n_months": months,
        "mean_abs_alpha": float(res.alpha.abs().mean()),
        "max_abs_t_alpha": float(res.t_alpha.abs().max()),
    }
