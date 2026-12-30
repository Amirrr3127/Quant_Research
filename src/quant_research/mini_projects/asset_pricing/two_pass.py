"""Two-pass cross-sectional regression with the Shanken correction.
Spec: docs/specs/asset_pricing.md.

Pass one: time-series regressions give each portfolio's betas. Pass two: regress the portfolios'
average excess returns on those betas, with an intercept. The slopes are the prices of risk.
"""
import numpy as np
import pandas as pd

from quant_research.mini_projects.asset_pricing.time_series import ts_regressions


def two_pass(excess: pd.DataFrame, factors: pd.DataFrame) -> dict:
    """Prices of risk with two sets of standard errors.

    Returns lambda (const first, then one per factor), se_ols and t_ols (which treat the betas
    as known and ignore the sampling error of the factors), se_shanken and t_shanken (Shanken,
    1992), the cross-sectional R-squared and the betas.

    With X = [1, B], Sigma the residual covariance, Sigma_f the factor covariance padded with a
    zero row and column for the intercept and c = 1 + lambda' Sigma_f^-1 lambda:
        Var(lambda) = (c * A Sigma A' + Sigma_f*) / T,  A = (X'X)^-1 X'
    and the plain version is A Sigma A' / T.
    """
    res = ts_regressions(excess, factors)
    months, n = excess.shape
    k = factors.shape[1]
    betas = res.betas.to_numpy()
    mean_excess = excess.mean().to_numpy()

    x = np.column_stack([np.ones(n), betas])
    a = np.linalg.solve(x.T @ x, x.T)                              # (1 + K) by N
    lam = a @ mean_excess
    pricing_error = mean_excess - x @ lam
    centred = mean_excess - mean_excess.mean()
    r2 = float(1.0 - pricing_error @ pricing_error / (centred @ centred))

    resid = res.resid.to_numpy()
    sigma = resid.T @ resid / (months - k - 1)
    sigma_f = np.atleast_2d(np.cov(factors.to_numpy(dtype=float), rowvar=False, ddof=0))
    padded = np.zeros((k + 1, k + 1))
    padded[1:, 1:] = sigma_f
    c = 1.0 + lam[1:] @ np.linalg.solve(sigma_f, lam[1:])
    core = a @ sigma @ a.T
    names = ["const", *factors.columns]
    lam = pd.Series(lam, index=names)
    se_ols = pd.Series(np.sqrt(np.diag(core) / months), index=names)
    se_shanken = pd.Series(np.sqrt(np.diag(c * core + padded) / months), index=names)
    return {
        "lambda": lam, "se_ols": se_ols, "se_shanken": se_shanken,
        "t_ols": lam / se_ols, "t_shanken": lam / se_shanken,
        "r2": r2, "betas": res.betas,
    }
