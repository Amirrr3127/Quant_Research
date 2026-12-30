"""Asset-pricing core: Ken French parsing, time-series alphas, the GRS test, the two-pass
cross-sectional regression with the Shanken correction, and the size check.

Spec: docs/specs/asset_pricing.md. These tests judge the code, so each one says what answer it expects
and why. Most use simulated data with a known answer.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quant_research.mini_projects.asset_pricing import ken_french as kf
from quant_research.mini_projects.asset_pricing import time_series as ts
from quant_research.mini_projects.asset_pricing import two_pass as tp

# ----------------------------------------------------------------- file parsing

PORTFOLIO_TEXT = """This file was created using the 202610 CRSP database.
It contains value- and equal-weighted returns.

  Average Value Weighted Returns -- Monthly
,SMALL LoBM,ME1 BM2
196307,  1.00,  2.00
196308, -99.99,  3.00
196309, -999,  4.00

  Average Equal Weighted Returns -- Monthly
,SMALL LoBM,ME1 BM2
196307, 10.00, 20.00
196308, 30.00, 40.00

  Average Value Weighted Returns -- Annual
,SMALL LoBM,ME1 BM2
1963, 5.00, 6.00

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

FACTOR_TEXT = """This file was created using the 202610 CRSP database.
The 1-month TBill rate data until 202405 are from Ibbotson Associates.

,Mkt-RF,SMB,HML,RF
196307,  -0.39,  -0.44,  -0.89,   0.27
196308,   5.07,  -0.80,   1.68,   0.25
196309,  -1.57,  -0.43,   0.00,   0.30

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
1964,  12.00,  3.00,  4.00,  3.50
"""


def test_parse_reads_only_the_named_block_and_converts_percent_to_decimals():
    out = kf.parse_ff_block(PORTFOLIO_TEXT, "Average Value Weighted Returns -- Monthly")
    assert list(out.columns) == ["SMALL LoBM", "ME1 BM2"]
    assert list(out.index) == [pd.Period("1963-07"), pd.Period("1963-08"), pd.Period("1963-09")]
    assert out.loc[pd.Period("1963-07")].to_numpy() == pytest.approx([0.01, 0.02])
    assert out["ME1 BM2"].to_numpy() == pytest.approx([0.02, 0.03, 0.04])


def test_parse_turns_both_missing_codes_into_nan():
    out = kf.parse_ff_block(PORTFOLIO_TEXT, "Average Value Weighted Returns -- Monthly")
    assert np.isnan(out.loc[pd.Period("1963-08"), "SMALL LoBM"])
    assert np.isnan(out.loc[pd.Period("1963-09"), "SMALL LoBM"])
    assert out["SMALL LoBM"].notna().sum() == 1


def test_parse_without_a_title_reads_the_first_monthly_block_and_skips_the_annual_one():
    out = kf.parse_ff_block(FACTOR_TEXT)
    assert list(out.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(out) == 3
    assert out.loc[pd.Period("1963-08"), "Mkt-RF"] == pytest.approx(0.0507)
    assert pd.Period("1964-01") not in out.index


def test_excess_returns_subtract_the_risk_free_rate_and_the_factors_drop_rf():
    excess, factors = kf.load_excess_returns(
        PORTFOLIO_TEXT, FACTOR_TEXT, start="1963-07", end="1963-12")
    assert list(factors.columns) == ["Mkt-RF", "SMB", "HML"]
    # only 1963-07 has no missing value in the portfolios
    assert list(excess.index) == [pd.Period("1963-07")] == list(factors.index)
    assert excess.iloc[0].to_numpy() == pytest.approx([0.01 - 0.0027, 0.02 - 0.0027])
    assert factors.iloc[0].to_numpy() == pytest.approx([-0.0039, -0.0044, -0.0089])


def test_the_sample_window_is_inclusive_at_both_ends():
    text = "\n,A\n" + "\n".join(f"{y}{m:02d},  1.00" for y in (1963, 1964) for m in range(1, 13))
    ftext = "\n,Mkt-RF,SMB,HML,RF\n" + "\n".join(
        f"{y}{m:02d}, 1.0, 1.0, 1.0, 0.1" for y in (1963, 1964) for m in range(1, 13))
    title = "  Average Value Weighted Returns -- Monthly"
    excess, factors = kf.load_excess_returns(title + text, ftext, start="1963-07", end="1964-03")
    assert excess.index[0] == pd.Period("1963-07")
    assert excess.index[-1] == pd.Period("1964-03")
    assert len(excess) == 9 == len(factors)


ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ken_french"


@pytest.mark.skipif(not (ROOT / "portfolios_25" / "csv").exists(),
                    reason="Ken French files not downloaded")
def test_the_real_files_load_into_the_spec_sample():
    excess, factors = kf.load_ken_french(ROOT)
    assert excess.shape == (750, 25)
    assert factors.shape == (750, 3)
    assert excess.index[0] == pd.Period("1963-07") and excess.index[-1] == pd.Period("2025-12")
    assert not excess.isna().any().any() and not factors.isna().any().any()
    assert excess.abs().max().max() < 1.0       # decimals, not percent


# ------------------------------------------------------------------- simulation

def simulate(rng, T, N, K, alpha=0.0, mu=None, vol=None, betas=None, err_scale=0.01):
    """Monthly returns from a known factor model: R = alpha + B f + e, with normal f and e."""
    mu = np.full(K, 0.004) if mu is None else np.asarray(mu, dtype=float)
    vol = np.full(K, 0.04) if vol is None else np.asarray(vol, dtype=float)
    betas = rng.uniform(0.3, 1.5, size=(N, K)) if betas is None else np.asarray(betas)
    a = rng.normal(size=(N, N)) * err_scale / np.sqrt(N) * 3
    factors = rng.normal(size=(T, K)) * vol + mu
    errors = rng.normal(size=(T, N)) @ a.T
    returns = alpha + factors @ betas.T + errors
    index = pd.period_range("1980-01", periods=T, freq="M")
    cols = [f"P{i:02d}" for i in range(N)]
    fcols = [f"F{k}" for k in range(K)]
    return (pd.DataFrame(returns, index=index, columns=cols),
            pd.DataFrame(factors, index=index, columns=fcols), betas)


# ------------------------------------------------------ time-series regressions

def test_noiseless_data_gives_the_exact_alphas_betas_and_r_squared():
    rng = np.random.default_rng(0)
    T, K = 120, 2
    f = pd.DataFrame(rng.normal(0, 0.04, (T, K)), columns=["F0", "F1"])
    betas = np.array([[0.5, 1.0], [1.0, -0.2], [1.5, 0.3], [0.8, 0.8]])
    alphas = np.array([0.001, -0.002, 0.0, 0.003])
    excess = pd.DataFrame(alphas + f.to_numpy() @ betas.T, columns=list("ABCD"))
    res = ts.ts_regressions(excess, f)
    assert res.alpha.to_numpy() == pytest.approx(alphas, abs=1e-12)
    assert res.betas.to_numpy() == pytest.approx(betas, abs=1e-12)
    assert res.r2.to_numpy() == pytest.approx(1.0)
    assert list(res.betas.index) == list("ABCD") and list(res.betas.columns) == ["F0", "F1"]


def test_alphas_t_statistics_and_residuals_match_a_plain_numpy_calculation():
    rng = np.random.default_rng(1)
    excess, factors, _ = simulate(rng, T=200, N=3, K=2, alpha=0.002)
    res = ts.ts_regressions(excess, factors)
    x = np.column_stack([np.ones(200), factors.to_numpy()])
    for j, name in enumerate(excess.columns):
        y = excess[name].to_numpy()
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ coef
        s2 = resid @ resid / (200 - 3)
        t_alpha = coef[0] / np.sqrt(s2 * np.linalg.inv(x.T @ x)[0, 0])
        assert res.alpha[name] == pytest.approx(coef[0])
        assert res.betas.loc[name].to_numpy() == pytest.approx(coef[1:])
        assert res.t_alpha[name] == pytest.approx(t_alpha)
        assert res.r2[name] == pytest.approx(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())))
        assert res.resid[name].to_numpy() == pytest.approx(resid)


def test_residuals_have_mean_zero_and_are_orthogonal_to_the_factors():
    rng = np.random.default_rng(2)
    excess, factors, _ = simulate(rng, T=150, N=5, K=3)
    res = ts.ts_regressions(excess, factors)
    assert np.abs(res.resid.mean()).max() < 1e-12
    assert np.abs(res.resid.to_numpy().T @ factors.to_numpy()).max() < 1e-10


# -------------------------------------------------------------------------- GRS

def grs_by_hand(excess, factors):
    """The GRS statistic from the formula in the spec, written independently of the module."""
    r, f = excess.to_numpy(), factors.to_numpy()
    T, N = r.shape
    K = f.shape[1]
    x = np.column_stack([np.ones(T), f])
    coef = np.linalg.lstsq(x, r, rcond=None)[0]
    alpha = coef[0]
    resid = r - x @ coef
    sigma = resid.T @ resid / T
    mu = f.mean(axis=0)
    omega = np.atleast_2d(np.cov(f, rowvar=False, ddof=0))
    quad = alpha @ np.linalg.solve(sigma, alpha) / (1 + mu @ np.linalg.solve(omega, mu))
    return (T - N - K) / N * quad


def test_grs_matches_a_hand_built_matrix_calculation_and_its_p_value():
    rng = np.random.default_rng(3)
    excess, factors, _ = simulate(rng, T=60, N=4, K=2, alpha=0.003)
    out = ts.grs_test(excess, factors)
    expected = grs_by_hand(excess, factors)
    assert out["stat"] == pytest.approx(expected)
    assert (out["df1"], out["df2"]) == (4, 54)
    assert out["p"] == pytest.approx(stats.f.sf(expected, 4, 54))
    assert (out["n_portfolios"], out["n_factors"], out["n_months"]) == (4, 2, 60)


def test_with_one_portfolio_and_one_factor_grs_is_the_squared_alpha_t_statistic():
    rng = np.random.default_rng(4)
    excess, factors, _ = simulate(rng, T=90, N=1, K=1, alpha=0.002)
    t_alpha = ts.ts_regressions(excess, factors).t_alpha.iloc[0]
    assert ts.grs_test(excess, factors)["stat"] == pytest.approx(t_alpha ** 2)


def test_grs_does_not_change_when_returns_and_factors_are_rescaled():
    rng = np.random.default_rng(5)
    excess, factors, _ = simulate(rng, T=100, N=5, K=3, alpha=0.001)
    base = ts.grs_test(excess, factors)["stat"]
    assert ts.grs_test(excess * 100, factors * 100)["stat"] == pytest.approx(base)


def test_grs_reports_the_mean_absolute_alpha_and_the_largest_t_statistic():
    rng = np.random.default_rng(6)
    excess, factors, _ = simulate(rng, T=100, N=5, K=2, alpha=0.002)
    res = ts.ts_regressions(excess, factors)
    out = ts.grs_test(excess, factors)
    assert out["mean_abs_alpha"] == pytest.approx(res.alpha.abs().mean())
    assert out["max_abs_t_alpha"] == pytest.approx(res.t_alpha.abs().max())


def test_grs_needs_more_months_than_portfolios_plus_factors():
    rng = np.random.default_rng(7)
    excess, factors, _ = simulate(rng, T=6, N=5, K=1)    # T = 6 = N + K
    with pytest.raises(ValueError):
        ts.grs_test(excess, factors)


# ----------------------------------------------------------- size check and power

def rejection_rate(alpha, n_sims, seed, T=240, N=25, K=3):
    rng = np.random.default_rng(seed)
    mu, vol = [0.005, 0.002, 0.003], [0.045, 0.03, 0.03]
    betas = rng.uniform(0.3, 1.5, size=(N, K))
    rejects = 0
    for _ in range(n_sims):
        excess, factors, _ = simulate(rng, T, N, K, alpha=alpha, mu=mu, vol=vol, betas=betas)
        rejects += ts.grs_test(excess, factors)["p"] < 0.05
    return rejects / n_sims


def test_the_grs_test_rejects_about_five_percent_when_the_model_is_true():
    rate = rejection_rate(alpha=0.0, n_sims=4000, seed=123)
    assert 0.04 <= rate <= 0.06


def test_the_grs_test_has_power_against_a_half_percent_monthly_alpha():
    assert rejection_rate(alpha=0.005, n_sims=300, seed=321) > 0.9


# -------------------------------------------------------------------- two-pass

def test_two_pass_recovers_prices_of_risk_equal_to_the_factor_means_when_noiseless():
    rng = np.random.default_rng(8)
    T, N, K = 200, 12, 2
    f = pd.DataFrame(rng.normal([0.005, 0.002], [0.04, 0.03], (T, K)), columns=["F0", "F1"])
    betas = rng.uniform(0.2, 1.6, size=(N, K))
    excess = pd.DataFrame(f.to_numpy() @ betas.T, columns=[f"P{i}" for i in range(N)])
    out = tp.two_pass(excess, f)
    assert out["lambda"]["F0"] == pytest.approx(f["F0"].mean(), abs=1e-12)
    assert out["lambda"]["F1"] == pytest.approx(f["F1"].mean(), abs=1e-12)
    assert out["lambda"]["const"] == pytest.approx(0.0, abs=1e-12)
    assert out["r2"] == pytest.approx(1.0)


def test_two_pass_recovers_a_price_of_risk_that_differs_from_the_factor_mean():
    rng = np.random.default_rng(9)
    T, N = 200, 15
    f = pd.DataFrame(rng.normal(0.004, 0.03, (T, 1)), columns=["F0"])
    betas = rng.uniform(0.3, 1.7, size=(N, 1))
    lam, lam0 = 0.011, 0.001
    alpha = lam0 + betas[:, 0] * (lam - f["F0"].mean())   # so that mean return = lam0 + beta * lam
    excess = pd.DataFrame(alpha + f.to_numpy() @ betas.T, columns=[f"P{i}" for i in range(N)])
    out = tp.two_pass(excess, f)
    assert out["lambda"]["F0"] == pytest.approx(lam, abs=1e-12)
    assert out["lambda"]["const"] == pytest.approx(lam0, abs=1e-12)


def test_the_shanken_standard_error_matches_the_simulated_spread_of_the_price_of_risk():
    rng = np.random.default_rng(10)
    T, N, K = 240, 25, 1
    mu, vol, lam = [0.005], [0.02], 0.012
    betas = np.linspace(0.5, 1.5, N)[:, None]
    alpha = betas[:, 0] * (lam - mu[0])
    estimates, shanken, plain = [], [], []
    for _ in range(600):
        excess, factors, _ = simulate(rng, T, N, K, alpha=alpha, mu=mu, vol=vol, betas=betas,
                                      err_scale=0.01)      # about 3% idiosyncratic volatility
        out = tp.two_pass(excess, factors)
        estimates.append(out["lambda"].iloc[1])
        shanken.append(out["se_shanken"].iloc[1])
        plain.append(out["se_ols"].iloc[1])
    spread = np.std(estimates, ddof=1)
    # Estimated betas pull lambda a little toward zero in finite samples (errors in variables),
    # so the mean is close to the truth but not exactly on it. The standard error is the point.
    assert np.mean(estimates) == pytest.approx(lam, rel=0.15)
    assert np.mean(shanken) == pytest.approx(spread, rel=0.15)
    assert np.mean(plain) < np.mean(shanken)           # ignoring the estimated betas understates


def test_two_pass_reports_t_statistics_that_are_lambda_over_each_standard_error():
    rng = np.random.default_rng(11)
    excess, factors, _ = simulate(rng, T=200, N=10, K=2)
    out = tp.two_pass(excess, factors)
    assert list(out["lambda"].index) == ["const", "F0", "F1"]
    assert (out["t_shanken"] == out["lambda"] / out["se_shanken"]).all()
    assert (out["t_ols"] == out["lambda"] / out["se_ols"]).all()
    assert (out["se_shanken"] >= out["se_ols"] - 1e-15).all()
    assert out["betas"].shape == (10, 2)
