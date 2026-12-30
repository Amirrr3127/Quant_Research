"""Deciles, rank IC, long-short returns, the H6 volatility scaling and the crash-month table.

Spec: docs/specs/signals.md.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from signal_helpers import (
    constant_rate_panel,
    last_per_month,
    monthly_rate_panel,
    uniform_calendar,
)

from quant_research.projects.india_equity_signals import evaluation as ev
from quant_research.projects.india_equity_signals import signals as sig


def month_frame(n_months=3, n_names=150, seed=0, noise=1.0):
    """Signal and forward return per name and month, for testing IC and long-short code."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_months):
        end = pd.Timestamp("2020-01-31") + pd.offsets.MonthEnd(m)
        signal = rng.normal(size=n_names)
        fwd = 0.3 * signal + noise * rng.normal(size=n_names)
        rows.append(pd.DataFrame({"month_end": end, "isin": [f"N{i:03d}" for i in range(n_names)],
                                  "mom_12_1": signal, "rev_1m": signal, "fwd_ret": fwd}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------- deciles

@pytest.mark.parametrize("n", [10, 11, 99, 100, 101, 257])
def test_deciles_have_equal_counts_within_one(n):
    values = pd.Series(np.random.default_rng(n).normal(size=n))
    if n >= 20:
        values.iloc[:5] = np.nan
    out = ev.deciles(values)
    counts = out.value_counts()
    assert set(out.dropna().unique()) <= set(range(1, 11))
    assert counts.max() - counts.min() <= 1
    assert out.isna().sum() == values.isna().sum()


def test_deciles_split_tied_values_into_equal_groups():
    out = ev.deciles(pd.Series([1.0] * 50 + [2.0] * 50))
    assert list(out.value_counts().sort_index()) == [10] * 10


def test_deciles_order_follows_the_values():
    values = pd.Series(np.arange(100.0))
    out = ev.deciles(values)
    assert out.iloc[0] == 1 and out.iloc[-1] == 10
    assert (out.diff().dropna() >= 0).all()


# --------------------------------------------------------------------------- IC

def test_monthly_rank_ic_matches_scipy_spearman_with_the_orientation_sign():
    frame = month_frame()
    out = ev.monthly_rank_ic(frame, "mom_12_1")
    for month, g in frame.groupby("month_end"):
        assert out[month] == pytest.approx(stats.spearmanr(g["mom_12_1"], g["fwd_ret"])[0])
    flipped = ev.monthly_rank_ic(frame, "rev_1m")          # reversal is oriented negative
    assert flipped.to_numpy() == pytest.approx(-out.to_numpy())


def test_sign_can_be_overridden():
    frame = month_frame()
    assert ev.monthly_rank_ic(frame, "rev_1m", sign=1).to_numpy() == pytest.approx(
        ev.monthly_rank_ic(frame, "mom_12_1").to_numpy())


def test_months_with_too_few_valid_names_have_no_ic():
    frame = month_frame(n_months=2, n_names=150)
    first = frame["month_end"].min()
    drop = frame[(frame["month_end"] == first)].index[:60]    # 90 names left in month one
    frame = frame.drop(drop)
    out = ev.monthly_rank_ic(frame, "mom_12_1")
    assert np.isnan(out[first])
    assert out.drop(first).notna().all()
    assert ev.monthly_rank_ic(frame, "mom_12_1", min_names=50).notna().all()


def test_missing_values_are_left_out_of_the_ic():
    frame = month_frame(n_months=1)
    frame.loc[frame.index[:20], "mom_12_1"] = np.nan
    good = frame.dropna(subset=["mom_12_1"])
    expected = stats.spearmanr(good["mom_12_1"], good["fwd_ret"])[0]
    assert ev.monthly_rank_ic(frame, "mom_12_1").iloc[0] == pytest.approx(expected)


# -------------------------------------------------------------------- long-short

def test_long_short_is_top_decile_minus_bottom_decile_of_forward_returns():
    frame = month_frame(n_months=1, n_names=100)
    frame["fwd_ret"] = frame["mom_12_1"]                  # forward return equals the signal
    ordered = frame["mom_12_1"].sort_values()
    expected = ordered.iloc[-10:].mean() - ordered.iloc[:10].mean()
    assert ev.long_short_returns(frame, "mom_12_1").iloc[0] == pytest.approx(expected)


def test_long_short_uses_the_orientation_sign():
    frame = month_frame(n_months=1, n_names=100)
    frame["fwd_ret"] = frame["rev_1m"]
    ordered = frame["rev_1m"].sort_values()
    expected = ordered.iloc[:10].mean() - ordered.iloc[-10:].mean()   # long the lowest values
    assert ev.long_short_returns(frame, "rev_1m").iloc[0] == pytest.approx(expected)


def test_planted_momentum_long_short_equals_a_known_constant():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, _ = constant_rate_panel(rates, n_months=18)
    frame = sig.build_signal_frame(returns, universe)
    out = ev.long_short_returns(frame, "mom_12_1").dropna()
    fwd = (1 + rates) ** 20 - 1
    expected = fwd[-12:].mean() - fwd[:12].mean()
    assert len(out) >= 4
    assert out.to_numpy() == pytest.approx(expected, rel=1e-9)


def test_an_older_signal_predicts_worse_than_a_fresh_one():
    """With persistent monthly rates, last month's reversal signal beats the one from a month earlier."""
    rng = np.random.default_rng(3)
    n_months, n = 36, 120
    z = np.zeros((n_months, n))
    for m in range(1, n_months):
        z[m] = 0.9 * z[m - 1] + rng.normal(0, 0.0008, n)
    returns, universe, _ = monthly_rate_panel(0.0005 + z)
    frame = sig.build_signal_frame(returns, universe).sort_values(["isin", "month_end"])
    frame["rev_old"] = frame.groupby("isin")["rev_1m"].shift(1)
    fresh = ev.monthly_rank_ic(frame, "rev_1m", sign=1).dropna()
    old = ev.monthly_rank_ic(frame, "rev_old", sign=1).dropna()
    assert len(fresh) > 20 and len(old) > 20
    assert fresh.mean() > old.mean() + 0.02


# ----------------------------------------------------------------------- daily LS

def test_daily_long_short_holds_each_months_portfolio_until_the_next_trade_day():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, _ = constant_rate_panel(rates, n_months=17)
    frame = sig.build_signal_frame(returns, universe)
    daily = ev.daily_long_short(returns, frame, "mom_12_1")
    expected = rates[-12:].mean() - rates[:12].mean()
    assert daily.iloc[:261].isna().all()
    assert daily.iloc[261:321].to_numpy() == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------- H6 weights

def test_h6_weight_is_the_volatility_target_over_the_trailing_126_day_volatility():
    calendar = uniform_calendar(12)
    rng = np.random.default_rng(1)
    daily = pd.Series(rng.normal(0.0005, 0.01, len(calendar)), index=calendar)
    decisions = last_per_month(calendar)
    w = ev.vol_scaled_weights(daily, decisions)
    pos = calendar.get_loc(decisions[8])
    sigma = daily.iloc[pos - 125:pos + 1].std()
    assert w[decisions[8]] == pytest.approx(min(0.12 / np.sqrt(252) / sigma, 2.0))


def test_h6_weight_is_capped_at_two():
    calendar = uniform_calendar(12)
    daily = pd.Series(np.random.default_rng(2).normal(0, 1e-5, len(calendar)), index=calendar)
    w = ev.vol_scaled_weights(daily, last_per_month(calendar)).dropna()
    assert len(w) > 0
    assert (w == 2.0).all()


def test_h6_weight_needs_at_least_100_days_of_history():
    calendar = uniform_calendar(12)
    daily = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(calendar)), index=calendar)
    decisions = last_per_month(calendar)
    w = ev.vol_scaled_weights(daily, decisions)
    assert w[decisions[:4]].isna().all()          # rows 19, 39, 59, 79: fewer than 100 days
    assert w[decisions[4:]].notna().all()         # row 99 is the 100th day


def test_h6_weight_ignores_everything_after_the_decision_date():
    calendar = uniform_calendar(12)
    rng = np.random.default_rng(5)
    daily = pd.Series(rng.normal(0, 0.01, len(calendar)), index=calendar)
    decisions = last_per_month(calendar)
    base = ev.vol_scaled_weights(daily, decisions)
    changed = daily.copy()
    changed.loc[changed.index > decisions[8]] = rng.normal(0, 0.5, (changed.index > decisions[8]).sum())
    after = ev.vol_scaled_weights(changed, decisions)
    assert after[decisions[:9]].to_numpy() == pytest.approx(base[decisions[:9]].to_numpy(),
                                                            nan_ok=True)


# ------------------------------------------------------------- market and crashes

def test_monthly_market_return_compounds_the_holding_period_days():
    calendar = uniform_calendar(5)
    market = pd.Series(0.001, index=calendar)
    out = ev.monthly_market_returns(market)
    ends = last_per_month(calendar)
    assert out[ends[1]] == pytest.approx(1.001 ** 20 - 1)
    assert np.isnan(out[ends[-1]])


def crash_inputs():
    ends = pd.date_range("2015-01-31", periods=40, freq=pd.offsets.MonthEnd())
    market = pd.Series(-0.01, index=ends)
    market.iloc[14] = 0.15                      # a sharp rebound after a falling year
    market.iloc[25] = 0.01
    ls = pd.Series(0.01, index=ends)
    ls.iloc[14] = -0.30                         # worst month, on the rebound
    ls.iloc[25] = -0.25                         # second worst, not on a rebound
    ls.iloc[38] = -0.50                         # after the in-sample cutoff
    return ls, market, ends


def test_crash_table_lists_the_worst_in_sample_months_and_flags_sharp_rebounds():
    ls, market, ends = crash_inputs()
    out = ev.crash_months(ls, market, in_sample_end=ends[35], n=2)
    assert list(out["month_end"]) == [ends[14], ends[25]]
    assert list(out.columns) == ["month_end", "ls_return", "market_return",
                                 "market_prior_12m", "sharp_rebound"]
    assert list(out["sharp_rebound"]) == [True, False]
    assert out["market_prior_12m"].iloc[0] == pytest.approx(0.99 ** 12 - 1)


def test_crash_table_never_shows_months_after_the_cutoff():
    ls, market, ends = crash_inputs()
    out = ev.crash_months(ls, market, in_sample_end=ends[35], n=10)
    assert out["month_end"].max() <= ends[35]


# ------------------------------------------------------------------------ Sharpe

def test_sharpe_is_annualised_and_comes_with_a_standard_error():
    r = pd.Series(np.random.default_rng(0).normal(0.01, 0.04, 120))
    out = ev.sharpe_with_se(r)
    monthly = r.mean() / r.std()
    assert out["sharpe"] == pytest.approx(monthly * np.sqrt(12))
    assert out["se"] == pytest.approx(np.sqrt((1 + 0.5 * monthly ** 2) / 120) * np.sqrt(12))
    assert out["n"] == 120


def test_sharpe_ignores_missing_months():
    r = pd.Series([0.01, 0.02, np.nan, -0.01, 0.03, 0.0])
    assert ev.sharpe_with_se(r)["n"] == 5
