"""Portfolio construction: signal combination, risk model, costs, optimiser, trading rule.

Spec: docs/specs/portfolio.md. Needs cvxpy, so these tests skip where it is not installed.
"""
import itertools
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

cp = pytest.importorskip("cvxpy")

from quant_research.projects.india_equity_signals import portfolio as pm

TOL = 1e-6
SIGNALS = ["mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"]


def make_month(rng, date, names, vol_idio=0.03):
    n = len(names)
    a = rng.normal(size=(n, n)) * 0.01
    return pm.MonthData(
        date=pd.Timestamp(date), names=pd.Index(names),
        alpha=rng.normal(0.0, 0.004, n), cov=a @ a.T + np.diag(np.full(n, vol_idio ** 2)),
        beta=rng.normal(1.0, 0.3, n), sector=np.array([f"S{i % 4}" for i in range(n)]),
        sigma=np.full(n, 0.02), adv=np.full(n, 5e8), fwd=rng.normal(0.005, 0.08, n))


def make_months(n_months=6, n_names=40, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"N{i:03d}" for i in range(n_names)]
    return [make_month(rng, pd.Timestamp("2020-01-31") + pd.offsets.MonthEnd(m), names)
            for m in range(n_months)]


# ------------------------------------------------------------------- cost model

def test_trade_cost_matches_a_hand_calculation():
    dw = np.array([0.01, -0.02])
    sigma, adv = np.array([0.02, 0.03]), np.array([1e8, 4e8])
    spread, y, capital = 10.0, 1.0, 1e9
    linear = (spread / 1e4 / 2) * np.abs(dw).sum()
    impact = (y * sigma * np.sqrt(capital / adv) * np.abs(dw) ** 1.5).sum()
    assert pm.trade_cost(dw, sigma, adv) == pytest.approx(linear + impact)
    assert pm.trade_cost(dw, sigma, adv) == pytest.approx(2.1241e-4, rel=1e-3)


def test_cost_is_zero_for_no_trade_and_for_a_zero_multiplier():
    dw, sigma, adv = np.array([0.01, -0.02]), np.full(2, 0.02), np.full(2, 1e8)
    assert pm.trade_cost(np.zeros(2), sigma, adv) == 0.0
    assert pm.trade_cost(dw, sigma, adv, multiplier=0.0) == 0.0


def test_impact_grows_with_the_one_and_a_half_power_of_the_trade():
    sigma, adv = np.array([0.02]), np.array([1e8])
    base = pm.trade_cost(np.array([0.01]), sigma, adv, spread_bps=0.0)
    double = pm.trade_cost(np.array([0.02]), sigma, adv, spread_bps=0.0)
    assert double / base == pytest.approx(2 ** 1.5)


def test_cost_scales_with_the_multiplier():
    dw, sigma, adv = np.array([0.01, -0.02]), np.full(2, 0.02), np.full(2, 1e8)
    assert pm.trade_cost(dw, sigma, adv, multiplier=2.0) == pytest.approx(
        2 * pm.trade_cost(dw, sigma, adv))


def test_cost_is_convex_so_the_optimiser_can_use_it():
    rng = np.random.default_rng(1)
    sigma, adv = np.full(5, 0.02), np.full(5, 2e8)
    for _ in range(20):
        a, b = rng.normal(0, 0.02, 5), rng.normal(0, 0.02, 5)
        mid = pm.trade_cost(0.5 * (a + b), sigma, adv)
        assert mid <= 0.5 * (pm.trade_cost(a, sigma, adv) + pm.trade_cost(b, sigma, adv)) + 1e-15


def test_the_cvxpy_cost_expression_equals_the_numeric_cost():
    rng = np.random.default_rng(2)
    dw, sigma, adv = rng.normal(0, 0.02, 6), np.full(6, 0.02), rng.uniform(1e8, 5e8, 6)
    expr = pm.cost_expression(cp.Constant(dw), sigma, adv, spread_bps=7.0, impact=1.3)
    assert float(expr.value) == pytest.approx(
        pm.trade_cost(dw, sigma, adv, spread_bps=7.0, impact=1.3))


# ------------------------------------------------------------------ risk model

def test_ledoit_wolf_is_a_valid_covariance_with_an_intensity_between_zero_and_one():
    x = np.random.default_rng(3).normal(size=(100, 20))
    cov, delta = pm.ledoit_wolf(x)
    assert 0.0 <= delta <= 1.0
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_ledoit_wolf_shrinks_the_sample_covariance_toward_a_scaled_identity():
    x = np.random.default_rng(4).normal(size=(80, 15))
    cov, delta = pm.ledoit_wolf(x)
    centred = x - x.mean(axis=0)
    sample = centred.T @ centred / len(x)
    target = np.trace(sample) / 15 * np.eye(15)
    assert cov == pytest.approx((1 - delta) * sample + delta * target)


def test_ledoit_wolf_intensity_matches_the_published_formula():
    x = np.random.default_rng(5).normal(size=(60, 10)) * np.linspace(0.5, 2.0, 10)
    t, p = x.shape
    centred = x - x.mean(axis=0)
    sample = centred.T @ centred / t
    m = np.trace(sample) / p
    d2 = ((sample - m * np.eye(p)) ** 2).sum() / p
    b2 = sum(((np.outer(r, r) - sample) ** 2).sum() for r in centred) / (t ** 2 * p)
    assert pm.ledoit_wolf(x)[1] == pytest.approx(min(b2, d2) / d2)


def test_ledoit_wolf_is_nearly_the_sample_covariance_with_lots_of_data_and_stays_invertible_with_little():
    rng = np.random.default_rng(6)
    # unequal variances, so the identity target is not the truth and shrinkage has a cost
    _, many = pm.ledoit_wolf(rng.normal(size=(5000, 5)) * np.linspace(0.5, 3.0, 5))
    cov, few = pm.ledoit_wolf(rng.normal(size=(30, 60)) * np.linspace(0.5, 3.0, 60))
    assert many < 0.05
    assert few > many
    assert np.linalg.eigvalsh(cov).min() > 0


# ------------------------------------------------------------ signal combination

def test_scores_are_oriented_rank_normal_and_missing_stays_missing():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"month_end": pd.Timestamp("2020-01-31"),
                          "isin": [f"N{i}" for i in range(200)]})
    for name in SIGNALS:
        frame[f"{name}_n"] = rng.normal(size=200)
    frame.loc[3, "mom_12_1_n"] = np.nan
    out = pm.signal_scores(frame)
    assert list(out.columns) == SIGNALS
    assert np.isnan(out.loc[3, "mom_12_1"]) and out.drop(index=3).notna().all().all()
    assert out["mom_12_1"].mean() == pytest.approx(0.0, abs=1e-9)
    # reversal is oriented negative: the highest raw value gets the lowest score
    assert out["rev_1m"].idxmax() == frame["rev_1m_n"].idxmin()
    assert out["mom_12_1"].idxmax() == frame["mom_12_1_n"].idxmax()


def test_rank_normal_matches_the_inverse_normal_of_the_mid_rank():
    values = pd.Series([3.0, 1.0, 2.0, np.nan, 5.0])
    out = pm.rank_normal(values)
    expected = stats.norm.ppf((pd.Series([3, 1, 2, 4], index=[0, 1, 2, 4]) - 0.5) / 4)
    assert out.dropna().to_numpy() == pytest.approx(np.asarray(expected))
    assert np.isnan(out[3])


def test_known_ic_at_a_decision_uses_only_decisions_two_or_more_months_back():
    ic = pd.DataFrame({"a": np.arange(40, dtype=float)})
    out = pm.expanding_ic_mean(ic, lag=2, min_months=24)
    assert out["a"].iloc[:25].isna().all()                    # 24 known months need row 25
    assert out["a"].iloc[25] == pytest.approx(np.mean(np.arange(24)))   # rows 0 to 23 only
    changed = ic.copy()
    changed.iloc[24:] = 1e6                                   # rows 24 and later, not yet known
    assert pm.expanding_ic_mean(changed)["a"].iloc[25] == pytest.approx(out["a"].iloc[25])


def test_known_ic_does_not_move_when_future_values_change():
    rng = np.random.default_rng(8)
    ic = pd.DataFrame(rng.normal(0.03, 0.1, (60, 3)), columns=list("abc"))
    base = pm.expanding_ic_mean(ic)
    changed = ic.copy()
    changed.iloc[40:] = rng.normal(5, 1, (20, 3))
    after = pm.expanding_ic_mean(changed)
    pd.testing.assert_frame_equal(base.iloc[:42], after.iloc[:42])


def test_ic_weights_floor_at_zero_and_sum_to_one():
    w = pm.combination_weights(pd.Series({"a": 0.04, "b": -0.02, "c": 0.01, "d": 0.0, "e": 0.05}))
    assert w["b"] == 0.0 and w["d"] == 0.0
    assert w.sum() == pytest.approx(1.0)
    assert w["a"] / w["c"] == pytest.approx(4.0)


def test_ic_weights_are_all_zero_when_no_signal_has_a_positive_ic():
    w = pm.combination_weights(pd.Series({"a": -0.01, "b": 0.0, "c": -0.03}))
    assert (w == 0).all()


def test_ic_weights_are_missing_until_every_ic_is_known():
    w = pm.combination_weights(pd.Series({"a": 0.04, "b": np.nan}))
    assert w.isna().all()


def test_combined_score_is_the_weighted_sum_and_missing_if_any_score_is_missing():
    scores = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [3.0, -1.0, 2.0]})
    out = pm.combine(scores, pd.Series({"a": 0.25, "b": 0.75}))
    assert out.iloc[0] == pytest.approx(0.25 * 1 + 0.75 * 3)
    assert out.iloc[1] == pytest.approx(0.25 * 2 - 0.75)
    assert np.isnan(out.iloc[2])
    equal = pm.combine(scores, pd.Series({"a": 0.5, "b": 0.5}))
    assert equal.iloc[0] == pytest.approx(2.0)


def test_ic_scale_is_the_lagged_expanding_mean_with_a_floor():
    ic = pd.Series(np.full(40, 0.03))
    out = pm.ic_scale(ic, lag=2, min_months=24, floor=0.005)
    assert out.iloc[:25].isna().all() and out.iloc[25] == pytest.approx(0.03)
    assert pm.ic_scale(pd.Series(np.full(40, -0.02))).iloc[30] == pytest.approx(0.005)


# ------------------------------------------------------- optimiser constraints

def assert_feasible(report):
    for name, violation in report.items():
        assert violation <= TOL, (name, violation)


def test_the_one_period_optimiser_respects_every_constraint():
    month = make_months(1)[0]
    limits = pm.Limits()
    w, status = pm.solve_one_period(month, np.zeros(40), limits, first=True)
    assert status == "optimal"
    assert_feasible(pm.check_constraints(w, month, np.zeros(40), limits, check_turnover=False))
    assert np.abs(w).max() > 0.001               # it actually takes positions


def test_the_turnover_limit_holds_after_the_first_rebalance():
    months = make_months(3)
    limits = pm.Limits()
    w1, _ = pm.solve_one_period(months[0], np.zeros(40), limits, first=True)
    w2, status = pm.solve_one_period(months[1], w1, limits)
    assert status == "optimal"
    assert np.abs(w2 - w1).sum() <= limits.turnover + TOL
    assert_feasible(pm.check_constraints(w2, months[1], w1, limits))


def test_the_aim_portfolio_respects_every_constraint_except_turnover():
    month = make_months(1)[0]
    w = pm.solve_aim(month, pm.Limits())
    assert_feasible(pm.check_constraints(w, month, np.zeros(40), pm.Limits(),
                                         check_turnover=False))


def test_the_aim_portfolio_earns_at_least_the_one_period_portfolio_before_costs():
    month = make_months(1)[0]
    limits = pm.Limits()
    aim = pm.solve_aim(month, limits)
    one, _ = pm.solve_one_period(month, np.zeros(40), limits, first=True)
    assert month.alpha @ aim >= month.alpha @ one - 1e-9


def test_the_aim_is_long_the_high_alpha_names_and_short_the_low_ones():
    month = make_months(1)[0]
    w = pm.solve_aim(month, pm.Limits())
    order = np.argsort(month.alpha)
    assert w[order[-5:]].sum() > 0 > w[order[:5]].sum()


def test_constraint_checker_reports_violations_it_is_given():
    month = make_months(1)[0]
    bad = np.full(40, 0.06)                      # net long, above the cap, gross 2.4
    report = pm.check_constraints(bad, month, np.zeros(40), pm.Limits())
    assert report["dollar_neutral"] > 1 and report["position_cap"] > 0.02
    assert report["gross"] > 0.3


# ------------------------------------------------------------- trading rule

def test_with_zero_cost_the_trading_rule_equals_the_aim_portfolio():
    month = make_months(1)[0]
    limits = pm.Limits()
    w0 = pm.solve_aim(make_months(1, seed=5)[0], limits)      # some other starting portfolio
    w = pm.trade_partway(month, w0, limits, multiplier=0.0)
    assert w == pytest.approx(pm.solve_aim(month, limits), abs=1e-5)


def test_the_trading_rate_is_one_over_one_plus_the_cost_multiplier():
    assert pm.trading_rate(0.0) == 1.0
    assert pm.trading_rate(1.0) == 0.5
    assert pm.trading_rate(3.0) == 0.25


def test_the_trading_rule_moves_partway_and_stays_feasible():
    month = make_months(1)[0]
    limits = pm.Limits()
    opposite = replace(month, alpha=-month.alpha)      # same constraints, opposite view
    w0 = pm.solve_aim(opposite, limits)
    aim = pm.solve_aim(month, limits)
    w = pm.trade_partway(month, w0, limits, multiplier=1.0)
    assert w == pytest.approx(w0 + 0.5 * (aim - w0), abs=1e-5)
    assert_feasible(pm.check_constraints(w, month, w0, limits, check_turnover=False))


def test_a_name_that_leaves_the_universe_is_closed_and_the_result_is_projected_back():
    months = make_months(2)
    limits = pm.Limits()
    w0 = pm.solve_aim(months[0], limits)
    keep = np.arange(1, 40)                       # name 0 is no longer tradable next month
    rng = np.random.default_rng(9)
    nxt = make_month(rng, months[1].date, list(months[1].names[keep]))
    w0_kept = w0[keep]                            # name 0 is closed: the rest is no longer neutral
    w = pm.trade_partway(nxt, w0_kept, limits, multiplier=1.0)
    assert_feasible(pm.check_constraints(w, nxt, w0_kept, limits, check_turnover=False))


# ------------------------------------------------------------- infeasibility

def test_an_infeasible_turnover_limit_is_relaxed_and_flagged():
    months = make_months(2)
    limits = pm.Limits(turnover=0.0)              # no trading allowed
    start = np.full(40, 0.001)                    # not dollar neutral, so zero trading is infeasible
    w, status = pm.solve_one_period(months[1], start, limits)
    assert status == "relaxed_turnover"
    assert_feasible(pm.check_constraints(w, months[1], start, limits, check_turnover=False))


def test_a_problem_that_cannot_be_solved_at_all_falls_back_to_no_trade():
    months = make_months(2)
    limits = pm.Limits(beta=-1.0)                 # an impossible bound
    previous = np.linspace(-0.01, 0.01, 40)
    w, status = pm.solve_one_period(months[1], previous, limits)
    assert status == "no_trade"
    assert w == pytest.approx(previous)           # the previous weights are carried over


# ---------------------------------------------------------------- backtest

def test_every_constraint_holds_on_every_date_of_a_run_for_both_methods():
    months = make_months(6)
    for method in ("optimiser", "rule"):
        result = pm.run_backtest(months, method)
        assert (result.table["max_violation"] <= TOL).all(), method
        assert set(result.table["status"]) <= {"optimal", "relaxed_turnover", "no_trade"}


def test_net_return_is_gross_return_minus_cost_each_month():
    result = pm.run_backtest(make_months(6), "optimiser")
    t = result.table
    assert np.allclose(t["net"], t["gross"] - t["cost"], atol=1e-15, rtol=0)
    assert (t["cost"] > 0).all()


def test_gross_return_is_the_weights_times_the_forward_returns():
    months = make_months(4)
    result = pm.run_backtest(months, "rule")
    for month, w in zip(months, result.weights):
        assert result.table.loc[month.date, "gross"] == pytest.approx(
            float(w.reindex(month.names).to_numpy() @ month.fwd))


def test_with_zero_cost_the_net_return_equals_the_gross_return_exactly():
    for method in ("optimiser", "rule"):
        result = pm.run_backtest(make_months(5), method, multiplier=0.0)
        assert (result.table["cost"] == 0.0).all()
        assert (result.table["net"] == result.table["gross"]).all()


def test_turnover_falls_as_the_cost_level_rises():
    months = make_months(6)
    rule = [pm.run_backtest(months, "rule", multiplier=m).table["turnover"].mean()
            for m in (0.0, 0.5, 1.0, 2.0)]
    assert all(a > b for a, b in itertools.pairwise(rule))
    opt = [pm.run_backtest(months, "optimiser", multiplier=m).table["turnover"].mean()
           for m in (0.0, 1.0, 10.0)]
    assert opt[0] >= opt[1] >= opt[2] - 1e-9 and opt[0] > opt[2]


def test_the_first_rebalance_is_exempt_from_the_turnover_limit_and_later_ones_are_not():
    limits = pm.Limits(turnover=0.6)                               # at most 30% one-way
    result = pm.run_backtest(make_months(5, n_names=120), "optimiser", limits=limits)
    table = result.table
    assert table["turnover"].iloc[0] > limits.turnover / 2         # built from nothing
    later = table.iloc[1:]
    solved = later[later["status"] == "optimal"]
    assert len(solved) > 0
    assert (solved["turnover"] <= limits.turnover / 2 + TOL).all()


def test_forced_exits_are_charged_and_counted_as_trades():
    rng = np.random.default_rng(10)
    names = [f"N{i:03d}" for i in range(40)]
    first = make_month(rng, "2020-01-31", names)
    second = make_month(rng, "2020-02-29", names[5:] + ["NEW000", "NEW001", "NEW002", "NEW003",
                                                        "NEW004"])
    result = pm.run_backtest([first, second], "rule")
    held_first = result.weights[0]
    exits = held_first.reindex(names[:5]).abs().sum()
    assert exits > 0
    assert result.table["turnover"].iloc[1] >= 0.5 * exits - TOL


def test_a_run_can_be_repeated_with_the_same_answer():
    months = make_months(4)
    a = pm.run_backtest(months, "optimiser").table
    b = pm.run_backtest(months, "optimiser").table
    pd.testing.assert_frame_equal(a, b)


# -------------------------------------------------------------------- reporting

def test_repricing_fixed_weights_under_a_cost_grid_changes_only_the_cost():
    months = make_months(5)
    result = pm.run_backtest(months, "rule")
    grid = pm.reprice(result, months, spread_bps_grid=(5, 10, 20), impact_grid=(0.5, 1.0, 1.5))
    assert len(grid) == 9
    assert {"spread_bps", "impact", "net_sharpe", "net_se", "mean_cost_bps"} <= set(grid.columns)
    base = grid[(grid["spread_bps"] == 10) & (grid["impact"] == 1.0)].iloc[0]
    assert base["mean_cost_bps"] == pytest.approx(result.table["cost"].mean() * 1e4)
    worse = grid[(grid["spread_bps"] == 20) & (grid["impact"] == 1.5)].iloc[0]
    best = grid[(grid["spread_bps"] == 5) & (grid["impact"] == 0.5)].iloc[0]
    assert worse["mean_cost_bps"] > base["mean_cost_bps"] > best["mean_cost_bps"]


# ------------------------------------------------------ trading rate override

def test_the_rate_override_sets_the_blend_fraction_directly():
    month = make_months(1)[0]
    limits = pm.Limits()
    opposite = replace(month, alpha=-month.alpha)
    w0 = pm.solve_aim(opposite, limits)
    aim = pm.solve_aim(month, limits)
    w = pm.trade_partway(month, w0, limits, multiplier=1.0, rate=0.25)
    assert w == pytest.approx(w0 + 0.25 * (aim - w0), abs=1e-5)


def test_the_rate_is_independent_of_the_cost_charged():
    months = make_months(5)
    by_rate = pm.run_backtest(months, "rule", rate=0.25)               # costs at baseline
    by_multiplier = pm.run_backtest(months, "rule", multiplier=3.0)    # rate 1/(1+3), costs times 3
    for a, b in zip(by_rate.weights, by_multiplier.weights):
        assert a.to_numpy() == pytest.approx(b.to_numpy(), abs=1e-5)
    assert by_multiplier.table["cost"].to_numpy() == pytest.approx(
        3.0 * by_rate.table["cost"].to_numpy(), rel=1e-4)


def test_a_rate_only_makes_sense_for_the_trading_rule():
    with pytest.raises(ValueError):
        pm.run_backtest(make_months(2), "optimiser", rate=0.25)
