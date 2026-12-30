"""Vectorised signals: month-end prices, the market proxy, H1 to H5 and forward returns.

Spec: docs/specs/signals.md. Most tests use a synthetic calendar with exactly 20 market days in
every month (dates 1 to 20), so month lengths do not blur the planted answers.
"""
import numpy as np
import pandas as pd
import pytest
from signal_helpers import (
    constant_rate_panel,
    last_per_month,
    random_panel,
    to_long,
    uniform_calendar,
)

from quant_research.projects.india_equity_signals import signals as sig

SIGNALS = ["mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"]


# ----------------------------------------------------------------- month-ends

def test_month_ends_are_the_last_market_day_of_each_month():
    calendar = pd.bdate_range("2020-01-01", "2020-06-30")
    out = sig.month_ends(calendar)
    assert list(out) == list(last_per_month(calendar))
    assert out[0] == pd.Timestamp("2020-01-31")


def test_month_end_price_falls_back_up_to_five_days_and_no_further():
    calendar = uniform_calendar(3)
    wide = pd.DataFrame(100.0, index=calendar, columns=["A", "B"])
    wide.loc[calendar[19], "A"] = np.nan        # A missed the last day of month one only
    wide.loc[calendar[15:20], "B"] = np.nan     # B missed the last five days of month one
    wide.loc[calendar[14], "B"] = 111.0
    out = sig.month_end_prices(wide)
    first = out.iloc[0]
    assert first["A"] == 100.0                  # one day back
    assert first["B"] == 111.0                  # exactly five days back
    wide.loc[calendar[14], "B"] = np.nan        # now six days back
    assert np.isnan(sig.month_end_prices(wide).iloc[0]["B"])


# ---------------------------------------------------------------------- market

def test_market_return_uses_the_latest_universe_strictly_before_the_day():
    calendar = uniform_calendar(3, days=3)
    ret = pd.DataFrame({"A": np.arange(9) * 0.01 + 0.01, "B": np.arange(9) * 0.02 + 0.02,
                        "C": np.arange(9) * 0.03 + 0.03}, index=calendar)
    ends = last_per_month(calendar)
    universe = pd.DataFrame({
        "month_end": [ends[0], ends[0], ends[1], ends[1]],
        "isin": ["A", "B", "A", "C"],
        "avg_traded_value": [3.0, 1.0, 1.0, 1.0],
    })
    m = sig.market_returns(ret, universe, min_names=1)
    first_universe = (3 * ret["A"] + 1 * ret["B"]) / 4
    second_universe = (ret["A"] + ret["C"]) / 2
    assert m.iloc[0] == pytest.approx(first_universe.iloc[0])    # before the first month-end
    assert m.iloc[2] == pytest.approx(first_universe.iloc[2])    # the first month-end itself
    assert m.iloc[3] == pytest.approx(first_universe.iloc[3])    # month two, universe one
    assert m.iloc[5] == pytest.approx(first_universe.iloc[5])    # month two's end still uses one
    assert m.iloc[6] == pytest.approx(second_universe.iloc[6])   # month three uses universe two


def test_market_return_drops_missing_names_and_needs_enough_of_them():
    calendar = uniform_calendar(2, days=3)
    ret = pd.DataFrame({"A": 0.01, "B": 0.03}, index=calendar)
    ret.loc[calendar[4], "B"] = np.nan
    ends = last_per_month(calendar)
    universe = pd.DataFrame({"month_end": [ends[0]] * 2, "isin": ["A", "B"],
                             "avg_traded_value": [1.0, 1.0]})
    assert sig.market_returns(ret, universe, min_names=1).iloc[4] == pytest.approx(0.01)
    assert np.isnan(sig.market_returns(ret, universe, min_names=2).iloc[4])
    assert sig.market_returns(ret, universe, min_names=2).iloc[3] == pytest.approx(0.02)


# --------------------------------------------------------------- planted checks

def test_momentum_skips_the_most_recent_month_and_reversal_does_not():
    rates = [0.001, 0.001, 0.002, 0.003] * 30
    returns, universe, ret = constant_rate_panel(rates, n_months=16)
    calendar = ret.index
    jump_day = calendar[14 * 20 + 10]            # inside month index 14
    returns.loc[(returns["isin"] == "S000") & (returns["date"] >= jump_day), "adj_close"] *= 1.5
    frame = sig.build_signal_frame(returns, universe)
    month = last_per_month(calendar)[14]
    row = frame[frame["month_end"] == month].set_index("isin")
    # S000 and S001 have the same rate. The jump in the latest month must not touch momentum.
    assert row.loc["S000", "mom_12_1"] == pytest.approx(row.loc["S001", "mom_12_1"], abs=1e-12)
    assert (1 + row.loc["S000", "rev_1m"]) / (1 + row.loc["S001", "rev_1m"]) == pytest.approx(1.5)


def test_momentum_is_eleven_months_ending_one_month_before_the_decision():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, ret = constant_rate_panel(rates, n_months=16)
    frame = sig.build_signal_frame(returns, universe)
    month = last_per_month(ret.index)[14]
    row = frame[frame["month_end"] == month].set_index("isin")
    expected = (1 + rates) ** (11 * 20) - 1      # 11 months of 20 days
    assert row["mom_12_1"].to_numpy() == pytest.approx(expected, rel=1e-9)


def test_reversal_is_the_return_of_the_latest_month():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, ret = constant_rate_panel(rates, n_months=6)
    frame = sig.build_signal_frame(returns, universe)
    month = last_per_month(ret.index)[3]
    row = frame[frame["month_end"] == month].set_index("isin")
    assert row["rev_1m"].to_numpy() == pytest.approx((1 + rates) ** 20 - 1, rel=1e-9)


def test_momentum_needs_twelve_months_of_history():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, ret = constant_rate_panel(rates, n_months=16)
    frame = sig.build_signal_frame(returns, universe)
    ends = last_per_month(ret.index)
    early = frame[frame["month_end"] == ends[11]]
    late = frame[frame["month_end"] == ends[12]]
    assert early["mom_12_1"].isna().all()
    assert late["mom_12_1"].notna().all()


def test_only_names_in_the_universe_get_a_signal():
    returns, universe, ret = random_panel()
    universe = universe[~((universe["isin"] == "R03")
                          & (universe["month_end"] < last_per_month(ret.index)[9]))]
    frame = sig.build_signal_frame(returns, universe, min_market_names=2)
    assert set(map(tuple, frame[["month_end", "isin"]].to_numpy())) \
        == set(map(tuple, universe[["month_end", "isin"]].to_numpy()))


def test_decisions_after_the_last_decision_date_are_dropped():
    returns, universe, ret = random_panel()
    cut = last_per_month(ret.index)[10]
    frame = sig.build_signal_frame(returns, universe, last_decision=cut, min_market_names=2)
    assert frame["month_end"].max() == cut


# ------------------------------------------------------------ loop oracle

def oracle(ret, adj, universe, window=60, min_obs=50, min_names=2):
    """The signals recomputed with plain loops, straight from the definitions in the spec."""
    calendar = ret.index
    ends = last_per_month(calendar)
    pos_of = {d: calendar.get_loc(d) for d in ends}
    members = {m: g.set_index("isin")["avg_traded_value"] for m, g in universe.groupby("month_end")}
    order = sorted(members)
    mkt = pd.Series(np.nan, index=calendar)
    for t in calendar:
        prior = [m for m in order if m < t]
        w = members[prior[-1] if prior else order[0]]
        num = den = 0.0
        n = 0
        for isin, weight in w.items():
            r = ret.at[t, isin]
            if not np.isnan(r):
                num += weight * r
                den += weight
                n += 1
        mkt[t] = num / den if n >= min_names and den > 0 else np.nan

    def price(isin, pos):
        for back in range(6):
            if pos - back >= 0 and not np.isnan(adj.iloc[pos - back][isin]):
                return adj.iloc[pos - back][isin]
        return np.nan

    rows = []
    for k, d in enumerate(ends):
        pos = pos_of[d]
        for isin in members[d].index:
            p_now = price(isin, pos)
            p_prev = price(isin, pos_of[ends[k - 1]]) if k >= 1 else np.nan
            p_back = price(isin, pos_of[ends[k - 12]]) if k >= 12 else np.nan
            mom = p_prev / p_back - 1 if k >= 12 else np.nan
            rev = p_now / p_prev - 1 if k >= 1 else np.nan
            lo = max(0, pos - window + 1)
            y = ret[isin].iloc[lo:pos + 1].to_numpy()
            x = mkt.iloc[lo:pos + 1].to_numpy()
            vals = y[~np.isnan(y)]
            vol = np.std(vals, ddof=1) if len(vals) >= min_obs else np.nan
            joint = ~np.isnan(y) & ~np.isnan(x)
            if joint.sum() >= min_obs:
                slope, intercept = np.polyfit(x[joint], y[joint], 1)
                resid = y[joint] - (intercept + slope * x[joint])
                beta = 2 / 3 * slope + 1 / 3
                ivol = np.std(resid, ddof=2)
            else:
                beta = ivol = np.nan
            rows.append((d, isin, mom, rev, vol, beta, ivol))
    return pd.DataFrame(rows, columns=["month_end", "isin", *SIGNALS])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vectorised_signals_match_the_loop_oracle(seed):
    returns, universe, ret = random_panel(seed=seed)
    adj = returns.pivot(index="date", columns="isin", values="adj_close").reindex(ret.index)
    expected = oracle(ret, adj, universe)
    got = sig.build_signal_frame(returns, universe, min_market_names=2)
    merged = expected.merge(got, on=["month_end", "isin"], suffixes=("_o", ""))
    assert len(merged) == len(expected)
    for name in SIGNALS:
        both_nan = merged[f"{name}_o"].isna() & merged[name].isna()
        close = np.isclose(merged[f"{name}_o"], merged[name], rtol=1e-7, atol=1e-9)
        assert (both_nan | close).all(), name
    assert merged["vol_60d"].notna().any() and merged["beta_60d"].notna().any()
    assert merged["mom_12_1"].notna().any()


def test_a_window_with_too_few_returns_gives_no_volatility_or_beta():
    _, universe, ret = random_panel(seed=4, missing=0.0)
    d = last_per_month(ret.index)[5]
    pos = ret.index.get_loc(d)
    ret2 = ret.copy()
    ret2.iloc[pos - 20:pos + 1, 0] = np.nan       # 21 of the last 60 returns missing for R00
    ret2.iloc[pos - 5:pos + 1, 1] = np.nan        # only 6 missing for R01
    frame = sig.build_signal_frame(to_long(ret2), universe, min_market_names=2)
    row = frame[frame["month_end"] == d].set_index("isin")
    assert row.loc["R00", ["vol_60d", "beta_60d", "ivol_60d"]].isna().all()
    assert row.loc["R01", ["vol_60d", "beta_60d", "ivol_60d"]].notna().all()


# ------------------------------------------------------------- no lookahead

def test_changing_data_after_a_decision_date_does_not_change_its_signals():
    returns, universe, ret = random_panel(seed=7, n_months=16)
    cut = last_per_month(ret.index)[13]
    before = sig.build_signal_frame(returns, universe, min_market_names=2)
    rng = np.random.default_rng(99)
    changed = returns.copy()
    later = changed["date"] > cut
    changed.loc[later, "ret"] = rng.normal(0, 0.05, later.sum())
    changed.loc[later, "adj_close"] = rng.uniform(1, 500, later.sum())
    after = sig.build_signal_frame(changed, universe, min_market_names=2)
    a = before[before["month_end"] <= cut].set_index(["month_end", "isin"])[SIGNALS].sort_index()
    b = after[after["month_end"] <= cut].set_index(["month_end", "isin"])[SIGNALS].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_truncating_the_data_at_a_month_end_leaves_earlier_signals_unchanged():
    returns, universe, ret = random_panel(seed=8, n_months=16)
    cut = last_per_month(ret.index)[12]
    full = sig.build_signal_frame(returns, universe, min_market_names=2)
    short = sig.build_signal_frame(returns[returns["date"] <= cut],
                                   universe[universe["month_end"] <= cut], min_market_names=2)
    a = full[full["month_end"] <= cut].set_index(["month_end", "isin"])[SIGNALS].sort_index()
    b = short.set_index(["month_end", "isin"])[SIGNALS].sort_index()
    pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------ forward returns

def test_forward_return_runs_from_the_next_close_to_the_next_months_next_close():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, ret = constant_rate_panel(rates, n_months=6)
    frame = sig.build_signal_frame(returns, universe)
    ends = last_per_month(ret.index)
    row = frame[frame["month_end"] == ends[2]].set_index("isin")
    assert row["fwd_ret"].to_numpy() == pytest.approx((1 + rates) ** 20 - 1, rel=1e-9)


def test_the_last_decision_has_no_forward_return():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, ret = constant_rate_panel(rates, n_months=6)
    frame = sig.build_signal_frame(returns, universe)
    last = frame[frame["month_end"] == last_per_month(ret.index)[-1]]
    assert last["fwd_ret"].isna().all()


def test_a_name_that_did_not_trade_on_the_trade_day_has_no_forward_return():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, ret = constant_rate_panel(rates, n_months=6)
    trade_day = ret.index[3 * 20]                      # first day after month index 2
    returns = returns[~((returns["isin"] == "S005") & (returns["date"] == trade_day))]
    frame = sig.build_signal_frame(returns, universe)
    row = frame[frame["month_end"] == last_per_month(ret.index)[2]].set_index("isin")
    assert np.isnan(row.loc["S005", "fwd_ret"])
    assert row.drop("S005")["fwd_ret"].notna().all()


def test_orientation_follows_the_hypothesis_log():
    assert sig.ORIENTATION == {"mom_12_1": 1, "rev_1m": -1, "vol_60d": -1,
                               "beta_60d": -1, "ivol_60d": -1}
