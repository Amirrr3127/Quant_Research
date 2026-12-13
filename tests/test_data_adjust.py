import numpy as np
import pandas as pd
import pytest

adjust = pytest.importorskip("quant_research.common.preprocessing")
actions_mod = pytest.importorskip("quant_research.common.corporate_actions")

TOL = 1e-12


def synthetic_event_series(n_days=300, split_at=100, split_ratio=2.0, bonus_at=200,
                           bonus=1, held=2, seed=1):
    """Raw prices of a stock whose economic value follows known returns.

    value is the worth of one original share including everything issued later. Raw price is
    value divided by the shares outstanding per original share, which jump on each event.
    """
    rng = np.random.default_rng(seed)
    true_ret = np.clip(rng.normal(0.0005, 0.015, n_days), -0.05, 0.05)
    true_ret[0] = np.nan
    value = 100.0 * np.cumprod(1.0 + np.nan_to_num(true_ret))
    shares = np.ones(n_days)
    shares[split_at:] *= split_ratio
    shares[bonus_at:] *= (held + bonus) / held
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    panel = pd.DataFrame({
        "date": dates, "isin": "AAA", "symbol": "SYMAAA", "series": "EQ",
        "close": value / shares, "volume": 1e5 * shares,
    })
    actions = pd.DataFrame({
        "isin": ["AAA", "AAA"],
        "ex_date": [dates[split_at], dates[bonus_at]],
        "factor": [actions_mod.split_factor(split_ratio),
                   actions_mod.bonus_factor(bonus, held)],
    })
    return panel, actions, pd.Series(true_ret, index=dates)


def test_split_factor_two_for_one_halves_old_prices():
    assert actions_mod.split_factor(2) == pytest.approx(0.5)


def test_bonus_factor_one_for_two():
    assert actions_mod.bonus_factor(bonus=1, held=2) == pytest.approx(2 / 3)


def test_unadjusted_split_shows_as_a_false_loss():
    panel, _, _ = synthetic_event_series()
    ex_row = panel.iloc[100]
    prev_row = panel.iloc[99]
    assert ex_row["close"] / prev_row["close"] - 1 < -0.4


def test_split_and_bonus_leave_every_daily_return_unchanged():
    panel, actions, true_ret = synthetic_event_series()
    result = adjust.adjusted_returns(panel, actions).set_index("date")["ret"]
    pd.testing.assert_series_equal(
        result.iloc[1:], true_ret.iloc[1:], check_names=False, check_freq=False,
        atol=TOL, rtol=0,
    )


def test_total_return_over_the_window_is_unchanged_by_events():
    panel, actions, true_ret = synthetic_event_series()
    result = adjust.adjusted_returns(panel, actions)["ret"].dropna()
    assert (1 + result).prod() == pytest.approx((1 + true_ret.dropna()).prod(), abs=1e-9)


def test_without_actions_the_ex_date_returns_are_wrong():
    panel, _, true_ret = synthetic_event_series()
    empty = pd.DataFrame({
        "isin": pd.Series(dtype=str),
        "ex_date": pd.Series(dtype="datetime64[ns]"),
        "factor": pd.Series(dtype=float),
    })
    result = adjust.adjusted_returns(panel, empty).set_index("date")["ret"]
    assert abs(result.iloc[100] - true_ret.iloc[100]) > 0.3


def test_event_on_one_name_does_not_change_another_names_returns(panel_factory):
    other = panel_factory(isins=("BBB",), n_days=300)
    panel, actions, _ = synthetic_event_series()
    both = pd.concat([panel, other], ignore_index=True)
    alone = adjust.adjusted_returns(other, actions)
    together = adjust.adjusted_returns(both, actions)
    together_b = together[together["isin"] == "BBB"].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone.reset_index(drop=True), together_b)


def test_adjusted_close_uses_only_events_already_passed():
    panel, actions, _ = synthetic_event_series()
    before = adjust.adjusted_close(panel, actions, as_of=panel["date"].iloc[50])
    after = adjust.adjusted_close(panel, actions, as_of=panel["date"].iloc[150])
    raw = panel.set_index("date")["close"]
    day_20 = panel["date"].iloc[20]
    assert before.set_index("date").loc[day_20, "close"] == pytest.approx(raw[day_20])
    assert (after.set_index("date").loc[day_20, "close"]
            == pytest.approx(raw[day_20] * actions["factor"].iloc[0]))
