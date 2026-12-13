import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_research.common.corporate_actions import (
    Bonus,
    Dividend,
    Split,
    adjusted_total_returns,
    bonus_factor,
    dividend_factor,
    price_only_returns,
    simulate_prices,
    split_factor,
)

TOL = 1e-12


def test_factors_known_answers():
    assert split_factor(2) == pytest.approx(0.5)
    assert split_factor(5) == pytest.approx(0.2)
    assert bonus_factor(bonus=1, held=1) == pytest.approx(0.5)
    assert bonus_factor(bonus=1, held=2) == pytest.approx(2 / 3)
    assert dividend_factor(prev_close=100.0, amount=2.0) == pytest.approx(0.98)


def test_split_halves_the_price_and_leaves_return_unchanged():
    prices = simulate_prices(np.zeros(5), [Split(day=3, new_per_old=2)], start_price=100.0)
    assert prices == pytest.approx([100, 100, 100, 50, 50, 50])
    assert adjusted_total_returns(prices, [Split(day=3, new_per_old=2)]) == pytest.approx(
        np.zeros(5), abs=TOL)


def test_without_adjustment_a_split_looks_like_a_fifty_percent_loss():
    prices = simulate_prices(np.zeros(5), [Split(day=3, new_per_old=2)], start_price=100.0)
    naive = adjusted_total_returns(prices, [])
    assert naive[2] == pytest.approx(-0.5)


def test_bonus_issue_scales_the_price_and_leaves_return_unchanged():
    event = Bonus(day=2, bonus=1, held=2)
    prices = simulate_prices(np.zeros(4), [event], start_price=90.0)
    assert prices[2] == pytest.approx(90.0 * 2 / 3)
    assert adjusted_total_returns(prices, [event]) == pytest.approx(np.zeros(4), abs=TOL)


def test_dividend_lowers_the_price_but_not_total_return():
    event = Dividend(day=2, amount=2.0)
    prices = simulate_prices(np.zeros(4), [event], start_price=100.0)
    assert prices[2] == pytest.approx(98.0)
    assert adjusted_total_returns(prices, [event]) == pytest.approx(np.zeros(4), abs=TOL)


def test_price_only_return_differs_from_total_return_by_the_dividend_yield():
    event = Dividend(day=2, amount=2.0)
    prices = simulate_prices(np.zeros(4), [event], start_price=100.0)
    total = adjusted_total_returns(prices, [event])
    price_only = price_only_returns(prices, [event])
    assert price_only[1] == pytest.approx(-0.02)
    assert total[1] - price_only[1] == pytest.approx(2.0 / 100.0)
    assert price_only[0] == pytest.approx(total[0])
    assert price_only[2] == pytest.approx(total[2])


def test_price_only_return_ignores_dividends_but_still_adjusts_splits():
    events = [Split(day=1, new_per_old=2), Dividend(day=3, amount=1.0)]
    prices = simulate_prices(np.zeros(4), events, start_price=100.0)
    price_only = price_only_returns(prices, events)
    assert price_only[0] == pytest.approx(0.0, abs=TOL)
    assert price_only[2] == pytest.approx(-1.0 / prices[2])


def test_split_bonus_and_dividend_together_recover_the_true_returns():
    rng = np.random.default_rng(3)
    true = np.clip(rng.normal(0.0004, 0.012, 119), -0.05, 0.05)
    events = [Split(day=30, new_per_old=2), Bonus(day=60, bonus=1, held=2),
              Dividend(day=90, amount=1.5)]
    prices = simulate_prices(true, events, start_price=500.0)
    recovered = adjusted_total_returns(prices, events)
    assert recovered == pytest.approx(true, abs=TOL)
    assert (1 + recovered).prod() == pytest.approx((1 + true).prod(), abs=1e-9)


event_kinds = st.one_of(
    st.tuples(st.just("split"), st.integers(2, 5)),
    st.tuples(st.just("bonus"), st.integers(1, 5), st.integers(1, 5)),
    st.tuples(st.just("dividend"), st.floats(0.01, 1.0)),
)


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.floats(-0.05, 0.05), min_size=10, max_size=60),
    st.lists(st.tuples(st.integers(1, 59), event_kinds), max_size=6, unique_by=lambda e: e[0]),
)
def test_total_return_is_unchanged_by_any_mix_of_events(true_returns, raw_events):
    n = len(true_returns)
    events = []
    for day, kind in raw_events:
        if day > n:
            continue
        if kind[0] == "split":
            events.append(Split(day=day, new_per_old=kind[1]))
        elif kind[0] == "bonus":
            events.append(Bonus(day=day, bonus=kind[1], held=kind[2]))
        else:
            events.append(Dividend(day=day, amount=kind[1]))
    true = np.array(true_returns)
    prices = simulate_prices(true, events, start_price=1e6)
    assert adjusted_total_returns(prices, events) == pytest.approx(true, abs=TOL)


def test_event_on_day_zero_is_rejected():
    with pytest.raises(ValueError):
        simulate_prices(np.zeros(4), [Split(day=0, new_per_old=2)], start_price=100.0)


def test_event_beyond_the_series_is_rejected():
    with pytest.raises(ValueError):
        simulate_prices(np.zeros(4), [Split(day=5, new_per_old=2)], start_price=100.0)


def test_two_events_on_one_day_are_rejected():
    events = [Split(day=2, new_per_old=2), Dividend(day=2, amount=1.0)]
    with pytest.raises(ValueError):
        simulate_prices(np.zeros(4), events, start_price=100.0)


def test_dividend_at_or_above_the_price_is_rejected():
    with pytest.raises(ValueError):
        simulate_prices(np.zeros(4), [Dividend(day=2, amount=100.0)], start_price=100.0)


@pytest.mark.parametrize("make", [
    lambda: Split(day=1, new_per_old=0),
    lambda: Split(day=1, new_per_old=-2),
    lambda: Bonus(day=1, bonus=0, held=2),
    lambda: Bonus(day=1, bonus=1, held=0),
    lambda: Dividend(day=1, amount=-1.0),
])
def test_invalid_event_parameters_are_rejected(make):
    with pytest.raises(ValueError):
        make()
