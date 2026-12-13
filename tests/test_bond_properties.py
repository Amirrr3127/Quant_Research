import pytest
from hypothesis import given
from hypothesis import strategies as st

from quant_research.mini_projects.bond_pricing.bond import (
    bond_price,
    convexity,
    macaulay_duration,
    ytm_from_price,
)


@given(
    coupon=st.floats(0.0, 0.15),
    y=st.floats(0.001, 0.2),
    dy=st.floats(0.001, 0.05),
    years=st.integers(1, 30),
)
def test_price_strictly_decreasing_in_yield(coupon, y, dy, years):
    assert bond_price(100, coupon, y + dy, years) < bond_price(100, coupon, y, years)


@given(
    coupon=st.floats(0.0, 0.15),
    y=st.floats(0.001, 0.2),
    years=st.integers(1, 30),
)
def test_duration_bounded_by_maturity_and_convexity_positive(coupon, y, years):
    d = macaulay_duration(100, coupon, y, years)
    assert 0 < d <= years + 1e-9
    assert convexity(100, coupon, y, years) > 0


@given(
    coupon=st.floats(0.0, 0.15),
    y=st.floats(0.001, 0.2),
    years=st.integers(1, 30),
)
def test_ytm_round_trip_random(coupon, y, years):
    price = bond_price(100, coupon, y, years)
    assert ytm_from_price(price, 100, coupon, years) == pytest.approx(y, abs=1e-8)