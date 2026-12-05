import pytest

from qr.rates.bond import (
    bond_price,
    convexity,
    macaulay_duration,
    modified_duration,
    ytm_from_price,
)


def test_par_bond_prices_at_face():
    assert bond_price(100, 0.05, 0.05, 10) == pytest.approx(100)


def test_zero_coupon_closed_form():
    assert bond_price(100, 0.0, 0.04, 5) == pytest.approx(100 / 1.04**5)


def test_price_falls_when_yield_rises():
    assert bond_price(100, 0.05, 0.06, 10) < bond_price(100, 0.05, 0.05, 10)


def test_ytm_round_trip():
    price = bond_price(100, 0.05, 0.037, 8)
    assert ytm_from_price(price, 100, 0.05, 8) == pytest.approx(0.037, abs=1e-9)


def test_zero_coupon_duration_equals_maturity():
    assert macaulay_duration(100, 0.0, 0.04, 5) == pytest.approx(5)


def test_duration_convexity_approximation_for_1pct_move():
    face, c, y, n, dy = 100, 0.05, 0.05, 10, 0.01
    p0 = bond_price(face, c, y, n)
    exact = bond_price(face, c, y + dy, n) / p0 - 1
    dur_only = -modified_duration(face, c, y, n) * dy
    with_conv = dur_only + 0.5 * convexity(face, c, y, n) * dy**2
    assert abs(exact - with_conv) < abs(exact - dur_only)  # convexity improves it
    assert abs(exact - with_conv) < 1e-3