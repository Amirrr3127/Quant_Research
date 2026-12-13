import pytest

from quant_research.mini_projects.bond_pricing.bond import (
    bond_price,
    convexity,
    effective_convexity,
    effective_duration,
    macaulay_duration,
    modified_duration,
    price_from_discount_factors,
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
    
def test_discount_factors_hand_calculation():
    # 5*0.97 + 5*0.93 + 105*0.90 = 4.85 + 4.65 + 94.5 = 104.0
    assert price_from_discount_factors(100, 0.05, [0.97, 0.93, 0.90]) == pytest.approx(104.0)


def test_flat_discount_factors_match_yield_price():
    dfs = [1.05**-t for t in range(1, 4)]
    assert price_from_discount_factors(100, 0.05, dfs) == pytest.approx(bond_price(100, 0.05, 0.05, 3))
    

def test_numerical_matches_analytic():
    args = (100, 0.05, 0.05, 10)
    assert effective_duration(*args) == pytest.approx(modified_duration(*args), rel=1e-6)
    assert effective_convexity(*args) == pytest.approx(convexity(*args), rel=1e-4)


def test_hand_calculated_three_year_bond():
    # 3y, 5% coupon, 5% yield, worked by hand
    assert modified_duration(100, 0.05, 0.05, 3) == pytest.approx(2.7232, rel=1e-3)
    assert convexity(100, 0.05, 0.05, 3) == pytest.approx(10.21, rel=1e-3)
    
@pytest.mark.parametrize("dy", [-0.02, -0.01, -0.005, 0.005, 0.01, 0.02])
def test_convexity_improves_estimate_both_directions(dy):
    face, c, y, n = 100, 0.05, 0.05, 10
    p0 = bond_price(face, c, y, n)
    exact = bond_price(face, c, y + dy, n) / p0 - 1
    dur_only = -modified_duration(face, c, y, n) * dy
    with_conv = dur_only + 0.5 * convexity(face, c, y, n) * dy**2
    assert abs(exact - with_conv) < abs(exact - dur_only)


def test_percent_instead_of_decimal_is_rejected():
    with pytest.raises(ValueError):
        bond_price(100, 5, 3, 3)


def test_non_positive_years_is_rejected():
    with pytest.raises(ValueError):
        bond_price(100, 0.05, 0.05, 0)