from scipy.optimize import brentq


# def bond_price(face: float, coupon_rate: float, ytm: float, years: int) -> float:
#     """Price = sum of discounted coupons plus discounted face value.what is this bond worth today?"""
#     coupon = face * coupon_rate
#     price = sum(coupon / (1 + ytm) ** t for t in range(1, years + 1))
#     return price + face / (1 + ytm) ** years
#V2 : 
def bond_price(face: float, coupon_rate: float, ytm: float, years: int) -> float:
    """Price = sum of discounted coupons plus discounted face value."""
    if not (-0.5 <= coupon_rate <= 1.0 and -0.5 <= ytm <= 1.0):
        raise ValueError("coupon_rate and ytm must be decimals, e.g. 0.05 for 5%")
    if years <= 0:
        raise ValueError("years must be positive")
    coupon = face * coupon_rate
    price = sum(coupon / (1 + ytm) ** t for t in range(1, years + 1))
    return price + face / (1 + ytm) ** years


def ytm_from_price(price: float, face: float, coupon_rate: float, years: int) -> float:
    """Find the yield that reproduces a given price (root-finding).what yield is the market implying?"""
    def gap(y: float) -> float:
        return bond_price(face, coupon_rate, y, years) - price

    return brentq(gap, -0.5, 1.0)


def _cash_flows(face: float, coupon_rate: float, years: int) -> list[tuple[int, float]]:
    cfs = [(t, face * coupon_rate) for t in range(1, years + 1)]
    cfs[-1] = (years, cfs[-1][1] + face)
    return cfs


def macaulay_duration(face: float, coupon_rate: float, ytm: float, years: int) -> float:
    """Average time to receive the cash, weighted by present value (in years).when do I effectively get my money back?"""
    price = bond_price(face, coupon_rate, ytm, years)
    return sum(t * cf / (1 + ytm) ** t for t, cf in _cash_flows(face, coupon_rate, years)) / price


def modified_duration(face: float, coupon_rate: float, ytm: float, years: int) -> float:
    """Approximate % price change per 1.00 (100%) change in yield, with a minus sign."""
    return macaulay_duration(face, coupon_rate, ytm, years) / (1 + ytm)


def convexity(face: float, coupon_rate: float, ytm: float, years: int) -> float:
    """Curvature of the price-yield relationship."""
    price = bond_price(face, coupon_rate, ytm, years)
    total = sum(
        cf * t * (t + 1) / (1 + ytm) ** (t + 2)
        for t, cf in _cash_flows(face, coupon_rate, years)
    )
    return total / price

def price_from_discount_factors(face: float, coupon_rate: float, dfs: list[float]) -> float:
    """dfs[i] is the discount factor for year i+1. Maturity is len(dfs) years."""
    coupon = face * coupon_rate
    return sum(coupon * d for d in dfs) + face * dfs[-1]

def effective_duration(face, coupon_rate, ytm, years, h=1e-4):
    p0 = bond_price(face, coupon_rate, ytm, years)
    up = bond_price(face, coupon_rate, ytm + h, years)
    down = bond_price(face, coupon_rate, ytm - h, years)
    return (down - up) / (2 * h * p0)


def effective_convexity(face, coupon_rate, ytm, years, h=1e-4):
    p0 = bond_price(face, coupon_rate, ytm, years)
    up = bond_price(face, coupon_rate, ytm + h, years)
    down = bond_price(face, coupon_rate, ytm - h, years)
    return (up + down - 2 * p0) / (h**2 * p0)