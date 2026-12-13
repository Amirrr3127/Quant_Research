# Spec: Rung 1, bond pricing, yield, duration and convexity

Module: `src/quant_research/mini_projects/bond_pricing/bond.py`
Tests: `tests/test_bond.py`
Written before the added code, as step 1 of the nine-step loop.

## Purpose

Price a fixed-coupon bond as the present value of its cash flows, recover the yield from an observed price, and measure how the price responds to a change in yield (duration and convexity). The code is the slow, obviously correct version: plain loops and one root-finder.

## Inputs and outputs, with units

| Name | Meaning | Unit and convention |
|---|---|---|
| `face` | Amount repaid at maturity | Currency units, for example 100 |
| `coupon_rate` | Yearly coupon as a fraction of face | Decimal: 0.05 means 5% |
| `ytm` | Yield to maturity, the single annual discount rate | Decimal: 0.05 means 5% |
| `years` | Time to maturity | Whole years, positive integer |
| `dfs` | Discount factors, one per year | Decimals, `dfs[i]` is for year `i + 1` |
| `price` | Market price of the bond | Currency units |

Outputs:

- `bond_price`, `price_from_discount_factors`, `ytm_from_price`: a price (currency units) or a yield (decimal).
- `macaulay_duration`: years.
- `modified_duration`: per unit of yield. A value of 2.72 means the price falls about 2.72% for a rise of 0.01 (one percentage point) in yield, so multiply by the yield change in decimals.
- `convexity`: per unit of yield squared. It enters the price estimate as `0.5 * convexity * (dy ** 2)`.

## Information set

- One flat yield applies to every cash flow. There is no term structure at this stage.
- Annual coupons and whole-year maturities only.
- The valuation date is a coupon date, so there is no accrued interest.
- All inputs are known at the valuation date. There is no time series, so no lookahead question arises.

## Assumptions

- Coupons are paid at the end of each year, and the face value is repaid together with the last coupon.
- No default and no recovery risk: every cash flow is paid in full.
- No day-count conventions, business-day adjustments or settlement lags.
- No optionality: the bond cannot be called or put.
- Reinvestment at the same yield is implicit in using one discount rate.

## Method

1. Price is the sum of each cash flow divided by `(1 + ytm) ** t`.
2. Yield from price: find `y` where `bond_price(..., y, ...) - price = 0` with `scipy.optimize.brentq` over the bracket [-0.5, 1.0].
3. Macaulay duration is the present-value-weighted average time to each cash flow.
4. Modified duration is Macaulay duration divided by `(1 + ytm)`.
5. Convexity is the second derivative of price with respect to yield, divided by price.
6. Duration and convexity are cross-checked by repricing at yield plus and minus a small bump (central differences).
7. For a rate move `dy`: percentage price change is approximately `-modified_duration * dy + 0.5 * convexity * dy ** 2`.

## Known answers (used as tests)

| Case | Expected result |
|---|---|
| Par bond: coupon rate equals yield (100, 5%, 5%, 10 years) | Price 100 |
| Zero coupon (100, 0%, 4%, 5 years) | Price `100 / 1.04 ** 5`, about 82.19 |
| Zero-coupon bond, any yield | Macaulay duration equals maturity |
| 3-year, 5% coupon, 5% yield (face 100) | Price 100, modified duration about 2.7232, convexity about 10.21 |
| Discount factors 0.97, 0.93, 0.90 with a 5% coupon, face 100 | Price 104.0 |
| Flat discount factors `(1.05) ** -t` | Same price as `bond_price` at a 5% yield |
| Price at yield `y`, then solve for the yield | Recovers `y` to 1e-9 |

## Edge cases

- **Zero coupon:** a single cash flow at maturity. Duration equals maturity, and the yield has a closed form `(face / price) ** (1 / years) - 1`, which can be used as a check.
- **Par bond:** coupon rate equals yield, so the price equals face value. Any deviation signals an error in the discounting.
- **Yield of 0:** the price equals the sum of all cash flows (face plus all coupons) with no discounting. The formulas must not divide by zero. Allowed by the code, tested explicitly.
- **Very long maturity (for example 100 years):** the price converges toward the value of a perpetuity, and duration stays below maturity. Duration for a par bond approaches `(1 + y) / y`, which is 21 at a 5% yield. Check that nothing overflows.
- **Negative yields:** allowed down to -50% by the bracket. Price then exceeds the sum of undiscounted cash flows. This is an unusual case, so tests cover it lightly.
- **Invalid maturity:** zero or negative `years` is rejected with a clear error.

## What would make it wrong

- **Percent passed as a decimal:** `bond_price(100, 5, 3, 3)` reads 500% coupon and 300% yield and returns a plausible-looking number with no error. Guard: reject rates outside [-0.5, 1] with `ValueError`, with a test that the error is raised.
- **Root-finder bracket misses the true yield:** if the true yield is outside [-0.5, 1.0], or the price is outside the range of prices that bracket produces, `brentq` raises an error. This must stay a visible failure and never be silenced or replaced with a default.
- **Off-by-one in the cash flow years:** discounting the first coupon by `t = 0`, or the face value by the wrong exponent. Caught by the par bond and zero-coupon tests.
- **Face value left out of the last cash flow:** caught by the par bond test and the hand calculation.
- **Using the Macaulay duration where modified is meant:** the two differ by a factor of `(1 + ytm)`. Caught by the numerical duration check.
- **Using the duration estimate for large moves:** duration alone is a straight-line guess. Without the convexity term, the error grows with the size of the yield change.

## Tests this spec requires

- Known-answer and limit tests (table above).
- Numerical duration and convexity agree with the analytic formulas.
- Property tests (random inputs): price strictly falls as yield rises, duration stays between 0 and maturity, convexity is positive, and the yield round trip recovers the input.
- Shock table: duration plus convexity beats duration alone for moves of -2, -1, -0.5, +0.5, +1 and +2 percentage points.
- Unit guard: percent passed as a decimal raises `ValueError`.

## Limits (for the one-page note)

Annual coupons, one flat yield, whole-year maturities, no day counts, no accrued interest, no credit risk. Extended later to semi-annual coupons and a zero curve (rung 4).
