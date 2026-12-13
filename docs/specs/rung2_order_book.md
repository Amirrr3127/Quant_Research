# Spec: Rung 2, limit order book and corporate actions

Modules: `src/quant_research/mini_projects/limit_order_book/order_book.py`, `src/quant_research/common/corporate_actions.py` (shared with the data layer)
Tests: `tests/test_order_book.py`, `tests/test_corporate_actions.py`
Written before the code, as step 1 of the nine-step loop.

## Purpose

Part A: simulate a toy limit order book from a stream of orders, and compute spread and depth. This is the slow, obviously correct version: plain dictionaries and loops.

Part B: apply a split, a bonus issue and a dividend to a synthetic price series and show that total return is unchanged. The same event factors are used by the data layer, so they are written once in `quant_research/common`.

## Part A: inputs and outputs, with units

| Name | Meaning | Unit and convention |
|---|---|---|
| `order_id` | Unique label for an order | Any hashable value, never reused |
| `side` | Direction | `"buy"` or `"sell"` |
| `price` | Limit price | Currency units, must be a multiple of the tick size |
| `qty` | Quantity | Positive whole number of shares |
| `tick_size` | Smallest price step | Currency units, for example 0.05 |

Outputs:

- `submit_limit`, `submit_market`: the list of trades the order caused, and a quantity (resting remainder for a limit order, unfilled and dropped for a market order). Each trade has price, quantity, buyer id and seller id.
- `best_bid`, `best_ask`: price, or `None` if that side is empty.
- `spread`: best ask minus best bid, in currency units, or `None` if either side is empty.
- `mid`: average of best bid and best ask, or `None`.
- `depth(side, levels)`: total quantity in the best `levels` price levels on one side. `levels=None` means the whole side.
- `levels_of(side)`: list of (price, total quantity), best price first.

## Part B: inputs and outputs, with units

| Name | Meaning | Unit and convention |
|---|---|---|
| `new_per_old` | Split ratio | 2 means each old share becomes 2 |
| `bonus`, `held` | Bonus issue | `bonus` new shares for every `held` shares owned. 1 and 2 means 1 for 2 |
| `amount` | Cash dividend per share | Currency units, paid to holders on the ex-date |
| `day` | Ex-date | Index into the series, at least 1 (needs a prior close) |

Outputs:

- `split_factor`, `bonus_factor`, `dividend_factor`: multipliers applied to prices before the ex-date.
- `simulate_prices(true_returns, events, start_price)`: raw prices that follow the stated economic returns and then drop at each event.
- `adjusted_total_returns(prices, events)`: returns recovered from raw prices, including dividends.
- `price_only_returns(prices, events)`: same, but dividends ignored.

## Information set

- Order book: the state after each order is processed in arrival order. Nothing about later orders is used.
- Corporate actions: an event takes effect on its ex-date. The return on the ex-date compares the ex-date price with the prior close adjusted for that event only.

## Assumptions

- One instrument, no fees, no hidden or iceberg orders, no self-trade prevention.
- Price-time priority: best price first, and within a price, earliest arrival first.
- A trade happens at the resting order's price, not the incoming order's price.
- A market order takes what is available and any unfilled remainder is dropped. It never rests.
- At most one event per day in the synthetic series.
- A dividend is paid in cash on the ex-date, and the price falls by the dividend amount. Total return counts the dividend, price-only return does not.

## Method

Order book:
1. Store resting orders per side, keyed by price in whole ticks, each level a first-in first-out queue.
2. An incoming limit order matches against the best opposite level while its price crosses, one resting order at a time. Any remainder rests.
3. An incoming market order matches until filled or the opposite side is empty.
4. Cancel removes a resting order by id. Spread and depth are read from the current levels.

Corporate actions:
1. `split_factor = 1 / new_per_old`, `bonus_factor = held / (held + bonus)`, `dividend_factor = (prev_close - amount) / prev_close`.
2. Simulating: the raw price on an event day is `prev * (1 + true_return)` adjusted by the event. Split divides by the ratio, bonus multiplies by the bonus factor, dividend subtracts the amount.
3. Recovering: on an event day the return is the ex-date price, restored for the split or bonus, plus any dividend, over the prior close, minus 1.

## Known answers (used as tests)

| Case | Expected result |
|---|---|
| Bids 100 x 10 and 99 x 5, asks 101 x 7 and 102 x 8 | Spread 1, mid 100.5, top-1 depth 10 and 7, top-2 depth 15 and 15 |
| Market buy of 10 against that book | Trades 7 at 101 and 3 at 102, average price 101.3, ask side left with 102 x 5 |
| Limit buy of 5 at 102 against that book | One trade of 5 at 101 (resting price), nothing rests |
| Two bids at 100, first for 4 then for 6, market sell of 5 | First order fully filled, second partly filled |
| Split 2 for 1, true return 0 | Price 100 becomes 50, recovered return 0, unadjusted return -50% |
| Bonus 1 for 2, true return 0 | Price multiplied by 2/3, recovered return 0 |
| Dividend 2 on price 100, true return 0 | Price 98, total return 0, price-only return -2% |

## Edge cases

- **Empty side:** best price, spread and mid are `None`. Market orders against an empty side trade nothing.
- **Crossed book:** never allowed to persist. After every operation, best bid is below best ask.
- **Market order larger than total depth:** fills everything available, the remainder is dropped.
- **Duplicate id:** rejected with `ValueError`. Cancel of an unknown id returns `False`.
- **Zero or negative quantity, non-positive price, price off the tick grid:** rejected with `ValueError`.
- **Event on day 0:** rejected, since there is no prior close. Two events on one day: rejected.
- **Dividend at or above the price:** the simulated price would be zero or negative, so it is rejected.

## What would make it wrong

- **Trade at the wrong price:** executing at the aggressor's limit price instead of the resting price. Caught by the limit-cross test.
- **Time priority ignored:** later orders filling before earlier ones at the same price. Caught by the two-bids test.
- **Quantity not conserved:** shares created or lost in matching. Guard: a property test that the change in resting quantity equals the new resting remainder minus traded and cancelled quantity.
- **Crossed book left behind:** a limit order that should have matched but rests instead. Guard: property test after every operation.
- **Float prices on a tick grid:** 0.1 plus 0.2 style errors break matching. Guard: prices stored as whole ticks.
- **Depth defined two ways:** quantity in the best N price levels versus within N ticks of the best price. This spec uses best N levels and states so.
- **Split applied to the wrong side of the ex-date:** history adjusted after the event instead of before. Caught by the invariance tests.
- **Dividend counted as a loss:** treating the ex-date price drop as a return. Guard: total return test.

## Tests this spec requires

- Known-answer tests (table above).
- Property tests on random order streams: best bid below best ask after every operation, resting quantity never negative, and the quantity identity above.
- Total return unchanged: a split, a bonus issue and a dividend, alone and combined, leave recovered returns equal to the true returns to 1e-12.
- Without adjustment the ex-date return is visibly wrong, which shows the test has teeth.
- Price-only versus total return differ on a dividend day by dividend over prior close.

## Limits (for the one-page note)

One instrument, no latency, no fees, no hidden liquidity, no auction or circuit rules. Corporate actions limited to splits, bonus issues and cash dividends. No rights issues, mergers or spin-offs. Price impact and random arrivals come later in rung 7.
