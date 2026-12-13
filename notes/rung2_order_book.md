# Rung 2 note: limit order book and corporate actions

Spec: `docs/specs/rung2_order_book.md`. Code: `src/quant_research/mini_projects/limit_order_book/order_book.py` and `src/quant_research/common/corporate_actions.py`.

## What the code does

- **Order book.** A one-instrument limit order book with price-time priority. Limit and market orders match against the opposite side at the resting order's price. A limit order's unfilled remainder rests, and a market order's unfilled remainder is dropped. The book reports best bid and ask, spread, mid, depth over the best N price levels, and the price levels themselves. Prices are stored as whole ticks to avoid float errors.
- **Corporate actions.** Split, bonus and cash dividend events, each with a price factor. The code can simulate raw prices that follow stated economic returns and drop at each ex-date, then recover returns from those raw prices. Total return counts the dividend. Price-only return does not. The factors are shared with the data layer.

## What the tests show

- **Known answers:** on a four-order example book, spread 1, mid 100.5 and a market buy of 10 averaging 101.3. A limit order that crosses trades at the resting price. Earlier orders at the same price fill first.
- **Order book invariants** (random order streams, 150 examples): the book is never crossed, resting quantity is never negative, and traded plus resting plus dropped quantity always equals the quantity submitted.
- **Total return is unchanged** by a split, a bonus and a dividend, alone and combined, to 1e-12. Without adjustment the ex-date return is visibly wrong (a 2-for-1 split reads as -50%), and price-only return differs from total return by exactly dividend over prior close.
- **The tests can fail.** In a scratch copy, six deliberate bugs were all caught: trading at the aggressor's price, last-in first-out matching, a crossing order left resting, no tick-grid check, an inverted bonus factor and a dividend ignored in total return. This was a one-off manual check and is not part of the repo.

## Where it breaks

- Toy scale: one instrument, no fees, latency, hidden or iceberg orders, auctions or circuit limits. Dropping a market order's remainder is a simplification.
- At most one corporate event per day. No rights issues, mergers or spin-offs. A dividend must be smaller than the price. Ex-date and record date are not distinguished.
- Slow version only. No fast version was written or compared, and no reference implementation was read first (steps 3 and 6 of the loop). No real-data check was done for this rung (step 8). The adjustment idea is exercised on real data through the data layer.
- Price impact and random order arrivals are left to rung 7.
