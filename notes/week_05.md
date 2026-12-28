# Week 5 note: research design and data layer

## What I built
- **Research process:** a hypothesis log for six signals, written before any returns were looked at. A trial registry, `log_trial`, records every signal run on the in-sample window only (2013-01-31 to 2024-11-29). The holdout starts 2024-12-01 and is untouched.
- **Data layer:** NSE daily files, 2012-01-02 to 2026-12-04, in both file formats. That's 6.59M rows of EQ and BE series across 4,426 ISINs. It has a quality suite, split and bonus detection, and a point-in-time universe: top 250 by 126-day average traded value, price of at least Rs 10, 252 days of history, and traded in the last 10 days. There are 168 month-ends, the first on 2013-01-31.
- **Survivorship estimate:** the point-in-time universe compared with a survivor-only one at every month-end (`docs/figures/survivorship_gap.png`, `survivorship_vanished.png`).

## What the tests show
153 tests pass locally. The quality suite flags the injected duplicate, stale price and missing split. The universe passes the truncation and span tests. The survivorship and ISIN-link code is tested on synthetic panels with hand-computed answers.

Survivorship results:
- A survivor-only universe misses 18% of point-in-time names and 19% of traded value on average, and 39% and 46% in Jan 2013.
- 226 of the 839 names ever in the universe stopped trading under their ISIN. Whether I call a name alive at the end made no difference (1, 10 or 20 days).
- 119 of the 226 reappear under a new ISIN with the same symbol. The other 107 (13% of names) are an upper bound on genuine exits, about 8 a year.
- Spot check of the 119 links by close ratio (new first close over old last close): median 0.99, and at least a quarter at or below 0.5, which are splits that came with a new ISIN. One suspect link (ratio 9.4, gap of 5 days) is to be reviewed.

## Where it breaks
- **No company ID:** an ISIN change currently splits a company in two, and about 120 universe names lose history at the break. This must be fixed before the week 6 signals. The gap in the survivorship graph is overstated for the same reason.
- **Links partly verified:** the ISIN match uses symbol and timing, and the close-ratio check supports most of it. Some links may still be false.
- **Split detection is a heuristic:** there is no corporate-actions file, and 1,234 events were applied from 2,480 candidates without a manual check. It also misses splits that coincide with an ISIN change, because it looks within one ISIN.
- **No delisting returns:** the 107 unlinked names mix delistings, mergers and series moves. The three delisting treatments (drop, 0%, stress) are not applied yet, and the stress value is still open.
- **Price-only:** no dividends, NSE only, and weekend special sessions are missing.
- **Return impact:** the effect of survivorship on returns can't be measured until signals exist, in week 6.
