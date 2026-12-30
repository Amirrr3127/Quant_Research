# Week 5 note: research design and data layer

## What I built
- **Research process:** a hypothesis log for six signals, written before any returns were looked at. A trial registry, `log_trial`, records every signal run on the in-sample window only (decision dates 2013-01-31 to 2024-10-31). The holdout starts 2024-12-01 and is untouched, and the 2024-11-29 decision is an embargo month used by neither.
- **Data layer:** NSE daily files, 2012-01-02 to 2026-12-04, in both file formats. That's 6.59M rows of EQ and BE series across 4,426 ISINs. It has a quality suite, split and bonus detection, and a point-in-time universe: top 250 by 126-day average traded value, price of at least Rs 10, 252 days of history, and traded in the last 10 days. There are 168 month-ends, the first on 2013-01-31.
- **Company panel:** an ISIN change (often caused by a split) gives a company a new ISIN. I match a vanished ISIN to a new one with the same symbol that starts trading next to its last day. That gave 505 links: 285 pure ISIN changes, 217 splits that came with a new ISIN, and 3 left for review. They merge 3,968 equity ISINs into 3,466 companies, and the 217 splits are adjusted using each link's close ratio. Fund and ETF ISINs (458, prefix INF) are left out. Adjustment, the universe and the survivorship estimate all run on this panel.
- **Survivorship estimate:** the point-in-time universe compared with a survivor-only one at every month-end (`docs/figures/survivorship_gap.png`, `survivorship_vanished.png`).

## What the tests show
213 tests pass locally. The quality suite flags the injected duplicate, stale price and missing split. The universe passes the truncation and span tests. The company-panel and survivorship code is tested on synthetic panels with hand-computed answers, including a split with a new ISIN that leaves every other daily return unchanged.

Survivorship results (company level):
- A survivor-only universe misses 8.5% of point-in-time companies and 7.5% of traded value on average, and 23% and 20% in Jan 2013.
- 113 of the 733 companies ever in the universe (15%) stopped trading. That is an upper bound on genuine exits, about 8 a year, because it includes mergers and moves to other series. Whether I call a company alive at the end made no difference (1, 10 or 20 days).
- Before following ISIN changes and removing funds, the same measures were 18% and 19% on average and 27% vanished. ISIN changes and ETFs made the bias look more than twice as large.
- The close ratios of the split links cluster at clean face-value split values (about 0.1, 0.2 and 0.5), which supports the matching.

## Where it breaks
- **Three links not merged:** their close ratios (9.8, 9.4 and 1.45) are far from a pure change or a split. They could be a consolidation, a false link or a real large move, so those companies' histories are cut until I decide each by hand.
- **Links use symbol and timing only:** the ratio check supports them, but some links may still be false.
- **Split detection is a heuristic:** there is no corporate-actions file. 1,416 events were applied (1,199 detected inside one ISIN and 217 from links) without a manual check. Each factor is the observed price ratio, so the event-day return is set to zero, a small noise of up to about 10% on that day. A clean-factor version would keep it. Small bonuses with a ratio between 0.75 and 1 are treated as ordinary price moves.
- **No delisting returns:** the 113 vanished companies mix delistings, mergers and series moves. The three delisting treatments (drop, 0%, stress) are not applied yet, and the stress value is still open.
- **Price-only:** no dividends, NSE only, and weekend special sessions are missing.
- **Return impact:** the effect of survivorship on returns can't be measured until signals exist, in week 6.
