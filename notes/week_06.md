# Week 6 note: signals and risk neutralisation

## What I built
- **Signals:** six hypotheses from the log, computed for the names in the point-in-time universe at each of 167 month-ends (2013-01-31 to 2026-11-30): 12-1 momentum, 1-month reversal, 60-day volatility, 60-day shrunk beta, 60-day idiosyncratic volatility, and a volatility-scaled momentum (H6). H1 to H5 are built as dates-by-companies matrices directly, with no separate slow version. The spec is `docs/specs/signals.md`.
- **Neutralisation:** each month, each signal is regressed on beta, log size and sector dummies and the residual kept (the beta signal skips beta). Sectors come from the NSE Nifty 500 list.
- **Evaluation:** monthly rank IC raw and neutralised, decile long-short returns, H6 volatility scaling (126-day window, 12% target, leverage cap 2), and a table of the worst momentum months.
- **Process:** the in-sample window now ends at the 2024-10-31 decision, with 2024-11-29 an embargo month, because that month's forward return runs into the untouched final period. Both changes are dated amendments in the hypothesis log. Evaluating each signal is a trial: 11 are logged in the registry.

## What the tests show
279 tests pass locally. The vectorised signals match plain-loop code written straight from the spec on random panels with missing data. Planted momentum gives a long-short return equal to a known constant. Changing data after a decision date, or truncating the data, leaves earlier signals unchanged. Deciles have equal counts. Neutralised signals are orthogonal to beta, size and sector to 1e-8. Two plan tests changed at monthly frequency: "shift the signal one day" became a one-month lag on persistent planted returns plus a future-data perturbation test.

In-sample results (142 decision months, oriented rank IC, rough t-statistics that ignore autocorrelation and multiple testing):
- **Momentum:** IC 0.036 raw and 0.030 neutralised, hit rate 63%, t about 3.3. It keeps about 80% of its IC after neutralising.
- **Reversal:** about zero (-0.001 raw, 0.008 neutralised), t about 0.9.
- **Low volatility, low beta, idiosyncratic volatility:** raw IC 0.046, 0.050 and 0.038, falling to 0.018, 0.024 and 0.018 neutralised. About half of each effect was beta, size or sector.
- **H6 against H1:** Sharpe 0.51 against 0.52 (standard errors about 0.3), so indistinguishable. The worst month improves from -27.9% to -15.0%, and the mean monthly return falls from 1.06% to 0.63%.
- **Crash months:** 5 of the 10 worst H1 months meet my sharp-rebound definition (2013-09, 2016-02, 2020-05, 2020-07, 2020-10). In 7 of the 10 the market rose 8% to 16%.

## Where it breaks
- **Sectors are a snapshot:** today's Nifty 500 list covers 79% of universe rows but only 55% of names, and 63% of rows in 2013 against 96% in 2025. The rest sit in one Unclassified group, mostly companies that later vanished or left the index.
- **Market proxy is not the Nifty:** a traded-value-weighted average of the universe, used for beta and idiosyncratic volatility.
- **No proper inference yet:** the t-statistics above are rough. Newey-West errors and Holm and Benjamini-Hochberg corrections on the 11 trials come in week 7.
- **H6 comparison:** it uses 137 months against 142 for H1 because it needs volatility history, with its parameters fixed in advance.
- **Simplified long-short returns:** equal weights reset daily for the volatility estimate, no costs yet.
- **Extreme raw values:** momentum reaches +1,750% for one name. Ranks keep it from affecting IC, but I haven't inspected those names.
- **Not done:** rung 3 and rung 8 are parked. Everything is in-sample only, and the holdout is untouched.
