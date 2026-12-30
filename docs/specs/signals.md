# Spec: Project A signals

Module: `src/quant_research/projects/india_equity_signals/signals.py` (proposed)
Tests: `tests/test_signals.py`
Written before the code. Definitions follow the hypothesis log (H1 to H6). The choices marked
"fixed here" were decided on 2026-12-30, before any signal was computed. Changing one later is a
dated amendment in the hypothesis log, and every variant run counts as a trial.

## Purpose
Turn the company panel's adjusted returns into six cross-sectional signals at each month-end.
Built as vectorised code directly (dates by stocks matrices), with no separate slow module. The
guard against silent errors is an independent loop-based oracle that lives in the tests and
recomputes each signal on small random panels, plus the planted-pattern and hand-checked cases.

## Inputs
- `returns` from `adjust_prices`: date, isin (company id), adj_close, ret (daily decimal return).
- `universe` from `select_universe`: month_end, isin, avg_traded_value.
- A market return series (below).

## Timeline and conventions
- **Decision dates d:** the month-ends in the universe, 2013-01-31 to 2026-11-30 (complete months
  only; the partial 2026-12-04 date is not used). Signals are computed only for names in the universe at d.
- **Information set:** everything up to and including the close of d. Nothing later.
- **Trade and hold:** trade at the close of the next trading day after d (call it d+). The holding
  return runs from close(d+) to close(next month's d+). Forward return = that ratio minus 1.
  The 2026-11-30 decision has no complete forward return, so evaluation stops at 2026-10-30.
- **Windows count market days** (dates present in the panel), not calendar days.
- **Month-end price of a name:** adjusted close on the last trading day of that month. If the name
  did not trade that day, its latest adjusted close in the previous 5 trading days. Else missing.
- **Missing signal:** a name with a missing input has no signal that month. It is not filled.
- **Cross-section:** a month is used only if at least 100 names have a valid signal.

## Sample split (fixed here)
- **In-sample decision dates:** 2013-01-31 to 2024-10-31 (142 months). The forward return of the
  last one ends on 2024-12-02, one day inside the untouched final period. That one day is accepted.
- **Embargo:** the 2024-11-29 decision is used by neither period, because its forward return runs to
  about 2025-01-02.
- **Holdout decision dates:** 2024-12-31 to 2026-10-30. Not used for any choice until the final test.

## Signals
Each has a stored raw value and an orientation: +1 means higher value, higher expected return.

| # | Name | Formula at decision date d | Min data | Orientation |
|---|---|---|---|---|
| H1 | `mom_12_1` | P(end of month d-1) / P(end of month d-12) - 1: eleven months of return, skipping the most recent month | both prices | +1 |
| H2 | `rev_1m` | P(d) / P(end of month d-1) - 1: the most recent month | both prices | -1 |
| H3 | `vol_60d` | sample standard deviation (ddof 1) of daily returns over the 60 market days ending d | 50 of 60 returns | -1 |
| H4 | `beta_60d` | 2/3 x raw beta + 1/3, raw beta = cov(r_i, r_m) / var(r_m) over the same 60 days | 50 of 60 joint returns | -1 |
| H5 | `ivol_60d` | standard deviation (ddof 2) of the residuals of r_i on r_m, with intercept, over the same 60 days | 50 of 60 joint returns | -1 |
| H6 | `mom_vs` | portfolio-level scaling of H1, see below | | +1 |

## H6: volatility-scaled momentum (fixed here)
H6 ranks names exactly as H1 does, so its rank IC equals H1's by construction. What differs is how
much of the H1 long-short portfolio is held each month (Barroso and Santa-Clara, 2015):
- The H1 long-short portfolio is the top decile minus the bottom decile by `mom_12_1`, equal
  weighted, taken from d+ to the next d+. For the volatility estimate its daily return series is
  the daily average return of the long names minus that of the short names (a simplification:
  equal weights are reset daily).
- sigma_d = standard deviation of that daily series over the 126 market days ending d (at least 100 days).
- Weight w_d = min(0.12 / sqrt(252) / sigma_d, 2.0): a 12% annual volatility target, capped at 2x.
- The H6 return for the month after d = w_d x the H1 long-short return for that month.
- H6 is judged on Sharpe ratio against H1 (quoted with a standard error) and on the worst months,
  not on IC. Because sigma needs 126 days of the strategy's own history, H6 starts a few months
  after H1. Both choices (126 days, 12%, cap 2) are fixed here.

## Market return (fixed here)
No index data is in bhavcopy. Each market day t, r_m(t) is the average return of the names in the
most recent month-end universe strictly before t, weighted by their avg_traded_value at that
month-end. Names with no return that day are left out and the weights renormalised, and a day needs
at least 50 names. For days before 2013-02-01 the 2013-01-31 universe is used. The first decision
date is 2013-01-31 and nothing earlier is evaluated, so no signal uses information after its own
decision date. This is a traded-value-weighted proxy, not the Nifty. The final note says so.

## Cross-section and ranking
- A signal's rank is its percentile among the valid names at d. Ties get the average rank.
- Deciles are 10 bins by rank, with sizes differing by at most one.
- IC is the Spearman rank correlation between the oriented signal and the forward return.

## Edge cases
- Returns come from adjusted closes, so a split inside a window does not look like a price crash.
- A name with a gap uses its rows as they are. The return after a gap spans several days and counts as one observation.
- A name that changed ISIN is one company, so its windows run across the change.
- A company in the universe with fewer valid observations than the minimum has no signal that month.

## What would make it wrong
- **Lookahead:** any window or price after d. Guard: the shift-by-one-day and truncation tests.
- **Wrong skip month:** momentum that includes the most recent month turns into reversal. Guard: a planted-pattern test.
- **Unadjusted split in a window:** fake volatility and beta. Guard: the data-layer tests.
- **Stale prices:** a stale name looks low-volatility and low-beta. Guard: the minimum-observation rule and the stale flag.
- **H6 scaling that uses the future:** sigma must end at d. Guard: assert the window end.
- **Vectorised code differs from the definition:** Guard: the loop oracle in the tests, on random panels.

## Tests this spec requires
- **Planted momentum:** a panel with deterministic returns, where the long-short return equals a known constant.
- **No lookahead:** shifting the signal one day makes performance fall.
- **Truncation:** cutting the data at d leaves signals up to d unchanged.
- **Deciles:** equal counts, within one.
- **H6 window:** sigma_d uses only days up to d, and the weight never exceeds 2.
- **Vectorised equals the loop oracle** (plain loops written inside the tests) on small random panels, for each signal.
- **Neutralised signals** have zero exposure to beta, size and sector (week 6, step 4).

## Neutralisation (fixed here, 2026-12-30)
- Each month, each signal is regressed cross-sectionally on beta (`beta_60d`, the shrunk beta),
  log size (log of avg_traded_value, a liquidity proxy for size) and sector dummies, with an
  intercept. The residual is the neutralised signal (`name_n`). The beta signal (H4) is not
  regressed on beta itself.
- A month with fewer than 100 names with every input valid has no residual.
- **Sector source:** the NSE Nifty 500 constituent list (niftyindices.com, saved in
  `data/raw/nifty500/`). It is a current snapshot, not point-in-time, and covers only today's
  constituents. A company is matched through any ISIN it has used. Every other company is in one
  "Unclassified" group. Coverage is reported with every run (`sector_coverage.csv`). The final
  note states the limit: the unclassified group is mostly companies that later vanished or left
  the index, so the sector adjustment is weaker for exactly those names.

## Forward returns and trials
- A name that did not trade on the trade day or on the next month's trade day has no forward
  return that month. Nothing is filled.
- Evaluating a signal on the in-sample decisions is a trial. `evaluate_signals` logs one trial
  per signal raw, one per signal neutralised and one for H6: 11 in all. It is not part of `run()`.
- H1's long-short portfolio, for the crash table and for H6, uses the raw H1 ranking. The primary
  IC test uses the neutralised signal.
