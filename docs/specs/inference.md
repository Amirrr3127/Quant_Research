# Spec: Project A inference, decay and multiple-testing corrections (week 7)

Module: `src/quant_research/projects/india_equity_signals/inference.py` (proposed)
Tests: `tests/test_inference.py`
Written before the code. The primary test follows the hypothesis log (section 2). The choices
marked "fixed here" were made before any of these statistics was computed. Changing one later is a
dated amendment in the hypothesis log.

## Purpose
Turn the monthly IC series from week 6 into statistics that can be defended: a primary test with
autocorrelation-robust standard errors, a corrected p-value that prices in every trial, and three
descriptive checks (Fama-MacBeth, decay, decile spreads with turnover).

## Inputs
- `signals` from `build_signals` and `neutralise_signals`: one row per (month_end, isin) with the
  neutralised signals `name_n` and `fwd_ret`.
- `returns` (daily adjusted closes) for the horizons in the decay curve.
- The trial registry (`trial_registry/trials.csv`) for the number of trials.
- Only in-sample decisions (2013-01-31 to 2024-10-31) are used.

## Primary test (fixed in the hypothesis log)
- Statistic: mean of the monthly oriented rank IC of the neutralised signal against the next month's return.
- Standard error: Newey-West (1987) with a Bartlett kernel and 3 lags, on the monthly IC series.
- t-statistic = mean IC / standard error. Two-sided p-value from the Student t distribution with
  n - 1 degrees of freedom (fixed here: two-sided is the stricter choice).
- A signal passes only if its oriented mean IC is above 0 and its Holm-adjusted p-value is below 0.05.
- Lag sensitivity: the t-statistic is also reported with 1 and 6 lags. It is a robustness check
  and never changes the decision.

## Multiple-testing corrections (fixed here)
- The family size m is the number of trials in the registry, read from the registry file when
  the correction is computed. It is not typed in. At the time of writing it is 11.
- Each tested trial has a p-value from the primary test. A trial with no p-value (H6, which is
  judged on Sharpe ratios, and the raw-IC variants if they are not tested) counts in m with p = 1.
  This is conservative.
- Holm: sort the k tested p-values ascending, adjusted p(i) = min(1, max over j <= i of
  (m - j + 1) * p(j)).
- Benjamini-Hochberg: adjusted q(i) = min over j >= i of (m / j) * p(j), capped at 1, with the
  same m and the same p = 1 padding. The false discovery rate is 5%.
- The Holm-adjusted p-value decides pass or fail. Benjamini-Hochberg is reported alongside.

## Fama-MacBeth (secondary check, fixed here)
- Each month, regress the next month's return on the percentile rank of the neutralised
  oriented signal (rescaled to run from -0.5 to +0.5) with an intercept, equal-weighted, one
  signal at a time. The slope is the return gap between the top and bottom of the ranking.
- Report the time-series mean of the slope with a Newey-West t-statistic (3 lags). A month needs
  at least 100 valid names.
- Rank-transformed because raw signals have extreme values (momentum up to +1,750%) that would dominate an ordinary regression.

## Decay curve (descriptive, fixed here)
- For each horizon h from 1 to 60 market days: the rank IC between the oriented neutralised
  signal and the cumulative return from the close of the trade day (the day after the
  month-end) to h days later. Mean over in-sample months.
- Standard error: Newey-West with max(3, ceil(h / 21)) lags, because horizons beyond a month overlap.
- Half-life: if the daily predictive correlation decays as exp(-lambda * k), then IC(h) * sqrt(h)
  = a * (1 - exp(-lambda * h)). Fit a and lambda by nonlinear least squares over h = 1 to 60,
  and the half-life is ln(2) / lambda. If the fit finds no decay (lambda below 2e-3, from a
  lower bound of 1e-3), report "no decay detected" and not a number. If lambda runs into its
  upper bound of 1 (all the effect on day one, usually a signal with no real IC), report "fit at
  upper bound" and no number.

## Decile spreads with turnover (descriptive, fixed here)
- Each month, split the names into 10 equal-count bins by the oriented neutralised signal and
  report the equal-weight mean forward return of each bin. The top bin minus the bottom bin is the spread.
- Report the mean spread, its Newey-West t-statistic (3 lags) and the annualised Sharpe ratio with its standard error.
- One-way turnover of each leg: the share of the leg's names that were not in it the month
  before, averaged over months. No costs here (week 8).

## Which of this counts as a trial
Fama-MacBeth, the decay curve and the decile spreads are descriptive checks on signals that
are already logged. They use the same data and the same hypothesis, so they are not new trials
and nothing here is logged. Pass or fail rests on the primary test alone. If I ever change a
signal definition, a parameter or a window because of what these checks show, that is a new
variant and gets logged first.

## What would make it wrong
- **Autocorrelation ignored:** a plain standard error on the IC series overstates the t-statistic. Guard: Newey-West, with a coverage test.
- **Wrong correction count:** a remembered trial count. Guard: read from the registry, tested.
- **Overlap at long horizons:** decay-curve horizons beyond 21 days share days across months. Guard: lags scale with h, and a non-overlapping subsample must give similar conclusions.
- **Lookahead:** none of these statistics may use anything after a decision date's forward window. Guard: only in-sample decisions.
- **A decay fit that finds structure in noise:** Guard: "no decay detected" when lambda hits its bound, and a simulation with a known half-life.

## Tests this spec requires
- **Fama-MacBeth** recovers a known premium on a simulated panel.
- **Newey-West** confidence intervals have near-nominal coverage (about 95%) in simulation with autocorrelated data, and a plain interval undercovers.
- **Newey-West variance** matches a hand calculation on a tiny series.
- **Adjusted p-values read the count from the registry:** with a temporary registry of known size, the corrections change when the count changes.
- **Holm and Benjamini-Hochberg** match hand calculations, never go below the raw p-value, and keep the order of the p-values.
- **Non-overlapping subsample** (every second month) gives a similar mean IC to the full sample on simulated data.
- **Decay curve** recovers the half-life of a simulated signal with a known decay rate, and reports no decay for a signal with constant predictive power.
- **Decile spread** equals a hand calculation, and turnover is 0 for a stable ranking and about 0.9 (one minus a tenth) for a random one.
