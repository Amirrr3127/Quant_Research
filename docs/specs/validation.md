# Spec: validation, overfitting and stability (week 9)

Module: `src/quant_research/projects/india_equity_signals/validation.py` (proposed)
Tests: `tests/test_validation.py`
Written before the code. Every choice marked "fixed here" was made on 2026-12-30 before any of these
statistics was computed. Everything here evaluates strategies that are already trials in the
registry, except two sensitivity cells (section 6) that are logged first.

## Purpose
Ask honestly whether the week 8 result survives: that the estimation never touched the future, that
the Sharpe ratios are not just the best of many tries, that choosing the best strategy would not
have failed out of sample, and that the result is not one lucky stretch. The bad news is reported too.

## Inputs
- The monthly return series of the strategies that are trials: portfolio variants A, B and C (net), the H1 long-short (neutralised, decile), H6, and the decile long-short of each of the other signals, raw and neutralised. All on in-sample decisions only.
- The trial registry, for the number of trials.
- The portfolio simulation window: 117 decisions, 2015-02 to 2024-10, the months for which all estimates exist.

## 1. Walk-forward audit and fold report
- **The estimation never sees the future (fixed here, embargo = 2 months).** The return window of decision m ends on the trade day after month-end m + 1. So at decision d the estimation may use decision m only if m is at least 2 month-ends before d. The code already enforces this with its lag; the audit checks it separately for every decision in the simulation. It returns, per decision, the latest decision used and the gap, and asserts gap >= 2 months and that the end of that return window is not after d.
- No estimate uses a date after 2024-10-31.
- **Fold report:** the 117 simulated months are split into 5 consecutive blocks of 23 or 24 months. For each block and each of A, B and C: mean monthly net return, annualised net Sharpe ratio with its standard error. It is a report on the existing trials, not a new run.

## 2. Deflated Sharpe ratio (Bailey and López de Prado, 2014)
The probability that a strategy's true Sharpe ratio is above zero once the number of strategies tried is allowed for.
- Monthly Sharpe ratio SR of the net returns, T months, skewness g3, kurtosis g4 (normal = 3).
- Benchmark: `SR0 = sqrt(V) * ((1 - e) * Phi^-1(1 - 1/N) + e * Phi^-1(1 - 1/(N * exp(1))))` with e the Euler-Mascheroni constant.
- `DSR = Phi( (SR - SR0) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2) )`
- **N is the number of trials in the registry**, read from the registry file when computed (the honest count, not only the portfolio variants).
- **V (fixed here):** the variance of Sharpe estimates across the trials under the null of no skill, which is 1 / T in monthly units. As a robustness check the DSR is also computed with V from the observed spread of the portfolio trials' monthly Sharpe ratios.
- **Rule:** a strategy is called genuine only if DSR is above 0.95. Reported for A, B, C and the H1 long-short.

## 3. Probability of backtest overfitting (Bailey, Borwein, López de Prado and Zhu, 2014)
- Candidates: every trial with a monthly return series (section Inputs), on the common 117 months.
- Combinatorially symmetric cross-validation, S = 10 blocks of 11 months (the oldest 7 months are dropped), every choice of 5 blocks as in-sample, the other 5 as out-of-sample: 252 splits.
- In each split, pick the candidate with the best in-sample Sharpe ratio and find its out-of-sample rank among the candidates, as a relative rank w in (0, 1). logit = ln(w / (1 - w)).
- **PBO = the share of splits with logit <= 0**, the chance that the in-sample best does no better than the median out of sample. Also reported: the median logit and the slope of out-of-sample against in-sample Sharpe for the chosen strategy.

## 4. Sharpe differences
Variant A (equal weight, the challenger) against B, and B against C: the difference of annualised Sharpe ratios with a standard error that allows for the two series being correlated (Memmel, 2003):
`Var(SR_a - SR_b) = (1 / T) * (2 - 2 * rho + 0.5 * (SR_a^2 + SR_b^2 - 2 * SR_a * SR_b * rho^2))`
(monthly units, then annualised). Reported with a t-statistic. No verdict is drawn from a difference smaller than two standard errors.

## 5. Sub-period and regime stability (fixed here)
Every sub-period is reported, including the bad ones.
- **Three equal thirds** of the 117 months, in time order.
- **Each calendar year** (months by the decision date).
- **Regimes from the hypothesis log, section 5:** high against low market volatility (the 60-day volatility of the market proxy at the decision date, above or below the median of the simulation months); sharp-rebound months against the rest (market return in the top decile after a falling year); and months the market rose against months it fell (described by what happened, not used to trade).
- For each cell and each of A, B, C and the raw H1 long-short: number of months, mean monthly net return, worst month, and the annualised Sharpe ratio with its standard error when there are at least 12 months (otherwise the mean only, flagged).
- **Predicted-weakening check (log, section 5):** mean IC of each of H1 to H4 in the first and second half of the in-sample decisions. Descriptive.

## 6. Parameter sensitivity: two new trials (fixed here)
The map is deliberately small, because every re-optimised run is a trial and momentum passes Holm only while the family has 18 or fewer trials. Each cell is logged before it is read:
- **B_cap1:** variant B with the position cap at 1% instead of 2%.
- **C_rate025:** variant C with the trading rate at 0.25 (costs still charged at baseline).
The cells are compared with the baselines and reported. **Nothing here is ever adopted as the new baseline,** even if a cell scores higher, because choosing the best cell is exactly the selection the correction is there to price.

## 7. Trial budget
The registry has 14 trials. Section 6 adds 2, so 16. Momentum's Holm-adjusted p-value is then about 0.0435, still below 0.05. It would pass up to 18. Any further variant in weeks 10 to 13 must be justified against that limit of two.

## Reported
Fold table, audit result, DSR table (both V choices), PBO with its logit distribution, the Sharpe differences, the sub-period and regime tables, the two sensitivity cells, and the updated trial count.

## What would make it wrong
- **Estimates using a month that is not yet known:** Guard: the audit.
- **The wrong N in the deflated Sharpe ratio:** Guard: read from the registry, tested.
- **A DSR that always says yes:** Guard: a simulation of pure noise where the best of N strategies must pass DSR > 0.95 only about 5% of the time, while the plain Sharpe test passes it most of the time.
- **A PBO that cannot tell luck from skill:** Guard: pure noise must give about 0.5, a planted winner about 0.
- **Cherry-picked sub-periods:** Guard: fixed here, and a test that every period appears.
- **Quoting a Sharpe ratio without its error:** Guard: a test that every Sharpe in a report has a standard error.

## Tests this spec requires
- **Audit:** for every decision the latest estimation decision is at least 2 month-ends back and its return window ends before the decision. A deliberately leaky input (gap of 1) fails the audit.
- **Deflated Sharpe ratio:** matches a hand calculation of the formula, falls as N rises, and on simulated pure noise (best of N strategies) passes 0.95 about 5% of the time or less, where the plain probabilistic Sharpe ratio passes most of the time. It reads N from the registry.
- **PBO:** about 0.5 for pure noise, near 0 when one candidate has a real, steady edge, with 252 splits and block sizes as specified.
- **Sharpe difference:** the standard error matches the simulated spread of the difference.
- **Sub-periods and regimes:** every third, every calendar year and every regime appears in the report, months are counted correctly, and small cells are flagged. Every Sharpe has a standard error.
- **Fold report:** 5 folds that cover every month exactly once.
- **Sensitivity cells:** exactly 2 trials are logged, and the baseline numbers do not change.
