# Week 9 note: validation, overfitting and stability

## What I built
- **Spec** `docs/specs/validation.md` and `validation.py`, written before the code with every choice fixed in advance.
- **Walk-forward audit** with a 2-month embargo (the return window of a decision ends after the next month-end). A deliberately leaky input must fail it. A fold report of five consecutive blocks.
- **Deflated Sharpe ratio** (Bailey and Lopez de Prado), with the trial count read from the registry (16) and the variance of Sharpe estimates taken as the no-skill value 1/T, with the observed spread as a robustness check.
- **Probability of backtest overfitting** (cross-validation over 10 blocks, 252 splits) across every trial that has a return series: 16 candidates.
- **Sharpe differences** with a standard error that allows for correlation, and **sub-period and regime reports** (thirds, calendar years, high and low volatility, sharp-rebound months, market up and down), with every period reported.
- **Two sensitivity cells, logged before they were read:** B with a 1% position cap, and C with a trading rate of 0.25. The registry is at 16. Nothing is adopted from them.

## What the tests show
425 tests pass. The audit passes a 2-month lag and fails a 1-month lag. On simulated pure noise the best of 20 strategies passes the deflated test (above 0.95) under 8% of the time, where the plain test passes over half the time. PBO is about 0.5 on noise and near 0 when one candidate has a real edge. The Sharpe-difference standard error matches its simulated spread, and every sub-period, regime and fold appears in its report.

Results, 117 months (2015-02 to 2024-10):
- **The estimation never saw the future:** 117 decisions, 0 leaks.
- **Deflated Sharpe ratio at 16 trials:** A 0.06, B 0.12, C 0.04, momentum long-short (neutralised, annual Sharpe 0.86) 0.81. **None reaches 0.95.** Momentum clears the luck benchmark (about 0.58 annualised for the best of 16) but not with 95% confidence.
- **Probability of backtest overfitting 0.33,** with an out-of-sample slope of -0.46: the in-sample best does worse out of sample.
- **Equal weight against IC weighting, and B against C,** are not distinguishable (t = -0.7 and 0.8).
- **Folds (standard error about 0.7):** no variant wins consistently. B's result comes mostly from the last fold (Sharpe 1.0).
- **Sub-periods and regimes:** all three portfolios lose in the middle third (2018-05 to 2021-07) and in 2020, lose in high-volatility and market-up months, and gain when the market falls. In the 8 sharp-rebound months they lose 2.2% to 3.2% a month, and raw momentum 8.2%, as the hypothesis log predicted.
- **Sensitivity cells:** a 1% cap lowers B's net Sharpe from 0.19 to -0.04. Slower trading lifts C's from 0.03 to 0.13 (turnover 48% to 27%). Both are reported, neither adopted.
- **Predicted weakening:** mean IC falls from the first to the second half for momentum (0.036 to 0.023) and most strongly for low beta (0.038 to 0.011). Reversal rises from about zero.

## Where it breaks
- **Low power:** a standard error of about 0.32 over 117 months, and about 0.7 over 23-month folds, means most comparisons cannot separate the variants.
- **The deflated test is conservative:** the family of 16 includes dependent variants of the same signals, and the variance choice assumes independent trials. The observed-variance version gives 0.81 as well.
- **Momentum is the only evidence,** and it does not clear 0.95 after counting my tries. The portfolios add no demonstrated net edge.
- **PBO of 0.33** is below one half, but a third of splits would have picked a strategy that then did worse than the median.
- **Regime results are descriptive,** and the 8 rebound months are too few to quote a Sharpe ratio for.
- **Trial budget:** 16 trials. Momentum's Holm-adjusted p-value is 0.043 and passes only while the family is 18 or fewer.
- **In-sample only.** The holdout is untouched.
