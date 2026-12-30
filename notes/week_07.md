# Week 7 note: inference, decay and the asset-pricing core

## What I built
- **Inference on the signals** (`docs/specs/inference.md`): the primary test is the mean neutralised rank IC with Newey-West errors (3 lags) and a two-sided Student-t p-value, corrected with Holm and Benjamini-Hochberg. The family size is read from the trial registry (11), and trials without a p-value count as p = 1. A signal passes only with the right sign and a Holm-adjusted p-value below 0.05. Fama-MacBeth, the IC decay curve with a half-life, and decile spreads with turnover are descriptive checks on the same trials, so they log nothing.
- **Asset-pricing core** on the Ken French data (`docs/specs/asset_pricing.md`), a method exercise outside Project A: time-series alphas, the Gibbons-Ross-Shanken (GRS) test, a two-pass cross-sectional regression with the Shanken correction, and a size check.

## What the tests show
334 tests pass locally. Newey-West intervals cover 92% to 97% in simulation where a plain interval covers under 90%. Holm and Benjamini-Hochberg match hand calculations, and the adjusted p-values change when the registry's trial count changes. Fama-MacBeth recovers a known premium, and the decay fit recovers a known half-life. For GRS, one portfolio and one factor gives the squared alpha t-statistic exactly, and the full statistic matches a hand-built matrix calculation. On data simulated with zero alphas the GRS test rejects between 4% and 6% at the 5% level over 4,000 simulations, and above 90% when alphas are 0.5% a month. The Shanken standard error is 1.04 times the simulated spread of the price of risk, the plain one 0.68 times.

Project A, in-sample (142 months):
- **Momentum is the only signal that passes.** Newey-West t = 3.05, p = 0.003, Holm-adjusted 0.030. The t-statistic is stable at 1 and 6 lags (3.2 and 3.0). Fama-MacBeth gives 0.86% a month (t = 2.3). The top-minus-bottom decile spread is 1.06% a month (t = 2.2, Sharpe 0.69 with standard error 0.29). One-way turnover is about 29% and 32% a month. Its half-life is about 66 market days.
- **Low volatility and idiosyncratic volatility** have significant IC (t = 2.7 and 2.8) but miss Holm (0.080 and 0.065). They pass Benjamini-Hochberg (0.033 each). Their decile spreads and Fama-MacBeth slopes are about zero, so the ranking has information that does not reach the extreme deciles. Half-lives are 14 to 17 days.
- **Low beta and reversal** are not significant (Holm 1.00). Reversal also turns over about 87% a month.

Asset pricing, 25 size and book-to-market portfolios against the three-factor model, 1963-07 to 2025-12:
- **GRS = 3.57, p about 0:** the model is rejected. The main culprit is small-growth, with a monthly alpha of -0.47% (t = -5.1); large-growth is +0.17% (t = 4.1). Mean absolute alpha is 0.09% a month.
- **Two-pass prices of risk:** market -0.61% a month, SMB 0.12%, HML 0.32%, intercept 1.21%. Shanken t-statistics are -2.0, 1.0 and 2.9 against plain ones of -2.4, 4.3 and 13.5. Estimated betas make the plain standard errors far too small. Cross-sectional R-squared is 0.66.

## Where it breaks
- **The correction is conservative:** the family of 11 counts the raw-IC variants and H6, which are not independent hypotheses. With six, low volatility and idiosyncratic volatility would pass Holm. I kept the registry count, as the log says. Changing it after seeing the result would defeat the point.
- **By the log's abandon rules,** H2, H3, H4 and H5 are to be dropped (not significant after Holm). Recording that is a dated amendment, still to do.
- **IC significance is not tradability:** the three risk signals have significant IC and no decile spread. Costs come in week 8.
- **Inference rests on 142 in-sample months** with Newey-West errors at 3 lags. The holdout is untouched.
- **The half-life** is a model fit to a noisy curve, so treat it as indicative. Reversal's fit hit its bound and has no meaningful half-life.
- **H6 has no p-value** and counts as p = 1 in the correction. It is judged on the Sharpe comparison.
- **Asset-pricing caveats:** US data, a method exercise. The GRS p-value assumes normal, independent errors, and real returns have fat tails. The negative market price of risk is a known weakness of this portfolio set.
