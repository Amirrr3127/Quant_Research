# Spec: asset-pricing core (week 7, finance as code)

Module: `src/quant_research/mini_projects/asset_pricing/` (`ken_french.py`, `time_series.py`, `two_pass.py`, proposed)
Tests: `tests/test_asset_pricing.py`
Written before the code. This is a method exercise on the standard US data, not part of Project A.
Nothing here is a Project A trial and nothing is logged in the trial registry.

## Purpose
Learn and implement the three tools of cross-sectional asset-pricing tests, each checked against a
hand calculation or a simulation with a known answer:
1. **Time-series alphas and the Gibbons-Ross-Shanken (GRS) test.** Does a factor model leave
   pricing errors (alphas) on a set of test portfolios, jointly different from zero?
2. **Two-pass cross-sectional regressions with the Shanken correction.** What is each factor's
   price of risk, with standard errors that allow for the betas being estimated?
3. **A size check.** On data simulated from a known model with true alphas of zero, the GRS test
   should reject about 5% of the time at the 5% level.

## Data (Ken French data library, downloaded 2026-12-30)
Saved in `data/raw/ken_french/` (gitignored), each archive extracted into its own folder:
- `portfolios_25/csv/25_Portfolios_5x5.csv`: 25 portfolios formed on size and book-to-market (5 by 5).
- `factors_3/csv/F-F_Research_Data_Factors.csv`: Mkt-RF, SMB, HML and RF (monthly, then annual).

Parsing rules:
- **Portfolios:** use only the block headed "Average Value Weighted Returns -- Monthly", from the
  line after the column header to the first blank line. The file has seven more blocks (equal
  weighted, annual, firm counts, market caps and characteristics) that must not be read.
- **Factors:** use only the monthly block, from the column header to the blank line before the annual block.
- Rows are `YYYYMM`. Returns are in percent, so divide by 100. The values -99.99 and -999 mean missing.
- **Excess returns:** each portfolio's return minus RF. The factors Mkt-RF, SMB and HML are already excess returns.
- **Sample (fixed here):** 1963-07 to 2025-12, 750 months, the standard post-1963 window. Months with any missing value are dropped.

## 1. Time-series regressions and the GRS test
For each portfolio i, regress its monthly excess return on the K = 3 factors with an intercept:
`R_it = alpha_i + b_i' f_t + e_it` (OLS). Report alpha, betas, the t-statistic of alpha and R-squared.

GRS statistic (Gibbons, Ross and Shanken, 1989), for N portfolios, K factors, T months:

`F = ((T - N - K) / N) * (a' S^-1 a) / (1 + m' W^-1 m)`

with a the N alphas, S the residual covariance matrix divided by T (maximum likelihood), m the
vector of factor means and W the factor covariance matrix divided by T. Under the null of zero
alphas and normal, independent errors, F follows an F distribution with N and T - N - K degrees
of freedom. The p-value is the upper tail of that distribution. It needs T > N + K.

Reported: the statistic, its p-value, the mean absolute alpha and the largest absolute alpha t-statistic.

## 2. Two-pass cross-sectional regression (fixed here)
- **First pass:** the time-series regressions above give B, the N by K matrix of betas.
- **Second pass:** regress the N average excess returns on B with an intercept, by OLS:
  `mean(R_i) = lambda_0 + B_i' lambda + e_i`. lambda holds the K prices of risk, lambda_0 the average pricing error.
- **Standard errors:** the Shanken (1992) correction. With X = [1, B], the factor covariance
  Sigma_f (zero for the intercept), the residual covariance Sigma and c = 1 + lambda' Sigma_f^-1 lambda:
  `Var(lambda_hat) = (1 / T) * [ c * (X'X)^-1 X' Sigma X (X'X)^-1 + Sigma_f* ]`
  where Sigma_f* is Sigma_f padded with a zero row and column for the intercept. The plain
  standard errors, `(1 / T) * A Sigma A'` with A = (X'X)^-1 X', treat the betas as known and
  ignore the sampling error of the factors, and are reported alongside. By construction they
  are never larger than the Shanken ones.
- Reported: lambda, both sets of t-statistics, and the cross-sectional R-squared.

## 3. Size check (fixed here)
- Simulate T = 240 months of K = 3 normal factors with the sample means and covariance of the
  real factors, and N = 25 portfolios `R = B f + e` with normal errors, zero alphas, and betas and
  error covariance of the right size. Run the GRS test on each of 4,000 simulated samples
  (the rejection rate then has a standard error of about 0.35 points, so the 4% to 6% band is
  about three standard errors wide).
- Under the true null the rejection rate at the 5% level must be between 4% and 6%.
- Power check: with every alpha set to 0.5% a month the rejection rate must be above 90%.

## What would make it wrong
- **Reading the wrong block of the file:** equal-weighted or annual returns instead of
  value-weighted monthly. Guard: a test on a small synthetic file with all the block types.
- **Percent not converted, or missing codes left in:** Guard: parsing tests.
- **Raw returns instead of excess returns:** Guard: a test that subtracts RF.
- **A GRS formula slip:** Guard: with one portfolio and one factor the statistic must equal the square of the OLS t-statistic of alpha, plus a hand-built matrix calculation.
- **Shanken correction omitted or wrong:** Guard: simulation, where the corrected standard error must match the sampling spread of lambda across repeated samples.

## Tests this spec requires
- **Parsing:** only the value-weighted monthly block, percent to decimal, missing codes to NaN, dates to month periods, excess returns, and the sample window.
- **OLS alphas and betas** recover known values from simulated data and match a plain numpy fit.
- **GRS** equals the squared alpha t-statistic when N = 1, equals a hand-built matrix calculation, and has the right degrees of freedom and p-value. It refuses T <= N + K.
- **Two-pass lambda** recovers a known price of risk on simulated data. The Shanken standard error matches the simulated spread of lambda within 15%.
- **Size and power** as in section 3.
- **Real data (not a pass/fail test):** the report prints the GRS statistic and p-value for the 25 portfolios against the three-factor model.
