# Project A hypothesis log




## 1. Research question

Do volatility-managed momentum, short-term reversal and low-risk signals earn a premium in Indian large and mid caps, after neutralizing market, size and sector exposure and after decay-aware trading costs? How stable is any premium across sub-periods and regimes?

In simple words, given the above 3 signal strategies, is there a pattern that generates a stable premium over Large and Mid cap Indian equities post statistically removing known exposures like market,size and sector and accounting for signal decay and associated trading costs thereby explaining the said pattern solely by that definitive signal if it exists.

## 2. Design choices fixed in advance

| Item | Decision | Why |
|---|---|---|
| Universe | At each month-end, the top 250 NSE-listed stocks ranked by average daily traded value over the past 6 months, with closing price of at least Rs 10 and at least 252 trading days of history. Uses only data up to that month-end. Names that later delist stay in while eligible. Thresholds are confirmed against data coverage before any returns are examined. | Approximates "large and mid caps" without index history. Traded value is a liquidity proxy for size, not market capitalisation, and the final note states this. A past-only rule avoids lookahead, and keeping delisted names limits survivorship bias. The 252-day minimum is what 12-1 momentum needs. |
| Data | NSE daily prices (bhavcopy), corporate-action adjusted. No point-in-time fundamentals, so signals are price-based | State this limit in the final note |
| Sample window | Start: the first month-end with 12 months of clean history for the full panel. End: the latest complete month-end in the data. Exact dates (set at the coverage check on 2026-12-07, before any returns were looked at): raw data covers 2012-01-02 to 2026-12-04. First month-end is 2013-01-31, the first after the 252nd trading day (2013-01-07). Last month-end is 2026-11-30, the latest complete month. That gives 167 month-ends. With the 24-month untouched final period (2024-12-01 to 2026-11-30, about 14% of the sample), the in-sample period is 2013-01-31 to 2024-11-29. | Set by data availability, not by results, so no signal is favoured by the choice of window. Every signal uses the same sample. |
| Untouched final period | The last 24 months of the sample, not used for any choice of signal, window, parameter or threshold until the final test. Length is reviewed against the sample length at the coverage check, before any returns are looked at. | Needed for the validation step in week 9. It is the only clean out-of-sample check, and looking at it early would spoil it. |
| Rebalance frequency | Monthly. Signals are computed at the month-end close. Trades execute at the next trading day's close, and the holding return runs from that close to the next rebalance's trade close. | Monthly matches the standard literature and keeps costs manageable. The one-day lag means no trade uses a price that formed the signal, and it reduces bid-ask bounce in the 1-month reversal signal. Closes are cleaner than opens. |
| Neutralisation | Market beta, size (log average traded value) and sector, by cross-sectional regression each period | Makes sure a signal is not a known factor in disguise |
| Primary test | Mean monthly rank IC of the neutralised signal against next-month return, with a Newey-West t-statistic (3 lags). Fama-MacBeth coefficient is the secondary check. A signal passes if its Holm-adjusted p-value is below 0.05, using the registry's trial count at the time of reporting. | Rank IC is robust to outliers. Newey-West guards against autocorrelation in the monthly IC series. Using the registry count means the threshold already prices in every variant tried. |
| Costs | Half-spread plus square-root impact, shown as a sensitivity range | Reported net against gross |

## 3. Multiple-testing plan

- Every run of any signal, parameter or variant is one trial and gets a row in `trial_registry/`.
- Discarded variants count. Nothing is run unlogged.
- Adjusted p-values (Holm and Benjamini-Hochberg) use the registry's trial count at the time of reporting.
- Deflated Sharpe ratio uses the same count.
- Changes to this log after the first data look are allowed only as dated amendments in section 6. Never edit the original text.

## 4. Hypotheses

Fill in every field for every hypothesis before touching data. The definitions are the ones planned for weeks 5 and 6.

### H1: 12-1 momentum

- **Definition:** cumulative return from month t-12 to t-2, skipping month t-1.
- **Economic reason it might work:** Investors may underreact to news, so prices adjust gradually and trends persist for months. The most recent month is skipped because short-term reversal contaminates it. See Jegadeesh and Titman (1993); the skip-month reversal is documented in Jegadeesh (1990).
- **Expected sign of next-month return:** Positive (higher past return, higher next-month return).
- **Horizon:** Formation over months t-12 to t-2, hold 1 month, monthly rebalance.
- **Primary test and success threshold:** Neutralised mean monthly rank IC above 0 against next-month return, with a Newey-West t-statistic (3 lags) and a Holm-adjusted p-value below 0.05 (count from the registry, per section 2). In-sample period only.
- **What result makes me abandon it:** In-sample neutralised IC is wrong-signed or the Holm-adjusted p-value is 0.05 or more, or the net-of-cost long-short Sharpe ratio is 0 or below across the whole cost range (checked in week 8, once the cost model exists). Why: if the IC fails after correcting for all trials, the signal can't be told apart from luck, and a signal that only works before costs can't be traded.

### H2: 1-month reversal

- **Definition:** return over the most recent month, t-1 to t.
- **Economic reason:** Sharp one-month moves can overshoot, then partly revert as liquidity providers are compensated. Part of the measured effect is bid-ask bounce, which is a measurement effect, not an economic one. See Jegadeesh (1990).
- **Expected sign:** Negative (past-month winners fall back).
- **Horizon:** Formation over the past 1 month, hold 1 month, monthly rebalance.
- **Primary test and success threshold:** Neutralised mean monthly rank IC below 0 against next-month return, with a Newey-West t-statistic (3 lags) and a Holm-adjusted p-value below 0.05 (count from the registry, per section 2). In-sample period only.
- **What result makes me abandon it:** In-sample neutralised IC is wrong-signed or not significant after Holm adjustment, or net return is 0 or below at the low end of the cost range (checked in week 8). Why: reversal trades a lot, so costs can wipe it out, and a signal that only earns money on paper isn't a real premium.

### H3: low volatility

- **Definition:** standard deviation of daily returns over the past 60 trading days.
- **Economic reason:** Leverage-constrained investors overweight high-volatility stocks to reach higher returns, leaving them overpriced and low-volatility stocks cheap. See Frazzini and Pedersen (2014) for the leverage-constraint argument, which they make for beta.
- **Expected sign (return versus volatility):** Negative (higher volatility, lower return).
- **Horizon:** 60-trading-day volatility at the decision date, hold 1 month, monthly rebalance.
- **Primary test and success threshold:** Neutralised mean monthly rank IC below 0 against next-month return, with a Newey-West t-statistic (3 lags) and a Holm-adjusted p-value below 0.05 (count from the registry, per section 2). In-sample period only.
- **What result makes me abandon it:** In-sample neutralised IC is wrong-signed or not significant after Holm adjustment, or the effect disappears once beta is neutralised. Why: if it vanishes after neutralising beta, it was never a separate effect, just low beta under another name, and the research question asks for premiums after removing known exposures.

### H4: low beta

- **Definition:** 60-day market beta, shrunk toward 1, estimated with data up to the decision date only.
- **Economic reason:** Constrained investors seek market exposure through high-beta stocks instead of leverage, so high-beta stocks earn less than the CAPM predicts and low-beta stocks earn more. The beta is shrunk toward 1 because raw estimates are noisy. See Frazzini and Pedersen (2014).
- **Expected sign:** Negative (higher beta, lower return).
- **Horizon:** 60-day beta shrunk toward 1 at the decision date, hold 1 month, monthly rebalance.
- **Primary test and success threshold:** Neutralised mean monthly rank IC below 0 against next-month return, with a Newey-West t-statistic (3 lags) and a Holm-adjusted p-value below 0.05 (count from the registry, per section 2). In-sample period only.
- **What result makes me abandon it:** In-sample neutralised IC is wrong-signed or not significant after Holm adjustment once size and sector are also neutralised. Why: if beta stops working after size and sector are removed, it was a size or sector effect in disguise, not a beta effect.

### H5: idiosyncratic volatility

- **Definition:** standard deviation of residual returns after regressing on the market, over the past 60 trading days.
- **Economic reason:** Undiversified investors with a taste for lottery-like payoffs may overpay for stock-specific risk, and arbitrage limits make the mispricing persist because shorting volatile stocks is costly.- **Expected sign:** Negative (higher residual volatility, lower return).
- **Horizon:** 60-trading-day residual volatility at the decision date, hold 1 month, monthly rebalance.
- **Primary test and success threshold:** Neutralised mean monthly rank IC below 0 against next-month return, with a Newey-West t-statistic (3 lags) and a Holm-adjusted p-value below 0.05 (count from the registry, per section 2). In-sample period only.
- **What result makes me abandon it:** In-sample neutralised IC is wrong-signed or not significant after Holm adjustment, or it adds nothing beyond H3. Why: residual volatility is closely tied to total volatility, so if it adds nothing beyond H3, reporting it as its own finding would double-count one effect.

### H6: volatility-scaled momentum

- **Definition:** H1 scaled by the inverse of realised volatility estimated from data before the decision date only.
- **Economic reason:** Momentum's worst losses cluster after high-volatility periods, so scaling by past volatility should reduce crashes and improve the Sharpe ratio while leaving the mean return similar. See Barroso and Santa-Clara (2015) and Daniel and Moskowitz (2016).
- **Expected result relative to plain momentum:** Similar mean return, higher Sharpe ratio and smaller worst-month losses.
- **Horizon:** Same as H1 (formation over months t-12 to t-2, hold 1 month, monthly rebalance), scaled by past realised volatility only.
- **Primary test and success threshold:** The shared test (neutralised mean monthly rank IC above 0, Newey-West t with 3 lags, Holm-adjusted p-value below 0.05, in-sample only), plus the Sharpe ratio difference against H1 quoted with a standard error and a comparison of the worst months.
- **What result makes me abandon it:** It does not beat plain H1 on Sharpe ratio and worst-month loss in-sample. Why: scaling exists only to improve risk-adjusted returns, so without that payoff the extra complexity isn't justified.

## 5. Predictions on regimes and sub-periods

Before looking at the data, write what you expect:

- Which signals do you expect to be strongest or weakest in high-volatility periods? H2 (reversal) strongest, since liquidity demand rises and liquidity providers earn more (Jegadeesh, 1990, mechanism). H3 and H4 (low volatility, low beta) should lose least in market falls but may lag in sharp rebounds. H1 (plain momentum) weakest, suffering most in panic-type states (Daniel and Moskowitz, 2016), with H6 holding up better because scaling cuts exposure when volatility is high (Barroso and Santa-Clara, 2015). No strong view on H5. Definition of a high-volatility period: a month-end where trailing 60-trading-day volatility of the market index (the one used for beta) is above the median of its in-sample month-end values.
- When do you expect momentum to crash? In the months when the market rebounds sharply after a sustained fall, when past losers bounce hardest (Daniel and Moskowitz, 2016). The worst momentum months should cluster there, and the week 6 crash analysis will show whether they do. Definition of a sharp rebound: a month where the market index return is in the top decile of in-sample monthly market returns and the market fell over the prior 12 months. Uses market returns only.
- Do you expect any signal to have weakened over time, and why? Yes, the published signals (H1, H2, H3, H4) should be weaker in later sub-periods, since published effects tend to decay as more capital trades them (McLean and Pontiff) and many do not replicate (Hou, Xue and Zhang, 2020). No strong view on H5 or H6.

## 6. Amendments

Any change after the first data look is recorded here with a date and a reason. The original sections above stay unchanged.

| Date | Section changed | What changed and why | Trials affected |
|---|---|---|---|
| 2026-12-30 | 2 (Sample window) | The last in-sample decision date moves from 2024-11-29 to 2024-10-31. The forward return of a 2024-11-29 decision runs to about 2025-01-02, inside the untouched final period. The 2024-11-29 decision is an embargo month used by neither period. The final period itself (from 2024-12-01) is unchanged. | None: no signal had been run |
| 2026-12-30 | 4 (H6) | "Volatility-scaled" means portfolio-level scaling of the H1 long-short portfolio (Barroso and Santa-Clara, 2015). Ranks equal H1's, so the test is Sharpe ratio and worst months, not IC. Volatility window 126 days, 12% annual target, leverage cap 2. | None: no signal had been run |
