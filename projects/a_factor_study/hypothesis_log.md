# Project A hypothesis log




## 1. Research question

Do volatility-managed momentum, short-term reversal and low-risk signals earn a premium in Indian large and mid caps, after neutralizing market, size and sector exposure and after decay-aware trading costs? How stable is any premium across sub-periods and regimes?

In simple words, given the above 3 signal strategies, is there a pattern that generates a stable premium over Large and Mid cap Indian equities post statistically removing known exposures like market,size and sector and accounting for signal decay and associated trading costs thereby explaining the said pattern solely by that definitive signal if it exists.

## 2. Design choices fixed in advance

| Item | Decision | Why |
|---|---|---|
| Universe | [for example: NSE large and mid caps, defined by a past-only liquidity or market-cap rule] | [YOUR ANSWER] |
| Data | NSE daily prices (bhavcopy), corporate-action adjusted. No point-in-time fundamentals, so signals are price-based | State this limit in the final note |
| Sample window | [start date to end date, set by data availability, not by results] | [YOUR ANSWER] |
| Untouched final period | [for example: the last 2 years, not used for any choice of signal, window or parameter until the final test] | Needed for the validation step in week 9 |
| Rebalance frequency | [for example: monthly, at month-end close, trade at the next open or close] | [YOUR ANSWER] |
| Neutralisation | Market beta, size (log average traded value) and sector, by cross-sectional regression each period | Makes sure a signal is not a known factor in disguise |
| Primary test | [for example: mean monthly rank IC of the neutralised signal, with Newey-West t-statistic; and Fama-MacBeth coefficient] | [YOUR ANSWER] |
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
- **Economic reason it might work:** [YOUR ANSWER: why would prices keep moving in the same direction?]
- **Expected sign of next-month return:** [positive / negative / unsure]
- **Your prior on strength in India, and why:** [YOUR ANSWER]
- **Horizon:** [formation window and holding period]
- **Primary test and success threshold:** [for example: neutralised mean rank IC above 0 with Newey-West t above X after Holm adjustment]
- **What result makes me abandon it:** [YOUR ANSWER, specific]

### H2: 1-month reversal

- **Definition:** return over the most recent month, t-1 to t.
- **Economic reason:** [YOUR ANSWER: for example liquidity provision, overreaction]
- **Expected sign:** [YOUR ANSWER]
- **Prior on strength in India:** [YOUR ANSWER]
- **Horizon:** [YOUR ANSWER]
- **Primary test and success threshold:** [YOUR ANSWER]
- **What result makes me abandon it:** [YOUR ANSWER]

### H3: low volatility

- **Definition:** standard deviation of daily returns over the past 60 trading days.
- **Economic reason:** [YOUR ANSWER: for example leverage constraints, lottery preferences]
- **Expected sign (return versus volatility):** [YOUR ANSWER]
- **Prior on strength in India:** [YOUR ANSWER]
- **Horizon:** [YOUR ANSWER]
- **Primary test and success threshold:** [YOUR ANSWER]
- **What result makes me abandon it:** [YOUR ANSWER]

### H4: low beta

- **Definition:** 60-day market beta, shrunk toward 1, estimated with data up to the decision date only.
- **Economic reason:** [YOUR ANSWER]
- **Expected sign:** [YOUR ANSWER]
- **Prior on strength in India:** [YOUR ANSWER]
- **Horizon:** [YOUR ANSWER]
- **Primary test and success threshold:** [YOUR ANSWER]
- **What result makes me abandon it:** [YOUR ANSWER]

### H5: idiosyncratic volatility

- **Definition:** standard deviation of residual returns after regressing on the market, over the past 60 trading days.
- **Economic reason:** [YOUR ANSWER]
- **Expected sign:** [YOUR ANSWER]
- **Prior on strength in India:** [YOUR ANSWER]
- **Horizon:** [YOUR ANSWER]
- **Primary test and success threshold:** [YOUR ANSWER]
- **What result makes me abandon it:** [YOUR ANSWER]

### H6: volatility-scaled momentum

- **Definition:** H1 scaled by the inverse of realised volatility estimated from data before the decision date only.
- **Economic reason:** [YOUR ANSWER: why would scaling by past volatility help?]
- **Expected result relative to plain momentum:** [for example: higher Sharpe ratio, smaller crashes, similar mean]
- **Prior on strength in India:** [YOUR ANSWER]
- **Horizon:** [YOUR ANSWER]
- **Primary test and success threshold:** [YOUR ANSWER]
- **What result makes me abandon it:** [YOUR ANSWER]

## 5. Predictions on regimes and sub-periods

Before looking at the data, write what you expect:

- Which signals do you expect to be strongest or weakest in high-volatility periods? [YOUR ANSWER]
- When do you expect momentum to crash? [YOUR ANSWER]
- Do you expect any signal to have weakened over time, and why? [YOUR ANSWER]

## 6. Amendments

Any change after the first data look is recorded here with a date and a reason. The original sections above stay unchanged.

| Date | Section changed | What changed and why | Trials affected |
|---|---|---|---|
| | | | |
