# Week 8 note: combination, optimiser, trading rule and costs

## What I built
- **Spec** `docs/specs/portfolio.md`, written before the code with every parameter fixed in advance. **Code** `portfolio.py` and `SignalStudy.build_portfolios()`.
- **Combination:** rank-normal scores of the five oriented neutralised signals. The benchmark averages them. The IC-weighted version weights by `max(mean IC, 0)`, using only decisions whose forward return is fully known (two month-ends back, at least 24 months).
- **Optimiser (cvxpy):** maximise expected return net of trading cost, subject to dollar neutrality, 200% gross exposure, a 2% cap per name, beta within ±0.05, each sector within ±2%, 10% ex-ante volatility and a 50% one-way turnover limit. Alpha is IC scale times monthly volatility times score. The covariance is Ledoit-Wolf on 252 days, written in numpy. Infeasible months are relaxed (turnover limit) and then held, with the status recorded.
- **Trading rule:** move toward the zero-cost aim portfolio at rate 1/(1 + m), m being the cost multiplier, and project back onto the constraints. At zero cost it equals the aim exactly.
- **Cost model:** half the quoted spread (10 bps) plus square-root impact, a 1.5 power of the trade, on Rs 100 crore of capital. Reported also over spreads of 5, 10 and 20 bps and impact of 0.5, 1.0 and 1.5 by re-pricing fixed weights.
- **Three variants, three trials:** A equal weight with the optimiser, B IC-weighted with the optimiser, C IC-weighted with the trading rule. The registry count is now 14.

## What the tests show
383 tests pass (the cvxpy tests need the QR_FY27 environment). On every date of every run all constraints hold, for both methods. With zero cost the trading rule equals the aim and net equals gross exactly. Turnover falls as the cost level rises. IC weights use only past data and floor at zero. The cost function matches a hand calculation, is convex, and the cvxpy and numeric versions agree. Ledoit-Wolf matches the published formula.

Results, in-sample, 117 months (2015-02 to 2024-10), all 351 solves optimal:
- **Net Sharpe (standard error 0.32):** A 0.07, B 0.19, C 0.03. None is distinguishable from zero or from the others.
- **Gross Sharpe:** A 0.24, B 0.31, C 0.57.
- **Turnover and cost:** A 19% and 11.6 bps a month, B 15% and 9.2, C 48% and 36.6.
- **Cost sensitivity:** B's net Sharpe is 0.12 to 0.25 over the nine cost cells. C's runs from +0.30 to -0.28.

## Where it breaks
- **The result is inconclusive:** a standard error of 0.32 on 117 months cannot separate the variants or show any is above zero.
- **The trading rate was fixed at 0.5 in advance and not tuned.** The finding is that this rule at this rate costs too much, not that partial adjustment fails. The optimiser's advantage is that it knows costs.
- **Costs are assumptions:** the spread, impact coefficient and capital are not calibrated to Indian market data. Taxes, brokerage and borrowing are missing, and shorting stocks in India's cash segment is not directly possible, so a real version would use futures.
- **All five signals are combined, though only momentum passed Holm.** That follows the plan's combination step, but momentum alone may do as well.
- **Sector neutrality rests on a snapshot sector list**, with an Unclassified group. The risk model is a shrunk sample covariance, with no factor model.
- **Trial budget:** the registry is at 14. Momentum's Holm-adjusted p-value (0.038 at this count) stays below 0.05 only while the family is 18 or fewer.
- **In-sample only.** Walk-forward evaluation with an embargo is week 9, and the holdout is untouched.
