# Spec: Project A portfolio construction, trading rule and costs (week 8)

Module: `src/quant_research/projects/india_equity_signals/portfolio.py` (proposed)
Tests: `tests/test_portfolio.py`
Written before the code. Every number marked "fixed here" was chosen on 2026-12-30 before any
portfolio was built, and none is tuned on results. Changing one later is a dated amendment in the
hypothesis log and any variant run counts as a trial. The solver is cvxpy (installed in QR_FY27).

## Purpose
Turn the five neutralised signals into a portfolio that could be traded, and report it net of
costs: combine the signals, pick weights with a constrained optimiser, move toward the target
gradually when trading is costly, and subtract a cost model.

## Inputs
- `signals` (after `neutralise_signals`): month_end, isin, avg_traded_value, the five signals, the neutralised `name_n` columns, `sector`, `beta_60d`, `vol_60d`, `fwd_ret`.
- `returns`: daily adjusted returns, for the risk model.
- Only in-sample decisions are used (2013-01-31 to 2024-10-31). The portfolio simulation starts at the first decision with 24 months of known IC history (2015-02), so every variant has the same sample.

## Timeline
The same as the signals. Decide at month-end d using data up to d, trade at the next market day's close, hold to the next month's trade day. The return of weights w is `sum(w * fwd_ret)`. Weights are fractions of capital, long positive and short negative.

## 1. Signal combination
- **Score:** for each signal k and date d, the cross-sectional rank-normal score of the oriented neutralised signal: orientation times `name_n`, ranked among valid names, `Phi^-1((rank - 0.5) / n)`. A name with any of the five scores missing is not tradable that month. A month needs at least 100 tradable names.
- **Equal-weight combination (the benchmark):** the average of the five scores.
- **IC-weighted combination:** weights proportional to `max(mean IC_k, 0)`, summing to one, where mean IC_k is the average of signal k's monthly oriented neutralised rank IC over the months whose forward return is **fully known at d**. A decision m has its return window end on the trade day after month-end m + 1, so at d only decisions up to two month-ends earlier qualify. Expanding window, past data only, at least 24 months. If every weight is zero the combined score is zero and the portfolio is held flat that month.
- **Alpha:** `alpha_i = ic_scale * sigma_i * score_i`, with sigma_i the 60-day daily volatility times sqrt(21), and ic_scale the expanding mean IC (floored at 0.005) of the equal-weight combined score over the months known at d. The same ic_scale is used for both combinations.

## 2. Risk model (fixed here)
Daily returns of the tradable names over the 252 market days ending d (a missing day is a zero return, and a name needs at least 200 valid days). Sample covariance shrunk toward a scaled identity with the Ledoit and Wolf (2004) intensity, written in numpy, scaled by 21 to monthly.

## 3. One-period optimiser (cvxpy)
Choose weights w for the tradable names, given the previous weights w0:

`maximise  alpha'w - cost(w - w0)`

subject to (all fixed here):
- dollar neutral: `sum(w) = 0`
- gross exposure: `sum(|w|) <= 2` (up to 100% long and 100% short)
- position limit: `|w_i| <= 0.02`
- beta neutral: `|sum(beta_i * w_i)| <= 0.05`
- sector neutral: for each sector (Unclassified included), `|net weight| <= 0.02`
- risk limit: `w' Sigma w <= (0.10)^2 / 12` (10% annual ex-ante volatility)
- turnover limit: `sum(|w - w0|) <= 1.0` (at most 50% one-way), not applied at the first rebalance.

**Infeasibility is handled explicitly.** The solve status is recorded each month:
1. `optimal`: solved with every constraint.
2. `relaxed_turnover`: infeasible, so the turnover limit is dropped and the problem solved again.
3. `no_trade`: still infeasible or the solver fails. The previous weights are carried over for names that are still tradable, names that left the universe are closed at zero, and the month is flagged.
The report counts each status.

## 4. Trading rule (Garleanu and Pedersen idea)
- **Aim portfolio:** the solution of the optimiser with zero cost and no turnover limit, so with the other constraints.
- **Rule:** `w = w0 + rho * (aim - w0)`, rho = `1 / (1 + m)`, where m is the cost multiplier (m = 1 is the baseline cost model, m = 0 is no cost). At baseline rho = 0.5; with zero cost rho = 1 and the rule trades fully to the aim.
- **Feasibility:** the constraint sets are convex, so the blend satisfies them whenever w0 does. Names that leave the universe force w0 to change, so after blending the result is projected onto the constraint set (least-squares distance), which leaves a feasible blend unchanged.

## 5. Cost model (fixed here)
For a trade of dw_i (a fraction of capital) in name i, cost as a fraction of capital:

`cost_i = (s / 2) * |dw_i| + Y * sigma_i * sqrt(C / V_i) * |dw_i|^1.5`

- `s` is the quoted spread as a fraction (the half-spread is s / 2), baseline s = 10 bps.
- `Y` is the impact coefficient, baseline 1.0.
- `sigma_i` is daily volatility, `V_i` is average daily traded value in rupees (`avg_traded_value`), `C` is capital, fixed at Rs 100 crore (1e9).
- The square-root law says the price impact per rupee is `Y * sigma * sqrt(q / V)`; times the traded amount q = |dw| * C this gives the 1.5 power above.
- **Sensitivity range (reported, not selected):** s in {5, 10, 20} bps and Y in {0.5, 1.0, 1.5}, nine combinations. The multiplier m scales both terms together.
- **Not modelled:** brokerage, taxes and stamp duty, borrow cost, and the fact that shorting stocks in India's cash segment is not directly possible, so the strategy is a research portfolio and a real version would use futures.

## 6. Variants and trials (fixed here)
Three portfolio variants are tested on the in-sample decisions, at baseline costs. Each is one trial in the registry:
- A: equal-weight combination with the one-period optimiser (the benchmark).
- B: IC-weighted combination with the one-period optimiser.
- C: IC-weighted combination with the trading rule.
The cost grid and the trading-rate sensitivity are reported but never used to pick a variant, so they are not trials. **The registry count goes from 11 to 14.** Momentum's Holm-adjusted p-value rises with it (0.0027 times m), so it passes only while m is 18 or fewer. Every later trial spends from that budget.

## Reported
Per variant: gross and net annualised Sharpe ratios with standard errors, mean one-way turnover, mean cost in basis points a month, and the solve status counts. The nine-cell cost grid of net Sharpe for B and C: the weights stay fixed at the baseline-cost solution and only the cost
charged on them is re-priced for each cell, so the grid shows how much the result depends on the cost assumption and
does not re-optimise. A check that every constraint holds on every date.

## What would make it wrong
- **Lookahead in the weights or the scale:** Guard: the truncation and perturbation tests.
- **IC weights using returns not yet realised:** Guard: the two-month lag, tested explicitly.
- **A constraint silently violated:** Guard: a test that checks every constraint on every date of a simulated run.
- **Silent infeasibility:** Guard: explicit status, tested with a case that cannot be solved.
- **Costs that do not vanish at zero:** Guard: the zero-cost limit reproduces gross returns exactly.
- **A trading rule that is not the aim at zero cost:** Guard: rho = 1 recovers the aim, checked against a direct solve.

## Tests this spec requires
- Every constraint holds to tolerance on every date of a simulated run, for both the optimiser and the trading rule.
- With zero cost the trading rule equals the aim portfolio, and net returns equal gross returns exactly.
- Turnover falls as the cost multiplier rises (0, 0.5, 1, 2).
- Combination weights depend only on past data: truncating the data, or changing data after d, leaves them unchanged. IC weights use only months known at d, floor at zero, sum to one, and the burn-in and all-zero rules hold.
- The cost function matches a hand calculation and is convex, zero at zero trade.
- The Ledoit-Wolf covariance is symmetric and positive definite and its intensity lies in [0, 1].
- An infeasible month gives the right status and a feasible fallback, not an error.
- Net return is gross return minus cost each month.
- Three trials are logged and nothing else.
