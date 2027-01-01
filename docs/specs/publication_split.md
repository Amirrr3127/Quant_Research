# Spec: publication-date split (week 10)

Module: `validation.publication_split` in `src/quant_research/projects/india_equity_signals/validation.py`
Tests: `tests/test_validation.py`
Written before the code. The dates below are fixed here, on 2027-01-01, before the split was run.

## Purpose
McLean and Pontiff ask whether a signal's premium weakens after its paper is published, as more
capital trades it. Split each signal's in-sample months at the date of its paper, and compare the mean
neutralised rank IC before and after.

## Publication dates (fixed here)
| Signal | Paper | Fixed date | Notes |
|---|---|---|---|
| mom_12_1 | Jegadeesh and Titman (1993), Journal of Finance | 1993-03 | as cited in the hypothesis log |
| rev_1m | Jegadeesh (1990), Journal of Finance | 1990-07 | as cited in the log |
| vol_60d | Frazzini and Pedersen (2014), Journal of Financial Economics | 2014-01 | the paper the log cites for H3 |
| beta_60d | Frazzini and Pedersen (2014) | 2014-01 | as cited in the log |
| ivol_60d | Ang, Hodrick, Xing and Zhang (2006), Journal of Finance | 2006-02 | the log cites no paper for H5; this is the standard one, assumed |

The dates are from memory and should be checked against the papers. For the low-volatility and beta
signals an earlier paper exists (for example Ang et al., 2006, and Black, Jensen and Scholes, 1972). The
conclusion below is the same whichever date is used, because every candidate date except January 2014
is before the sample starts.
H6 ranks exactly as H1 does, so it has the same IC and is not split separately.

## Method
- Input: the monthly oriented neutralised rank IC of each signal over the in-sample decisions (2013-01-31 to 2024-10-31), as saved by `evaluate_signals` (`signal_ic_monthly.csv`).
- A decision is **before publication** if its month is earlier than the publication month, and **after** otherwise (the publication month itself counts as after).
- Per signal: the number of months before and after, the share of months after, the mean IC in each part, the difference (after minus before) and its standard error (Newey-West, 3 lags, each part separately, combined as the square root of the sum of squares).
- **A split is estimable only if both parts have at least 24 months.** Otherwise the row says why and reports no difference.
- **Not a trial:** it is a description of existing trials, like the sub-period report. Nothing is logged, and nothing is chosen from it.

## What it can and cannot say
The sample starts in January 2013. Every paper above except Frazzini and Pedersen (2014) was published before that, so for those signals the entire sample is after publication and the split cannot be made. For the two signals tied to the 2014 paper there are only 11 months before publication, too few to compare. So **the split is not estimable for any signal on this data.** What the table does say is that every premium measured here is a post-publication premium in India, so it already includes whatever decay publication caused, and the decay itself cannot be identified. The week 9 first-half against second-half check remains the only evidence on weakening over time.

## What would make it wrong
- **A wrong date:** the table is fixed here and checked against the papers.
- **Quoting a difference from a handful of months:** Guard: the 24-month rule.
- **Choosing the date after seeing the result:** Guard: the dates are fixed in this file.

## Tests this spec requires
- A signal published before the sample has all months after publication, zero before, and is not estimable with a note saying so.
- A split with enough months on both sides reports the means, the difference and a standard error that matches the Newey-West calculation on each part.
- The publication month counts as after.
- A split with too few months before is not estimable and the note gives the count.
- A signal with no IC data gets a row saying so, and the dates table covers exactly the five signals.
