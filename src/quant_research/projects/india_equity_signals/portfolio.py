"""Portfolio construction: signal combination, risk model, cost model, constrained optimiser,
partial-adjustment trading rule and a backtest loop. Spec: docs/specs/portfolio.md.

Weights are fractions of capital, long positive and short negative. Costs are fractions of capital
too. cvxpy solves the optimisation problems with the Clarabel solver.
"""
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy import stats

from quant_research.projects.india_equity_signals import evaluation as ev
from quant_research.projects.india_equity_signals import signals as sig

SIGNALS = list(sig.ORIENTATION)
CAPITAL = 1e9            # Rs 100 crore
SPREAD_BPS = 10.0        # quoted spread; the half-spread is half of it
IMPACT = 1.0             # square-root impact coefficient
IC_LAG = 2               # decisions whose return window has not ended are not yet known
MIN_IC_MONTHS = 24
IC_FLOOR = 0.005
FEASIBLE = 1e-9


@dataclass(frozen=True)
class Limits:
    gross: float = 2.0          # sum of |w|, up to 100% long and 100% short
    cap: float = 0.02           # per-name limit
    beta: float = 0.05          # |portfolio beta|
    sector: float = 0.02        # |net weight| of each sector
    annual_vol: float = 0.10    # ex-ante volatility
    turnover: float = 1.0       # sum of |w - w0|, two-way


@dataclass
class MonthData:
    """Everything the optimiser needs about one decision date."""
    date: pd.Timestamp
    names: pd.Index
    alpha: np.ndarray       # expected return over the month
    cov: np.ndarray         # monthly covariance
    beta: np.ndarray
    sector: np.ndarray
    sigma: np.ndarray       # daily volatility
    adv: np.ndarray         # average daily traded value, rupees
    fwd: np.ndarray         # realised forward return


@dataclass
class BacktestResult:
    table: pd.DataFrame     # one row per month: gross, cost, net, turnover, status, max_violation
    weights: list           # one Series of weights per month, indexed by name


# ------------------------------------------------------------------- cost model

def trade_cost(dw, sigma, adv, spread_bps: float = SPREAD_BPS, impact: float = IMPACT,
               capital: float = CAPITAL, multiplier: float = 1.0) -> float:
    """Cost, as a fraction of capital, of trading dw (fractions of capital) in each name.

    Half the quoted spread on every rupee traded, plus square-root impact: a trade of q rupees
    moves the price by impact * sigma * sqrt(q / adv) per rupee, so it costs
    impact * sigma * sqrt(capital / adv) * |dw| ** 1.5 as a fraction of capital.
    """
    dw = np.abs(np.asarray(dw, dtype=float))
    linear = spread_bps / 1e4 / 2.0 * dw.sum()
    impact_cost = (impact * np.asarray(sigma) * np.sqrt(capital / np.asarray(adv)) * dw ** 1.5).sum()
    return float(multiplier * (linear + impact_cost))


def cost_expression(dw, sigma, adv, spread_bps: float = SPREAD_BPS, impact: float = IMPACT,
                    capital: float = CAPITAL, multiplier: float = 1.0):
    """The same cost as a convex cvxpy expression."""
    coef = impact * np.asarray(sigma) * np.sqrt(capital / np.asarray(adv))
    return multiplier * (spread_bps / 1e4 / 2.0 * cp.norm1(dw)
                         + coef @ cp.power(cp.abs(dw), 1.5))


# -------------------------------------------------------------------- risk model

def ledoit_wolf(x: np.ndarray) -> tuple:
    """Covariance shrunk toward a scaled identity, with the Ledoit and Wolf (2004) intensity.

    x is observations by variables. Returns the covariance and the shrinkage intensity.
    """
    t, p = x.shape
    centred = x - x.mean(axis=0)
    sample = centred.T @ centred / t
    m = np.trace(sample) / p
    d2 = ((sample - m * np.eye(p)) ** 2).sum() / p
    if d2 <= 0:
        return sample, 0.0
    norms = (centred ** 2).sum(axis=1)
    b2 = ((norms ** 2).sum() - t * (sample ** 2).sum()) / (t ** 2 * p)
    delta = min(max(b2, 0.0), d2) / d2
    return (1.0 - delta) * sample + delta * m * np.eye(p), float(delta)


# ------------------------------------------------------------ signal combination

def rank_normal(values: pd.Series) -> pd.Series:
    """Inverse normal of the mid-rank, so scores look standard normal. Missing stays missing."""
    rank = values.rank()
    return pd.Series(stats.norm.ppf((rank - 0.5) / rank.notna().sum()), index=values.index)


def signal_scores(frame: pd.DataFrame, signals=None) -> pd.DataFrame:
    """Rank-normal score of each oriented neutralised signal within each month.

    frame has month_end and the neutralised columns name_n. Orientation makes a higher score
    mean a higher expected return.
    """
    signals = SIGNALS if signals is None else signals
    out = pd.DataFrame(index=frame.index, columns=signals, dtype=float)
    for name in signals:
        oriented = sig.ORIENTATION[name] * frame[f"{name}_n"]
        out[name] = oriented.groupby(frame["month_end"]).transform(rank_normal)
    return out


def expanding_ic_mean(ic: pd.DataFrame, lag: int = IC_LAG,
                      min_months: int = MIN_IC_MONTHS) -> pd.DataFrame:
    """Expanding mean of each IC column as known at each decision, one row per decision.

    The return window of decision m ends on the trade day after the next month-end, so at
    decision d only decisions up to `lag` rows earlier are fully known. Missing until
    min_months of them exist.
    """
    return ic.expanding(min_periods=min_months).mean().shift(lag)


def combination_weights(mean_ic: pd.Series) -> pd.Series:
    """Weights proportional to the positive part of each signal's mean IC, summing to one.
    All zero if no signal has a positive IC, and missing if any IC is not yet known."""
    if mean_ic.isna().any():
        return pd.Series(np.nan, index=mean_ic.index)
    positive = mean_ic.clip(lower=0.0)
    total = positive.sum()
    return positive / total if total > 0 else positive * 0.0


def combine(scores: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Weighted sum of the scores. A name with any score missing has no combined score."""
    return (scores[weights.index] * weights).sum(axis=1, skipna=False)


def ic_scale(ic: pd.Series, lag: int = IC_LAG, min_months: int = MIN_IC_MONTHS,
             floor: float = IC_FLOOR) -> pd.Series:
    """Expected IC to scale alphas by: the lagged expanding mean IC, floored."""
    return ic.expanding(min_periods=min_months).mean().shift(lag).clip(lower=floor)


# ------------------------------------------------------------------ constraints

def check_constraints(w, month: MonthData, w0, limits: Limits, check_turnover: bool = True) -> dict:
    """How far each constraint is violated (0 when it holds)."""
    w, w0 = np.asarray(w, dtype=float), np.asarray(w0, dtype=float)
    nets = [abs(w[month.sector == s].sum()) for s in np.unique(month.sector)]
    report = {
        "dollar_neutral": abs(w.sum()),
        "gross": max(0.0, np.abs(w).sum() - limits.gross),
        "position_cap": max(0.0, np.abs(w).max() - limits.cap),
        "beta": max(0.0, abs(month.beta @ w) - limits.beta),
        "sector": max(0.0, max(nets) - limits.sector),
        "risk": max(0.0, float(np.sqrt(max(w @ month.cov @ w, 0.0) * 12)) - limits.annual_vol),
    }
    if check_turnover:
        report["turnover"] = max(0.0, np.abs(w - w0).sum() - limits.turnover)
    return report


def _constraints(w, month: MonthData, limits: Limits, w0=None):
    """The cvxpy constraints. w0 is given only when the turnover limit applies."""
    n = len(month.names)
    chol = np.linalg.cholesky(month.cov + 1e-12 * np.eye(n))
    cons = [
        cp.sum(w) == 0,
        cp.norm1(w) <= limits.gross,
        cp.abs(w) <= limits.cap,
        cp.abs(month.beta @ w) <= limits.beta,
        cp.norm(chol.T @ w) <= limits.annual_vol / np.sqrt(12.0),
    ]
    for s in np.unique(month.sector):
        cons.append(cp.abs(cp.sum(w[np.where(month.sector == s)[0]])) <= limits.sector)
    if w0 is not None:
        cons.append(cp.norm1(w - w0) <= limits.turnover)
    return cons


def _solve(problem) -> bool:
    try:
        problem.solve(solver=cp.CLARABEL)
    except (cp.error.SolverError, ValueError):
        return False
    return problem.status in ("optimal", "optimal_inaccurate")


# ---------------------------------------------------------------------- optimiser

def _solve_aim(month: MonthData, limits: Limits) -> tuple:
    w = cp.Variable(len(month.names))
    problem = cp.Problem(cp.Maximize(month.alpha @ w), _constraints(w, month, limits))
    if _solve(problem):
        return w.value, "optimal"
    return np.zeros(len(month.names)), "no_trade"


def solve_aim(month: MonthData, limits: Limits) -> np.ndarray:
    """The aim portfolio: best expected return under every constraint except turnover, with no
    trading cost. Flat if the problem cannot be solved."""
    return _solve_aim(month, limits)[0]


def solve_one_period(month: MonthData, w0, limits: Limits, multiplier: float = 1.0,
                     first: bool = False, spread_bps: float = SPREAD_BPS,
                     impact: float = IMPACT, capital: float = CAPITAL) -> tuple:
    """Maximise expected return net of trading cost from w0, subject to every constraint.

    Returns (weights, status). The turnover limit is skipped at the first rebalance. If the
    problem is infeasible the turnover limit is dropped and the status is "relaxed_turnover". If
    it still cannot be solved the previous weights are kept and the status is "no_trade".
    """
    w0 = np.asarray(w0, dtype=float)
    attempts = [("optimal", None if first else w0)]
    if not first:
        attempts.append(("relaxed_turnover", None))
    for status, turnover_anchor in attempts:
        w = cp.Variable(len(month.names))
        cost = cost_expression(w - w0, month.sigma, month.adv, spread_bps, impact, capital,
                               multiplier)
        problem = cp.Problem(cp.Maximize(month.alpha @ w - cost),
                             _constraints(w, month, limits, turnover_anchor))
        if _solve(problem):
            return w.value, status
    return w0.copy(), "no_trade"


# -------------------------------------------------------------------- trading rule

def trading_rate(multiplier: float) -> float:
    """Share of the way to the aim portfolio to trade: 1 with no cost, falling as costs rise."""
    return 1.0 / (1.0 + multiplier)


def _project(month: MonthData, target, limits: Limits) -> np.ndarray:
    """The nearest portfolio (least squares) that satisfies every constraint but turnover.
    A target that already satisfies them is returned unchanged."""
    target = np.asarray(target, dtype=float)
    if max(check_constraints(target, month, target, limits, check_turnover=False).values()) \
            <= FEASIBLE:
        return target
    w = cp.Variable(len(month.names))
    problem = cp.Problem(cp.Minimize(cp.sum_squares(w - target)), _constraints(w, month, limits))
    return w.value if _solve(problem) else target


def _trade_partway(month: MonthData, w0, limits: Limits, multiplier: float,
                   rate=None) -> tuple:
    aim, status = _solve_aim(month, limits)
    if status != "optimal":
        return np.asarray(w0, dtype=float).copy(), status
    w0 = np.asarray(w0, dtype=float)
    share = trading_rate(multiplier) if rate is None else rate
    blend = w0 + share * (aim - w0)
    return _project(month, blend, limits), "optimal"


def trade_partway(month: MonthData, w0, limits: Limits, multiplier: float = 1.0,
                  rate=None) -> np.ndarray:
    """Move from w0 toward the aim portfolio by trading_rate(multiplier) of the distance (or by
    rate, if given, independent of the cost level), then project onto the constraints (the blend
    of two feasible portfolios already is feasible, but names that left the universe can break
    that for w0)."""
    return _trade_partway(month, w0, limits, multiplier, rate)[0]


# ----------------------------------------------------------------------- backtest

def _trades(months, weights):
    """Per month: trades in current names and forced exits of names that left, with the
    volatility and traded value to charge them at (the last known for exits)."""
    previous = pd.Series(dtype=float)
    info = {}
    for month, w in zip(months, weights):
        w0 = previous.reindex(month.names).fillna(0.0).to_numpy()
        gone = previous.index.difference(month.names)
        exit_dw = -previous.reindex(gone).to_numpy()
        exit_sigma = np.array([info[name][0] for name in gone])
        exit_adv = np.array([info[name][1] for name in gone])
        yield (w.to_numpy() - w0, month.sigma, month.adv, exit_dw, exit_sigma, exit_adv, w0)
        info.update({name: (s, a) for name, s, a in zip(month.names, month.sigma, month.adv)})
        previous = w


def _month_cost(trade, **cost):
    dw, sigma, adv, exit_dw, exit_sigma, exit_adv, _ = trade
    return (trade_cost(dw, sigma, adv, **cost)
            + (trade_cost(exit_dw, exit_sigma, exit_adv, **cost) if len(exit_dw) else 0.0))


def run_backtest(months, method: str, limits: Limits = None, multiplier: float = 1.0,
                 spread_bps: float = SPREAD_BPS, impact: float = IMPACT,
                 capital: float = CAPITAL, rate=None) -> BacktestResult:
    """Walk through the months in order with either the one-period optimiser ("optimiser") or
    the partial-adjustment rule ("rule"). Each month starts from the previous month's weights,
    with names that left the universe closed (and charged). rate fixes the share of the way to
    the aim that the rule trades, whatever the cost level; it applies to the rule only."""
    if rate is not None and method != "rule":
        raise ValueError("rate only applies to the trading rule")
    limits = Limits() if limits is None else limits
    cost_args = {"spread_bps": spread_bps, "impact": impact, "capital": capital}
    weights, statuses = [], []
    previous = pd.Series(dtype=float)
    for k, month in enumerate(months):
        w0 = previous.reindex(month.names).fillna(0.0).to_numpy()
        if method == "optimiser":
            w, status = solve_one_period(month, w0, limits, multiplier, first=(k == 0),
                                         **cost_args)
        elif method == "rule":
            w, status = _trade_partway(month, w0, limits, multiplier, rate)
        else:
            raise ValueError(f"unknown method {method!r}")
        previous = pd.Series(w, index=month.names)
        weights.append(previous)
        statuses.append(status)

    rows = []
    for k, (month, w, status, trade) in enumerate(zip(months, weights, statuses,
                                                      _trades(months, weights))):
        dw, _, _, exit_dw, _, _, w0 = trade
        gross = float(w.to_numpy() @ month.fwd)
        cost = _month_cost(trade, multiplier=multiplier, **cost_args)
        turnover_applies = method == "optimiser" and status == "optimal" and k > 0
        violation = max(check_constraints(w.to_numpy(), month, w0, limits,
                                          check_turnover=turnover_applies).values())
        rows.append({"date": month.date, "gross": gross, "cost": cost, "net": gross - cost,
                     "turnover": 0.5 * (np.abs(dw).sum() + np.abs(exit_dw).sum()),
                     "status": status, "max_violation": violation})
    return BacktestResult(pd.DataFrame(rows).set_index("date"), weights)


def reprice(result: BacktestResult, months, spread_bps_grid=(5, 10, 20),
            impact_grid=(0.5, 1.0, 1.5), capital: float = CAPITAL) -> pd.DataFrame:
    """Charge fixed weights under a grid of cost assumptions (no re-optimisation).

    One row per (spread, impact): net Sharpe ratio with its standard error and the mean cost in
    basis points of capital per month.
    """
    trades = list(_trades(months, result.weights))
    gross = result.table["gross"].to_numpy()
    rows = []
    for spread in spread_bps_grid:
        for impact in impact_grid:
            cost = np.array([_month_cost(t, spread_bps=spread, impact=impact, capital=capital)
                             for t in trades])
            sharpe = ev.sharpe_with_se(pd.Series(gross - cost))
            rows.append({"spread_bps": spread, "impact": impact, "net_sharpe": sharpe["sharpe"],
                         "net_se": sharpe["se"], "mean_cost_bps": float(cost.mean() * 1e4)})
    return pd.DataFrame(rows)
