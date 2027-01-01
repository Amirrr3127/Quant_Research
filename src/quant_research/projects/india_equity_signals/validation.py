"""Validation and overfitting statistics: the walk-forward audit, folds, the deflated Sharpe ratio,
the probability of backtest overfitting, Sharpe differences, and sub-period and regime stability.

Spec: docs/specs/validation.md. All inputs are monthly return series of strategies that are already
trials in the registry. Nothing here logs a trial.
"""
import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats

from quant_research.common import trial_registry
from quant_research.projects.india_equity_signals import evaluation as ev
from quant_research.projects.india_equity_signals import inference
from quant_research.projects.india_equity_signals import signals as sig

EMBARGO_MONTHS = 2          # the return window of a decision ends after the next month-end
N_FOLDS = 5
N_BLOCKS = 10
MIN_MONTHS = 12             # fewer months than this and a Sharpe ratio is not quoted

# Publication months of the paper behind each signal, fixed in docs/specs/publication_split.md.
PUBLICATION_DATES = {
    "mom_12_1": "1993-03",   # Jegadeesh and Titman (1993)
    "rev_1m": "1990-07",     # Jegadeesh (1990)
    "vol_60d": "2014-01",    # Frazzini and Pedersen (2014), as cited in the log
    "beta_60d": "2014-01",   # Frazzini and Pedersen (2014)
    "ivol_60d": "2006-02",   # Ang, Hodrick, Xing and Zhang (2006), assumed: the log cites none
}
MIN_PUBLICATION_MONTHS = 24  # each side of the split needs this many months


# -------------------------------------------------------------------------- audit

def audit_estimation(simulation_months, lag: int, calendar: pd.DatetimeIndex,
                     embargo: int = EMBARGO_MONTHS) -> pd.DataFrame:
    """Check what the estimation could see at each decision.

    With a lag of `lag` month-ends, decision d uses decisions up to the one `lag` months back.
    The return window of decision m runs to the trade day after month-end m + 1, so the audit
    gives that date and flags a leak if the gap is below the embargo or the window ends after d.
    """
    ends = sig.month_ends(calendar)
    position = {d: i for i, d in enumerate(ends)}
    rows = []
    for d in simulation_months:
        i = position[d]
        j = i - lag
        if j < 0:
            raise ValueError(f"decision {d.date()} has fewer than {lag} earlier month-ends")
        after_next = calendar.get_loc(ends[j + 1]) + 1
        window_end = calendar[after_next] if after_next < len(calendar) else pd.NaT
        leaks = bool(i - j < embargo or pd.isna(window_end) or window_end > d)
        rows.append({"decision": d, "last_used": ends[j], "gap_months": i - j,
                     "window_end": window_end, "leaks": leaks})
    return pd.DataFrame(rows)


def assert_embargo(audit: pd.DataFrame) -> None:
    """Raise AssertionError listing the decisions whose estimation could see the future."""
    bad = audit[audit["leaks"]]
    assert bad.empty, f"{len(bad)} decisions use estimates that are not yet known, first: " \
                      f"{bad['decision'].iloc[0].date()}"


# ------------------------------------------------------------------------- folds

def fold_report(returns: pd.DataFrame, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Consecutive blocks of months, with the mean return and Sharpe ratio (with its standard
    error) of every column in each block."""
    rows = []
    for k, idx in enumerate(np.array_split(np.arange(len(returns)), n_folds), start=1):
        part = returns.iloc[idx]
        for variant in returns.columns:
            sharpe = ev.sharpe_with_se(part[variant])
            rows.append({"fold": k, "start": part.index[0], "end": part.index[-1],
                         "n_months": len(part), "variant": variant,
                         "mean": part[variant].mean(), "sharpe": sharpe["sharpe"],
                         "se": sharpe["se"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ deflated Sharpe ratio

def expected_max_sharpe(v: float, n: int) -> float:
    """Expected best monthly Sharpe ratio among n trials with no skill, when the Sharpe
    estimates have variance v (Bailey and Lopez de Prado, 2014). Zero for one trial."""
    if n <= 1:
        return 0.0
    e = np.euler_gamma
    return math.sqrt(v) * ((1.0 - e) * stats.norm.ppf(1.0 - 1.0 / n)
                           + e * stats.norm.ppf(1.0 - 1.0 / (n * math.e)))


def deflated_sharpe(returns, n_trials: int, v=None, trial_sharpes=None) -> dict:
    """Deflated Sharpe ratio of a monthly return series: the probability that the true Sharpe
    ratio is above zero once n_trials strategies were tried.

    v is the variance of Sharpe estimates across trials. By default it is 1 / T, the sampling
    variance when no trial has skill. trial_sharpes (monthly) replaces it with their observed
    sample variance. With one trial this is the plain probabilistic Sharpe ratio.
    """
    r = pd.Series(returns, dtype=float).dropna()
    t = len(r)
    sr = float(r.mean() / r.std())
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    if trial_sharpes is not None:
        v = float(np.var(trial_sharpes, ddof=1))
    elif v is None:
        v = 1.0 / t
    sr0 = expected_max_sharpe(v, n_trials)
    denom = math.sqrt(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2)
    dsr = float(stats.norm.cdf((sr - sr0) * math.sqrt(t - 1) / denom))
    return {"sr": sr, "sr0": sr0, "dsr": dsr, "n_trials": n_trials, "v": v, "t": t,
            "skew": skew, "kurtosis": kurt}


def deflated_sharpe_registry(returns, registry_path=trial_registry.DEFAULT_PATH, v=None,
                             trial_sharpes=None) -> dict:
    """The deflated Sharpe ratio with the number of trials read from the registry."""
    n = trial_registry.count_trials(registry_path)
    if n < 1:
        raise ValueError("the trial registry is empty or missing")
    return deflated_sharpe(returns, n, v=v, trial_sharpes=trial_sharpes)


# -------------------------------------------------------------------------- PBO

def pbo(returns: pd.DataFrame, n_blocks: int = N_BLOCKS) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation
    (Bailey, Borwein, Lopez de Prado and Zhu, 2014).

    The months are cut into n_blocks equal blocks (the oldest leftover months are dropped). For
    every way of choosing half the blocks as in-sample, the best in-sample Sharpe strategy is
    found and its out-of-sample relative rank w taken; logit = ln(w / (1 - w)). PBO is the share
    of splits with logit <= 0. Also returns the median logit and the slope of out-of-sample on
    in-sample Sharpe for the chosen strategies.
    """
    if n_blocks % 2:
        raise ValueError("n_blocks must be even")
    x = returns.to_numpy(dtype=float)
    t, n = x.shape
    size = t // n_blocks
    dropped = t - size * n_blocks
    blocks = x[dropped:].reshape(n_blocks, size, n)
    logits, chosen_in, chosen_out = [], [], []
    for in_blocks in itertools.combinations(range(n_blocks), n_blocks // 2):
        out_blocks = [b for b in range(n_blocks) if b not in in_blocks]
        ins = blocks[list(in_blocks)].reshape(-1, n)
        outs = blocks[out_blocks].reshape(-1, n)
        sharpe_in = ins.mean(axis=0) / ins.std(axis=0, ddof=1)
        sharpe_out = outs.mean(axis=0) / outs.std(axis=0, ddof=1)
        best = int(np.nanargmax(sharpe_in))
        w = stats.rankdata(sharpe_out)[best] / (n + 1)
        logits.append(math.log(w / (1.0 - w)))
        chosen_in.append(sharpe_in[best])
        chosen_out.append(sharpe_out[best])
    logits = pd.Series(logits)
    return {"pbo": float((logits <= 0).mean()), "logits": logits, "n_splits": len(logits),
            "block_size": size, "dropped": dropped, "median_logit": float(logits.median()),
            "oos_slope": float(np.polyfit(chosen_in, chosen_out, 1)[0])}


# ---------------------------------------------------------------- Sharpe differences

def sharpe_difference(a, b) -> dict:
    """Difference of annualised Sharpe ratios of two monthly series with a standard error that
    allows for their correlation (Memmel, 2003):
    Var = (2 - 2 rho + 0.5 (SRa^2 + SRb^2 - 2 SRa SRb rho^2)) / T, in monthly units."""
    both = pd.concat([pd.Series(a), pd.Series(b)], axis=1).dropna()
    x, y = both.iloc[:, 0], both.iloc[:, 1]
    t = len(both)
    sa, sb = x.mean() / x.std(), y.mean() / y.std()
    rho = float(np.corrcoef(x, y)[0, 1])
    var = (2.0 - 2.0 * rho + 0.5 * (sa ** 2 + sb ** 2 - 2.0 * sa * sb * rho ** 2)) / t
    diff = float((sa - sb) * math.sqrt(12))
    se = float(math.sqrt(var) * math.sqrt(12))
    return {"diff": diff, "se": se, "t": diff / se, "rho": rho, "n": t}


# ------------------------------------------------------------ stability reports

def _cell(kind: str, label: str, variant: str, x: pd.Series) -> dict:
    n = len(x)
    row = {"kind": kind, "label": label, "variant": variant, "n_months": n,
           "mean": float(x.mean()) if n else float("nan"),
           "worst": float(x.min()) if n else float("nan"),
           "sharpe": float("nan"), "se": float("nan"), "flagged": n < MIN_MONTHS}
    if n >= MIN_MONTHS:
        sharpe = ev.sharpe_with_se(x)
        row["sharpe"], row["se"] = sharpe["sharpe"], sharpe["se"]
    return row


def subperiod_report(returns: pd.DataFrame) -> pd.DataFrame:
    """Every period, good or bad: three equal thirds in time order and each calendar year.

    Per variant: months, mean, worst month, and the annualised Sharpe ratio with its standard
    error when there are at least 12 months (otherwise the cell is flagged and has no Sharpe).
    """
    groups = [("third", f"third_{k}", returns.iloc[idx])
              for k, idx in enumerate(np.array_split(np.arange(len(returns)), 3), start=1)]
    groups += [("year", f"year_{y}", returns[returns.index.year == y])
               for y in sorted(set(returns.index.year))]
    return pd.DataFrame([_cell(kind, label, variant, part[variant])
                         for kind, label, part in groups for variant in returns.columns])


def regime_report(returns: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Performance by regime: for each boolean label column, the months where it is true and
    where it is false."""
    rows = []
    for column in labels.columns:
        flag = labels[column].reindex(returns.index).fillna(False).astype(bool)
        for value in (True, False):
            part = returns[flag == value]
            rows += [_cell("regime", f"{column}={value}", variant, part[variant])
                     for variant in returns.columns]
    return pd.DataFrame(rows)


def regime_labels(market_daily: pd.Series, market_monthly: pd.Series, decisions,
                  in_sample_end) -> pd.DataFrame:
    """Regimes from the hypothesis log, section 5, at each decision date.

    high_vol: 60-day volatility of the market proxy above its median over the decisions.
    sharp_rebound: the market's monthly return is above the 90th percentile of in-sample monthly
    returns and the market fell over the 12 months before. market_up: the month's market return
    is positive (a description of what happened, not something known when trading).
    """
    decisions = pd.DatetimeIndex(decisions)
    vol = market_daily.rolling(60, min_periods=50).std().reindex(decisions)
    monthly = market_monthly.reindex(decisions)
    prior = ((1.0 + market_monthly).rolling(12).apply(np.prod, raw=True).shift(1) - 1.0)
    in_sample = monthly[decisions <= pd.Timestamp(in_sample_end)]
    threshold = in_sample.quantile(0.9)
    return pd.DataFrame({
        "high_vol": vol > vol.median(),
        "sharp_rebound": (monthly > threshold) & (prior.reindex(decisions) < 0),
        "market_up": monthly > 0,
    }, index=decisions)


def publication_split(ic_monthly: pd.DataFrame, dates=None,
                      min_months: int = MIN_PUBLICATION_MONTHS) -> pd.DataFrame:
    """Mean neutralised IC before and after each signal's publication month.

    ic_monthly has month_end, signal and ic_neutral. A month is after publication if it is in the
    publication month or later. A split is estimable only if both parts have at least min_months
    months; otherwise the row says why. The difference (after minus before) has a standard error
    from Newey-West on each part, combined as the square root of the sum of squares.
    """
    dates = PUBLICATION_DATES if dates is None else dates
    rows = []
    for signal, published in dates.items():
        part = ic_monthly[ic_monthly["signal"] == signal]
        series = part.set_index("month_end")["ic_neutral"].dropna()
        row = {"signal": signal, "published": published, "n_pre": 0, "n_post": 0,
               "share_post": float("nan"), "mean_ic_pre": float("nan"),
               "mean_ic_post": float("nan"), "difference": float("nan"),
               "se_difference": float("nan"), "estimable": False, "note": ""}
        if series.empty:
            row["note"] = "no IC data for this signal"
            rows.append(row)
            continue
        after = series.index.to_period("M") >= pd.Period(published, freq="M")
        pre, post = series[~after], series[after]
        row.update(n_pre=len(pre), n_post=len(post), share_post=len(post) / len(series))
        row["mean_ic_pre"] = float(pre.mean()) if len(pre) else float("nan")
        row["mean_ic_post"] = float(post.mean()) if len(post) else float("nan")
        if len(pre) == 0:
            row["note"] = "every month is after publication, so there is nothing to compare"
        elif len(pre) < min_months or len(post) < min_months:
            row["note"] = (f"only {len(pre)} months before and {len(post)} after publication; "
                           f"each side needs {min_months}")
        else:
            row["estimable"] = True
            row["difference"] = row["mean_ic_post"] - row["mean_ic_pre"]
            row["se_difference"] = float(math.hypot(
                inference.newey_west_se(pre, 3), inference.newey_west_se(post, 3)))
        rows.append(row)
    return pd.DataFrame(rows)


def ic_halves(ic: pd.Series) -> dict:
    """Mean IC in the first and second half of the months, and the change between them."""
    x = pd.Series(ic).dropna()
    half = len(x) // 2
    first, second = float(x.iloc[:half].mean()), float(x.iloc[half:].mean())
    return {"first": first, "second": second, "change": second - first}
