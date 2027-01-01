"""Validation and overfitting statistics: the walk-forward audit, folds, deflated Sharpe ratio,
probability of backtest overfitting, Sharpe differences and sub-period and regime stability.

Spec: docs/specs/validation.md. Statistics are checked against hand calculations and against
simulations with a known answer.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from signal_helpers import last_per_month, uniform_calendar

from quant_research.common.trial_registry import log_trial
from quant_research.projects.india_equity_signals import evaluation as ev
from quant_research.projects.india_equity_signals import validation as val


def months(n=117, start="2015-02-28"):
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


def frame(n=117, cols=("A", "B", "C"), seed=0, mean=0.005, sd=0.04, start="2015-02-28"):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(mean, sd, (n, len(cols))), index=months(n, start),
                        columns=list(cols))


# --------------------------------------------------------------------- audit

def test_audit_passes_with_a_two_month_lag_and_reports_the_window_that_was_used():
    cal = uniform_calendar(60)
    ends = last_per_month(cal)
    audit = val.audit_estimation(ends[38:58], lag=2, calendar=cal)
    assert list(audit.columns) == ["decision", "last_used", "gap_months", "window_end", "leaks"]
    assert (audit["gap_months"] == 2).all() and not audit["leaks"].any()
    first = audit.iloc[0]
    assert first["decision"] == ends[38] and first["last_used"] == ends[36]
    # the return window of decision 36 ends on the trade day after month-end 37
    assert first["window_end"] == cal[cal.get_loc(ends[37]) + 1]
    assert first["window_end"] <= first["decision"]
    val.assert_embargo(audit)


def test_a_one_month_lag_leaks_and_the_assertion_catches_it():
    cal = uniform_calendar(60)
    ends = last_per_month(cal)
    audit = val.audit_estimation(ends[38:50], lag=1, calendar=cal)
    assert audit["leaks"].all()
    assert (audit["window_end"] > audit["decision"]).all()
    with pytest.raises(AssertionError):
        val.assert_embargo(audit)


def test_a_longer_lag_is_safe():
    cal = uniform_calendar(60)
    audit = val.audit_estimation(last_per_month(cal)[40:50], lag=3, calendar=cal)
    assert (audit["gap_months"] == 3).all() and not audit["leaks"].any()


def test_the_embargo_is_two_months_and_the_portfolio_lag_respects_it():
    assert val.EMBARGO_MONTHS == 2
    pm = pytest.importorskip("quant_research.projects.india_equity_signals.portfolio")
    assert pm.IC_LAG >= val.EMBARGO_MONTHS


# --------------------------------------------------------------------- folds

def test_five_folds_cover_every_month_exactly_once_in_order():
    r = frame()
    out = val.fold_report(r)
    one = out[out["variant"] == "A"]
    assert list(one["fold"]) == [1, 2, 3, 4, 5]
    assert one["n_months"].sum() == 117
    assert one["n_months"].max() - one["n_months"].min() <= 1
    assert one["start"].iloc[0] == r.index[0] and one["end"].iloc[-1] == r.index[-1]
    assert (one["start"].iloc[1:].to_numpy() > one["end"].iloc[:-1].to_numpy()).all()


def test_fold_statistics_match_the_evaluation_helpers():
    r = frame()
    out = val.fold_report(r)
    row = out[(out["variant"] == "B") & (out["fold"] == 2)].iloc[0]
    part = np.array_split(np.arange(117), 5)[1]
    expected = ev.sharpe_with_se(r["B"].iloc[part])
    assert row["mean"] == pytest.approx(r["B"].iloc[part].mean())
    assert row["sharpe"] == pytest.approx(expected["sharpe"])
    assert row["se"] == pytest.approx(expected["se"])


# --------------------------------------------------------- deflated Sharpe ratio

def hand_dsr(r, n, v=None):
    t = len(r)
    sr = r.mean() / r.std()
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    v = 1 / t if v is None else v
    e = np.euler_gamma
    sr0 = 0.0 if n <= 1 else np.sqrt(v) * ((1 - e) * stats.norm.ppf(1 - 1 / n)
                                           + e * stats.norm.ppf(1 - 1 / (n * np.e)))
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return sr0, stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom)


def test_the_deflated_sharpe_ratio_matches_the_formula():
    r = pd.Series(np.random.default_rng(1).normal(0.01, 0.04, 117))
    out = val.deflated_sharpe(r, n_trials=14)
    sr0, dsr = hand_dsr(r, 14)
    assert out["sr0"] == pytest.approx(sr0)
    assert out["dsr"] == pytest.approx(dsr)
    assert out["n_trials"] == 14 and out["v"] == pytest.approx(1 / 117)


def test_with_one_trial_it_is_the_plain_probabilistic_sharpe_ratio():
    r = pd.Series(np.random.default_rng(2).normal(0.01, 0.04, 117))
    out = val.deflated_sharpe(r, n_trials=1)
    assert out["sr0"] == 0.0
    assert out["dsr"] == pytest.approx(hand_dsr(r, 1)[1])


def test_the_benchmark_grows_and_the_dsr_falls_as_more_trials_are_counted():
    r = pd.Series(np.random.default_rng(3).normal(0.012, 0.04, 117))
    few, many = val.deflated_sharpe(r, 5), val.deflated_sharpe(r, 50)
    assert many["sr0"] > few["sr0"]
    assert many["dsr"] < few["dsr"]
    assert val.expected_max_sharpe(0.01, 10) == pytest.approx(
        0.1 * ((1 - np.euler_gamma) * stats.norm.ppf(0.9)
               + np.euler_gamma * stats.norm.ppf(1 - 1 / (10 * np.e))))


def test_v_can_come_from_the_observed_spread_of_the_trial_sharpe_ratios():
    r = pd.Series(np.random.default_rng(4).normal(0.01, 0.04, 117))
    sharpes = [0.05, 0.10, 0.15, 0.30]
    out = val.deflated_sharpe(r, 14, trial_sharpes=sharpes)
    assert out["v"] == pytest.approx(np.var(sharpes, ddof=1))
    assert out["sr0"] == pytest.approx(hand_dsr(r, 14, v=np.var(sharpes, ddof=1))[0])


def fill_registry(path, n):
    for i in range(n):
        log_trial(f"sig{i}", {"k": i}, ("2013-01-31", "2024-10-31"), {"x": 1}, path=path)


def test_the_trial_count_is_read_from_the_registry(tmp_path):
    r = pd.Series(np.random.default_rng(5).normal(0.012, 0.04, 117))
    registry = tmp_path / "trials.csv"
    fill_registry(registry, 6)
    six = val.deflated_sharpe_registry(r, registry_path=registry)
    fill_registry(registry, 10)                     # 16 in all
    sixteen = val.deflated_sharpe_registry(r, registry_path=registry)
    assert (six["n_trials"], sixteen["n_trials"]) == (6, 16)
    assert sixteen["dsr"] < six["dsr"]
    with pytest.raises(ValueError):
        val.deflated_sharpe_registry(r, registry_path=tmp_path / "missing.csv")


def test_on_pure_noise_the_deflated_test_rarely_passes_where_the_plain_test_often_does():
    rng = np.random.default_rng(2024)
    sims, n, t = 400, 20, 120
    dsr_pass = plain_pass = 0
    for _ in range(sims):
        x = rng.normal(0, 0.04, (t, n))
        best = pd.Series(x[:, (x.mean(axis=0) / x.std(axis=0, ddof=1)).argmax()])
        dsr_pass += val.deflated_sharpe(best, n)["dsr"] > 0.95
        plain_pass += val.deflated_sharpe(best, 1)["dsr"] > 0.95
    assert dsr_pass / sims <= 0.08
    assert plain_pass / sims > 0.5


# --------------------------------------------------------------------- PBO

def test_pbo_uses_252_splits_ten_blocks_of_eleven_months_and_drops_the_oldest_seven():
    out = val.pbo(frame(117, cols=tuple("abcdef")))
    assert out["n_splits"] == 252 and len(out["logits"]) == 252
    assert (out["block_size"], out["dropped"]) == (11, 7)


def test_pbo_is_about_one_half_for_pure_noise():
    out = val.pbo(frame(120, cols=tuple(f"s{i}" for i in range(20)), seed=11, mean=0.0))
    assert 0.3 <= out["pbo"] <= 0.7


def test_pbo_is_near_zero_when_one_candidate_has_a_real_steady_edge():
    r = frame(120, cols=tuple(f"s{i}" for i in range(20)), seed=12, mean=0.0)
    r["s3"] += 0.04                                    # a monthly Sharpe ratio of about one
    out = val.pbo(r)
    assert out["pbo"] < 0.1
    assert out["median_logit"] > 0


def test_pbo_needs_an_even_number_of_blocks():
    with pytest.raises(ValueError):
        val.pbo(frame(120, cols=tuple("abcd")), n_blocks=9)


# --------------------------------------------------------- Sharpe differences

def test_the_sharpe_difference_standard_error_matches_the_correlated_formula():
    rng = np.random.default_rng(6)
    z = rng.multivariate_normal([0.006, 0.002], 0.04 ** 2 * np.array([[1, 0.6], [0.6, 1]]), 60)
    a, b = pd.Series(z[:, 0]), pd.Series(z[:, 1])
    sa, sb, rho, t = a.mean() / a.std(), b.mean() / b.std(), np.corrcoef(a, b)[0, 1], 60
    var = (2 - 2 * rho + 0.5 * (sa ** 2 + sb ** 2 - 2 * sa * sb * rho ** 2)) / t
    out = val.sharpe_difference(a, b)
    assert out["diff"] == pytest.approx((sa - sb) * np.sqrt(12))
    assert out["se"] == pytest.approx(np.sqrt(var) * np.sqrt(12))
    assert out["t"] == pytest.approx(out["diff"] / out["se"])
    assert out["rho"] == pytest.approx(rho) and out["n"] == 60


def test_the_sharpe_difference_standard_error_matches_the_simulated_spread():
    rng = np.random.default_rng(7)
    cov = 0.04 ** 2 * np.array([[1, 0.6], [0.6, 1]])
    diffs, ses = [], []
    for _ in range(3000):
        z = rng.multivariate_normal([0.006, 0.002], cov, 120)
        out = val.sharpe_difference(pd.Series(z[:, 0]), pd.Series(z[:, 1]))
        diffs.append(out["diff"])
        ses.append(out["se"])
    assert np.mean(ses) == pytest.approx(np.std(diffs, ddof=1), rel=0.1)


# ----------------------------------------------------------- sub-periods

def test_every_third_and_every_calendar_year_appears_for_every_variant():
    r = frame()
    out = val.subperiod_report(r)
    labels = set(out["label"])
    assert {"third_1", "third_2", "third_3"} <= labels
    assert {f"year_{y}" for y in range(2015, 2025)} <= labels
    assert len(out) == len(labels) * 3
    assert set(out["variant"]) == {"A", "B", "C"}


def test_months_are_counted_correctly_and_thirds_are_equal():
    out = val.subperiod_report(frame())
    a = out[out["variant"] == "A"].set_index("label")
    assert [a.loc[f"third_{k}", "n_months"] for k in (1, 2, 3)] == [39, 39, 39]
    assert a.loc["year_2015", "n_months"] == 11          # February to December
    assert a.loc["year_2024", "n_months"] == 10          # January to October
    assert a.loc["year_2019", "n_months"] == 12
    assert a["n_months"].loc[[f"year_{y}" for y in range(2015, 2025)]].sum() == 117


def test_small_cells_are_flagged_and_every_sharpe_has_a_standard_error():
    out = val.subperiod_report(frame())
    a = out[out["variant"] == "A"].set_index("label")
    assert bool(a.loc["year_2015", "flagged"]) and np.isnan(a.loc["year_2015", "sharpe"])
    assert not a.loc["year_2016", "flagged"]
    assert a.loc["year_2016", "se"] > 0
    shown = out[out["sharpe"].notna()]
    assert shown["se"].notna().all()
    assert (out["flagged"] == (out["n_months"] < 12)).all()


def test_the_statistics_in_a_cell_are_the_mean_worst_month_and_annualised_sharpe():
    r = frame()
    out = val.subperiod_report(r)
    row = out[(out["variant"] == "C") & (out["label"] == "year_2019")].iloc[0]
    x = r["C"][r.index.year == 2019]
    expected = ev.sharpe_with_se(x)
    assert row["mean"] == pytest.approx(x.mean()) and row["worst"] == pytest.approx(x.min())
    assert row["sharpe"] == pytest.approx(expected["sharpe"])
    assert row["se"] == pytest.approx(expected["se"])


# ---------------------------------------------------------------- regimes

def test_regime_report_splits_months_by_each_label_and_covers_every_month_once_per_label():
    r = frame(24, start="2020-01-31")
    labels = pd.DataFrame({"high_vol": np.arange(24) % 3 == 0,
                           "market_up": np.arange(24) < 15}, index=r.index)
    out = val.regime_report(r, labels)
    a = out[out["variant"] == "A"].set_index("label")
    assert set(a.index) == {"high_vol=True", "high_vol=False", "market_up=True",
                            "market_up=False"}
    assert a.loc["high_vol=True", "n_months"] + a.loc["high_vol=False", "n_months"] == 24
    assert a.loc["market_up=True", "n_months"] == 15
    assert a.loc["market_up=True", "mean"] == pytest.approx(r["A"].iloc[:15].mean())
    assert bool(a.loc["market_up=False", "flagged"])


def test_regime_labels_flag_high_volatility_months_and_market_direction():
    cal = uniform_calendar(30)
    ends = last_per_month(cal)
    # alternating signs give a trailing standard deviation equal to the volatility level, so
    # the low-to-high step is clean: low until month 14, high from month 17 on
    vol = np.where(np.arange(len(cal)) < 15 * 20, 0.004, 0.02)
    market = pd.Series(np.where(np.arange(len(cal)) % 2 == 0, 1.0, -1.0) * vol, index=cal)
    monthly = pd.Series(np.where(np.arange(30) % 2 == 0, 0.02, -0.01), index=ends)
    labels = val.regime_labels(market, monthly, ends[4:], in_sample_end=ends[-1])
    assert list(labels.columns) == ["high_vol", "sharp_rebound", "market_up"]
    assert labels.loc[ends[5:14], "high_vol"].eq(False).all()
    assert labels.loc[ends[18:], "high_vol"].eq(True).all()
    assert labels["market_up"].equals(monthly.reindex(ends[4:]) > 0)


def test_sharp_rebound_flags_agree_with_the_crash_table_definition():
    ends = pd.date_range("2015-01-31", periods=40, freq=pd.offsets.MonthEnd())
    monthly = pd.Series(-0.01, index=ends)
    monthly.iloc[14] = 0.15
    monthly.iloc[25] = 0.01
    ls = pd.Series(0.01, index=ends)
    table = ev.crash_months(ls, monthly, in_sample_end=ends[35], n=40).set_index("month_end")
    daily = pd.Series(0.0, index=ends)
    labels = val.regime_labels(daily, monthly, ends[:36], in_sample_end=ends[35])
    assert labels["sharp_rebound"].to_numpy().tolist() == \
        table.loc[ends[:36], "sharp_rebound"].to_numpy().tolist()
    assert bool(labels["sharp_rebound"].iloc[14]) and labels["sharp_rebound"].sum() == 1


# --------------------------------------------------------- predicted weakening

def test_mean_ic_in_the_first_and_second_half_of_the_sample():
    ic = pd.Series(np.r_[np.full(50, 0.04), np.full(50, 0.01)], index=months(100))
    out = val.ic_halves(ic)
    assert out["first"] == pytest.approx(0.04) and out["second"] == pytest.approx(0.01)
    assert out["change"] == pytest.approx(-0.03)


# ------------------------------------------------------- publication-date split

def ic_table(signal, values, start="2013-01-31"):
    index = pd.date_range(start, periods=len(values), freq=pd.offsets.MonthEnd())
    return pd.DataFrame({"month_end": index, "signal": signal, "ic_neutral": values})


def test_the_publication_dates_cover_the_five_signals_and_parse_as_months():
    assert set(val.PUBLICATION_DATES) == {"mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"}
    for published in val.PUBLICATION_DATES.values():
        pd.Period(published, freq="M")


def test_a_signal_published_before_the_sample_has_nothing_before_and_cannot_be_split():
    ic = ic_table("mom_12_1", np.random.default_rng(0).normal(0.03, 0.08, 142))
    out = val.publication_split(ic, {"mom_12_1": "1993-03"}).iloc[0]
    assert (out["n_pre"], out["n_post"]) == (0, 142)
    assert out["share_post"] == 1.0
    assert not out["estimable"]
    assert "after publication" in out["note"]
    assert np.isnan(out["difference"]) and np.isnan(out["mean_ic_pre"])


def test_a_split_with_enough_months_on_both_sides_reports_the_difference_and_its_error():
    rng = np.random.default_rng(1)
    before, after = rng.normal(0.05, 0.05, 40), rng.normal(0.02, 0.05, 50)
    ic = ic_table("rev_1m", np.r_[before, after])            # first month 2013-01, 41st is 2016-05
    out = val.publication_split(ic, {"rev_1m": "2016-05"}).iloc[0]
    assert (out["n_pre"], out["n_post"]) == (40, 50)
    assert out["estimable"] and out["note"] == ""
    assert out["mean_ic_pre"] == pytest.approx(before.mean())
    assert out["mean_ic_post"] == pytest.approx(after.mean())
    assert out["difference"] == pytest.approx(after.mean() - before.mean())
    from quant_research.projects.india_equity_signals import inference
    expected_se = np.hypot(inference.newey_west_se(before, 3), inference.newey_west_se(after, 3))
    assert out["se_difference"] == pytest.approx(expected_se)


def test_the_publication_month_itself_counts_as_after():
    ic = ic_table("rev_1m", np.full(60, 0.02) + np.arange(60) * 1e-4)
    out = val.publication_split(ic, {"rev_1m": "2015-01"}).iloc[0]        # month 25 of the series
    assert out["n_pre"] == 24 and out["n_post"] == 36


def test_too_few_months_before_publication_is_not_estimable_and_the_note_says_how_few():
    ic = ic_table("vol_60d", np.random.default_rng(2).normal(0.02, 0.08, 142))
    out = val.publication_split(ic, {"vol_60d": "2014-01"}).iloc[0]
    assert out["n_pre"] == 12 and not out["estimable"]
    assert "12" in out["note"] and "24" in out["note"]


def test_a_signal_without_ic_data_gets_a_row_that_says_so():
    ic = ic_table("mom_12_1", np.zeros(30))
    out = val.publication_split(ic, {"beta_60d": "2014-01"}).iloc[0]
    assert out["signal"] == "beta_60d" and not out["estimable"] and "no IC data" in out["note"]
