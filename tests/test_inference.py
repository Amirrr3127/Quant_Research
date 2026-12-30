"""Inference, decay and multiple-testing corrections (week 7).

Spec: docs/specs/inference.md. The functions are statistics, so most tests check them against
hand calculations or against simulations with a known answer.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from signal_helpers import constant_rate_panel, monthly_rate_panel

from quant_research.common.trial_registry import log_trial
from quant_research.projects.india_equity_signals import evaluation as ev
from quant_research.projects.india_equity_signals import inference as inf
from quant_research.projects.india_equity_signals import signals as sig
from quant_research.projects.india_equity_signals.signal_study import SignalStudy


def month_frame(n_months=60, n_names=150, effect=0.05, seed=0):
    """Signal and forward return per name and month. effect is the slope of fwd on the signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_months):
        end = pd.Timestamp("2015-01-31") + pd.offsets.MonthEnd(m)
        signal = rng.normal(size=n_names)
        rows.append(pd.DataFrame({
            "month_end": end, "isin": [f"N{i:03d}" for i in range(n_names)],
            "mom_12_1": signal, "rev_1m": signal,
            "fwd_ret": effect * signal + rng.normal(size=n_names),
        }))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- Newey-West

def test_newey_west_standard_error_matches_a_hand_calculation():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # demeaned: -2 -1 0 1 2.  gamma0 = 2, gamma1 = 0.8, gamma2 = -0.2, Bartlett weights 1 - l/(L+1)
    assert inf.newey_west_se(x, lags=0) == pytest.approx(np.sqrt(2.0 / 5))
    assert inf.newey_west_se(x, lags=1) == pytest.approx(np.sqrt((2 + 2 * 0.5 * 0.8) / 5))
    lrv = 2 + 2 * (2 / 3 * 0.8 + 1 / 3 * (-0.2))
    assert inf.newey_west_se(x, lags=2) == pytest.approx(np.sqrt(lrv / 5))


def test_newey_west_ignores_missing_values():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    assert inf.newey_west_se(x, lags=1) == pytest.approx(
        inf.newey_west_se(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), lags=1))


def test_t_test_reports_mean_t_and_a_two_sided_student_t_p_value():
    x = pd.Series(np.random.default_rng(1).normal(0.3, 1.0, 80))
    out = inf.nw_t_test(x, lags=3)
    se = inf.newey_west_se(x, lags=3)
    assert out["mean"] == pytest.approx(x.mean())
    assert out["t"] == pytest.approx(x.mean() / se)
    assert out["p"] == pytest.approx(2 * stats.t.sf(abs(out["t"]), df=79))
    assert (out["n"], out["lags"]) == (80, 3)


def simulate_ar1(rho, n, rng):
    e = rng.normal(size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def test_newey_west_intervals_have_near_nominal_coverage_and_a_plain_interval_does_not():
    rng = np.random.default_rng(42)
    nw_hits = plain_hits = 0
    reps = 1500
    for _ in range(reps):
        x = simulate_ar1(0.3, 300, rng)            # true mean is 0
        nw_hits += abs(x.mean()) < 1.96 * inf.newey_west_se(x, lags=3)
        plain_hits += abs(x.mean()) < 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert 0.92 <= nw_hits / reps <= 0.97
    assert plain_hits / reps < 0.90


# --------------------------------------------------------- Holm and BH

def test_holm_and_bh_match_hand_calculations_when_the_family_is_the_tested_set():
    p = pd.Series([0.01, 0.04, 0.03], index=["a", "b", "c"])
    holm = inf.holm(p, m=3)
    bh = inf.benjamini_hochberg(p, m=3)
    assert holm.to_dict() == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert bh.to_dict() == pytest.approx({"a": 0.03, "b": 0.04, "c": 0.04})


def test_a_larger_family_pads_the_untested_trials_with_p_equal_one():
    p = pd.Series([0.01, 0.04, 0.03], index=["a", "b", "c"])
    holm = inf.holm(p, m=11)
    bh = inf.benjamini_hochberg(p, m=11)
    assert holm.to_dict() == pytest.approx({"a": 0.11, "c": 0.30, "b": 0.36})
    assert bh.to_dict() == pytest.approx({"a": 0.11, "c": 11 / 3 * 0.04, "b": 11 / 3 * 0.04})


def test_adjusted_values_never_fall_below_the_raw_p_value_and_keep_the_order():
    p = pd.Series(np.random.default_rng(3).uniform(0, 0.2, 8))
    for adjust in (inf.holm, inf.benjamini_hochberg):
        out = adjust(p, m=20)
        assert (out >= p - 1e-12).all()
        assert (out <= 1.0).all()
        order = p.sort_values().index
        assert (out.loc[order].diff().dropna() >= -1e-12).all()


def test_the_family_cannot_be_smaller_than_the_tested_set():
    with pytest.raises(ValueError):
        inf.holm(pd.Series([0.01, 0.02, 0.03]), m=2)
    with pytest.raises(ValueError):
        inf.benjamini_hochberg(pd.Series([0.01, 0.02, 0.03]), m=2)


def fill_registry(path, n):
    for i in range(n):
        log_trial(f"sig{i}", {"k": i}, ("2013-01-31", "2024-10-31"), {"ic": 0.01}, path=path)


def test_adjusted_p_values_read_the_trial_count_from_the_registry(tmp_path):
    registry = tmp_path / "trials.csv"
    fill_registry(registry, 5)
    p = pd.Series([0.01], index=["a"])
    out = inf.adjusted_pvalues(p, registry_path=registry)
    assert out.loc["a", "m"] == 5
    assert out.loc["a", "holm"] == pytest.approx(0.05)
    fill_registry(registry, 6)                      # now 11 trials
    again = inf.adjusted_pvalues(p, registry_path=registry)
    assert again.loc["a", "m"] == 11
    assert again.loc["a", "holm"] == pytest.approx(0.11)


def test_adjusted_p_value_table_has_raw_holm_bh_and_the_family_size(tmp_path):
    registry = tmp_path / "trials.csv"
    fill_registry(registry, 11)
    out = inf.adjusted_pvalues(pd.Series([0.01, 0.03], index=["a", "b"]), registry_path=registry)
    assert list(out.columns) == ["p", "holm", "bh", "m"]
    assert list(out.index) == ["a", "b"]


def test_more_tested_p_values_than_logged_trials_is_an_error(tmp_path):
    registry = tmp_path / "trials.csv"
    fill_registry(registry, 2)
    with pytest.raises(ValueError):
        inf.adjusted_pvalues(pd.Series([0.01, 0.02, 0.03]), registry_path=registry)
    with pytest.raises(ValueError):
        inf.adjusted_pvalues(pd.Series([0.01]), registry_path=tmp_path / "missing.csv")


# ------------------------------------------------------------- Fama-MacBeth

def test_fama_macbeth_recovers_an_exact_slope_on_the_rank_scale():
    frame = month_frame(n_months=6)
    rank = frame.groupby("month_end")["mom_12_1"].rank() / 150
    frame["fwd_ret"] = 0.02 * rank + 0.005
    out = inf.fama_macbeth(frame, "mom_12_1")
    assert out["mean"] == pytest.approx(0.02)
    assert out["n"] == 6


def test_fama_macbeth_recovers_a_known_premium_in_a_noisy_simulation():
    rng = np.random.default_rng(7)
    frame = month_frame(n_months=120, effect=0.0, seed=7)
    rank = frame.groupby("month_end")["mom_12_1"].rank() / 150
    frame["fwd_ret"] = 0.03 * rank + rng.normal(0, 0.05, len(frame))
    out = inf.fama_macbeth(frame, "mom_12_1")
    assert abs(out["mean"] - 0.03) < 3 * out["se"]
    assert out["t"] > 2
    assert out["lags"] == 3


def test_fama_macbeth_uses_the_orientation_sign():
    frame = month_frame(n_months=6)
    rank = frame.groupby("month_end")["rev_1m"].rank() / 150
    frame["fwd_ret"] = -0.02 * rank                    # reversal: higher value, lower return
    assert inf.fama_macbeth(frame, "rev_1m")["mean"] == pytest.approx(0.02)


def test_fama_macbeth_skips_months_with_too_few_names():
    frame = month_frame(n_months=3, n_names=150)
    first = frame["month_end"].min()
    frame = frame.drop(frame[frame["month_end"] == first].index[:60])
    assert inf.fama_macbeth(frame, "mom_12_1")["n"] == 2


# ------------------------------------------------------------ non-overlap

def test_a_non_overlapping_subsample_gives_similar_conclusions():
    frame = month_frame(n_months=120, effect=0.05, seed=11)
    ic = ev.monthly_rank_ic(frame, "mom_12_1", sign=1)
    full = inf.nw_t_test(ic)
    alternate = inf.nw_t_test(ic.iloc[::2])
    assert full["t"] > 3 and alternate["t"] > 3
    assert abs(full["mean"] - alternate["mean"]) < 0.03


# ---------------------------------------------------------------- decay

def test_decay_lags_grow_with_the_horizon_but_never_fall_below_three():
    assert inf.decay_lags(1) == 3
    assert inf.decay_lags(60) == 3
    assert inf.decay_lags(100) == 5


def adj_wide(returns):
    return returns.pivot(index="date", columns="isin", values="adj_close").sort_index()


def test_decay_curve_is_one_for_a_signal_that_ranks_perfectly_at_every_horizon():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, _ = constant_rate_panel(rates, n_months=20)
    frame = sig.build_signal_frame(returns, universe)
    out = inf.horizon_ics(adj_wide(returns), frame, "mom_12_1", horizons=[1, 5, 20, 60])
    assert list(out.index) == [1, 5, 20, 60]
    assert list(out.columns) == ["mean_ic", "se", "n_months"]
    assert out["mean_ic"].to_numpy() == pytest.approx(1.0)


def test_decay_curve_loses_months_at_long_horizons_near_the_end_of_the_data():
    rates = np.linspace(0.0001, 0.003, 120)
    returns, universe, _ = constant_rate_panel(rates, n_months=20)
    frame = sig.build_signal_frame(returns, universe)
    out = inf.horizon_ics(adj_wide(returns), frame, "mom_12_1", horizons=[1, 60])
    assert out.loc[60, "n_months"] < out.loc[1, "n_months"]


def test_decay_curve_follows_the_orientation_sign():
    rng = np.random.default_rng(5)
    rates = rng.uniform(0.0001, 0.003, 120)
    returns, universe, _ = constant_rate_panel(rates, n_months=20)
    frame = sig.build_signal_frame(returns, universe)
    frame["rev_1m"] = frame["mom_12_1"]                 # same ranking, but oriented negative
    out = inf.horizon_ics(adj_wide(returns), frame, "rev_1m", horizons=[5])
    assert out["mean_ic"].iloc[0] == pytest.approx(-1.0)


def test_half_life_is_recovered_from_a_simulated_decay():
    h = np.arange(1, 61)
    lam = np.log(2) / 10                                # half-life of 10 market days
    ic = 0.9 * (1 - np.exp(-lam * h)) / np.sqrt(h)
    out = inf.fit_half_life(h, ic)
    assert out["status"] == "ok"
    assert out["half_life"] == pytest.approx(10.0, rel=0.01)


def test_half_life_survives_noise():
    rng = np.random.default_rng(2)
    h = np.arange(1, 61)
    lam = np.log(2) / 15
    ic = 0.9 * (1 - np.exp(-lam * h)) / np.sqrt(h) + rng.normal(0, 0.004, len(h))
    out = inf.fit_half_life(h, ic)
    assert out["status"] == "ok"
    assert out["half_life"] == pytest.approx(15.0, rel=0.25)


def test_a_curve_that_is_flat_from_the_first_day_is_not_given_a_half_life():
    h = np.arange(1, 61)
    ic = 0.04 / np.sqrt(h)                              # all the predictive power is on day one
    out = inf.fit_half_life(h, ic)
    assert out["status"] == "fit at upper bound"
    assert np.isnan(out["half_life"])


def test_no_decay_is_reported_for_a_signal_with_constant_predictive_power():
    h = np.arange(1, 61)
    ic = 0.02 * np.sqrt(h)                              # a constant daily correlation
    out = inf.fit_half_life(h, ic)
    assert out["status"] == "no decay detected"
    assert np.isnan(out["half_life"])


# ---------------------------------------------------------------- deciles

def test_decile_spread_equals_a_hand_calculation_and_means_rise_with_the_signal():
    frame = month_frame(n_months=3, n_names=100)
    frame["fwd_ret"] = frame["mom_12_1"]
    out = inf.decile_report(frame, "mom_12_1")
    for month, g in frame.groupby("month_end"):
        ordered = g["mom_12_1"].sort_values()
        expected = ordered.iloc[-10:].mean() - ordered.iloc[:10].mean()
        assert out["spread"][month] == pytest.approx(expected)
    assert list(out["decile_means"].index) == list(range(1, 11))
    assert (out["decile_means"].diff().dropna() > 0).all()


def test_decile_summary_has_mean_t_and_sharpe_with_a_standard_error():
    frame = month_frame(n_months=60, n_names=100, effect=0.3, seed=4)
    out = inf.decile_report(frame, "mom_12_1")["summary"]
    assert {"mean_spread", "t", "sharpe", "sharpe_se", "n"} <= set(out)
    assert out["n"] == 60
    assert out["t"] > 2 and out["sharpe"] > 0


def test_turnover_is_zero_for_a_stable_ranking():
    frame = month_frame(n_months=6, n_names=100)
    first = frame[frame["month_end"] == frame["month_end"].min()].set_index("isin")["mom_12_1"]
    frame["mom_12_1"] = frame["isin"].map(first)
    out = inf.decile_report(frame, "mom_12_1")["turnover"]
    assert out["long"] == pytest.approx(0.0)
    assert out["short"] == pytest.approx(0.0)


def test_turnover_is_about_one_minus_a_tenth_for_a_random_ranking():
    frame = month_frame(n_months=60, n_names=200)
    out = inf.decile_report(frame, "mom_12_1")["turnover"]
    assert 0.85 < out["long"] < 0.95
    assert 0.85 < out["short"] < 0.95


def test_turnover_counts_the_share_of_the_leg_that_is_new():
    frame = month_frame(n_months=2, n_names=100)
    months = sorted(frame["month_end"].unique())
    base = np.arange(100.0)
    shifted = base.copy()
    shifted[90:95] = -1.0                  # five of the ten long names fall out of the top decile
    shifted[0:5] = 200.0                   # and five other names move in
    frame.loc[frame["month_end"] == months[0], "mom_12_1"] = base
    frame.loc[frame["month_end"] == months[1], "mom_12_1"] = shifted
    out = inf.decile_report(frame, "mom_12_1")["turnover"]
    assert out["long"] == pytest.approx(0.5)


# -------------------------------------------------------- SignalStudy step

N_NAMES, N_MONTHS = 120, 40


@pytest.fixture
def study(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    s = SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed",
                    figure_dir=tmp_path / "figures", verbose=False)
    rng = np.random.default_rng(3)
    z = np.zeros((N_MONTHS, N_NAMES))
    for m in range(1, N_MONTHS):
        z[m] = 0.9 * z[m - 1] + rng.normal(0, 0.0008, N_NAMES)
    returns, universe, _ = monthly_rate_panel(0.0005 + z)
    s.returns, s.universe = returns, universe
    isins = sorted(universe["isin"].unique())
    s.company_panel = pd.DataFrame({"isin": isins, "raw_isin": isins})
    sectors = ["Financial Services", "Healthcare", "Power", "Chemicals"]
    rows = [f"Name {i},{sectors[i % 4]},SYM{i},EQ,{isin}" for i, isin in enumerate(isins[:100])]
    path = tmp_path / "ind_nifty500list.csv"
    path.write_text("Company Name,Industry,Symbol,Series,ISIN Code\n" + "\n".join(rows) + "\n",
                    encoding="utf-8")
    s.build_signals(min_market_names=50)
    s.neutralise_signals(sector_file=path)
    return s


def test_infer_signals_needs_the_evaluation_first(study, tmp_path):
    with pytest.raises(RuntimeError):
        study.infer_signals(registry_path=tmp_path / "empty.csv")


def test_infer_signals_writes_the_tables_and_uses_the_registry_count(study, tmp_path):
    registry = tmp_path / "trials.csv"
    study.evaluate_signals(registry_path=registry)           # logs 11 trials
    out = study.infer_signals(registry_path=registry)
    table = out["inference"]
    assert list(table["signal"]) == ["mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"]
    assert (table["m"] == 11).all()
    assert (table["holm"] >= table["p"] - 1e-12).all()
    assert (table["bh"] >= table["p"] - 1e-12).all()
    assert table["passes"].dtype == bool
    for name in ("signal_inference", "ic_decay", "ic_half_life", "decile_returns",
                 "decile_turnover"):
        assert (study.processed_dir / f"{name}.csv").exists()
    assert "infer_signals" in study.done


def test_a_later_session_can_load_the_saved_evaluation_and_infer_without_new_trials(
        study, tmp_path):
    registry = tmp_path / "trials.csv"
    original = study.evaluate_signals(registry_path=registry)["ic_monthly"]
    later = SignalStudy(raw_dir=study.raw_dir, processed_dir=study.processed_dir, verbose=False)
    later.signals, later.returns, later.universe = study.signals, study.returns, study.universe
    loaded = later.load_evaluation()["ic_monthly"]
    pd.testing.assert_frame_equal(loaded, original, check_dtype=False)
    table = later.infer_signals(registry_path=registry)["inference"]
    assert (table["m"] == 11).all()
    assert len(pd.read_csv(registry)) == 11


def test_loading_an_evaluation_that_was_never_saved_is_an_error(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31"], "status": ["ok"], "format": ["old"],
                  "file": ["a.zip"]}).to_csv(raw / "manifest.csv", index=False)
    empty = SignalStudy(raw_dir=raw, processed_dir=tmp_path / "p", verbose=False)
    with pytest.raises(FileNotFoundError):
        empty.load_evaluation()


def test_infer_signals_does_not_log_any_trial(study, tmp_path):
    registry = tmp_path / "trials.csv"
    study.evaluate_signals(registry_path=registry)
    before = len(pd.read_csv(registry))
    study.infer_signals(registry_path=registry)
    assert len(pd.read_csv(registry)) == before == 11


def test_a_signal_passes_only_with_the_right_sign_and_a_small_holm_p_value(study, tmp_path):
    registry = tmp_path / "trials.csv"
    study.evaluate_signals(registry_path=registry)
    table = study.infer_signals(registry_path=registry)["inference"]
    expected = (table["mean_ic_neutral"] > 0) & (table["holm"] < 0.05)
    assert list(table["passes"]) == list(expected)
