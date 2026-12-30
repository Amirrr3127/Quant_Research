"""SignalStudy.run_validation: the week 9 checks on the portfolio results.

Spec: docs/specs/validation.md. Needs cvxpy, so this file skips where it is not installed. The
build runs once for the whole module because it is slow.
"""
import numpy as np
import pandas as pd
import pytest
from signal_helpers import monthly_rate_panel

pytest.importorskip("cvxpy")

from quant_research.common.trial_registry import count_trials
from quant_research.projects.india_equity_signals.signal_study import SignalStudy

N_NAMES, N_MONTHS = 120, 60
SIGNALS = ["mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"]


def make_study(tmp_path):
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
    values = {f"S{i:03d}": 5e8 for i in range(N_NAMES)}
    s.returns, s.universe, _ = monthly_rate_panel(0.0005 + z, values=values)
    isins = sorted(s.universe["isin"].unique())
    s.company_panel = pd.DataFrame({"isin": isins, "raw_isin": isins})
    sectors = ["Financial Services", "Healthcare", "Power", "Chemicals"]
    rows = [f"Name {i},{sectors[i % 4]},SYM{i},EQ,{isin}" for i, isin in enumerate(isins[:100])]
    path = tmp_path / "ind_nifty500list.csv"
    path.write_text("Company Name,Industry,Symbol,Series,ISIN Code\n" + "\n".join(rows) + "\n",
                    encoding="utf-8")
    s.build_signals(min_market_names=50)
    s.neutralise_signals(sector_file=path)
    return s


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("validation")
    study = make_study(tmp)
    registry = tmp / "trials.csv"
    study.build_portfolios(registry_path=registry)
    baseline = study.portfolios["monthly"].copy()
    out = study.run_validation(registry_path=registry)
    return study, out, registry, baseline, tmp


def test_it_needs_the_portfolios_first(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31"], "status": ["ok"], "format": ["old"],
                  "file": ["a.zip"]}).to_csv(raw / "manifest.csv", index=False)
    fresh = SignalStudy(raw_dir=raw, processed_dir=tmp_path / "p", verbose=False)
    with pytest.raises(RuntimeError):
        fresh.run_validation(registry_path=tmp_path / "t.csv")
    with pytest.raises(FileNotFoundError):
        fresh.load_portfolios()


def test_exactly_the_two_sensitivity_cells_are_logged_as_new_trials(ran):
    _, _, registry, _, _ = ran
    assert count_trials(registry) == 5                       # 3 portfolios plus 2 cells
    logged = pd.read_csv(registry)
    assert list(logged["signal"].iloc[3:]) == ["portfolio_B_cap1", "portfolio_C_rate025"]


def test_the_baseline_results_do_not_change(ran):
    study, _, _, baseline, _ = ran
    pd.testing.assert_frame_equal(study.portfolios["monthly"], baseline)


def test_the_audit_finds_no_estimation_that_sees_the_future(ran):
    _, out, _, _, _ = ran
    audit = out["audit"]
    assert len(audit) == len(out["candidates"])
    assert not audit["leaks"].any()
    assert (audit["gap_months"] >= 2).all()


def test_the_fold_report_covers_every_month_once_for_a_b_and_c(ran):
    _, out, _, _, _ = ran
    folds = out["folds"]
    assert set(folds["variant"]) == {"A", "B", "C"}
    a = folds[folds["variant"] == "A"]
    assert list(a["fold"]) == [1, 2, 3, 4, 5]
    assert a["n_months"].sum() == len(out["candidates"])


def test_the_deflated_sharpe_ratio_uses_the_registry_count_and_both_variance_choices(ran):
    _, out, _, _, _ = ran
    dsr = out["dsr"].set_index("strategy")
    assert set(dsr.index) == {"A", "B", "C", "ls_mom_12_1_neutral"}
    assert (dsr["n_trials"] == 5).all()
    assert dsr[["dsr", "dsr_observed_v"]].stack().between(0, 1).all()
    assert {"annual_sharpe", "se", "sr0", "sr0_observed_v", "passes_095"} <= set(dsr.columns)
    assert (dsr["se"] > 0).all()


def test_pbo_runs_over_every_trial_that_has_a_return_series(ran):
    _, out, _, _, _ = ran
    pbo = out["pbo"]
    # five signals raw and neutralised, H6, three portfolios and two sensitivity cells
    assert pbo["n_candidates"] == 16
    assert pbo["n_splits"] == 252
    assert 0.0 <= pbo["pbo"] <= 1.0
    assert len(out["pbo_logits"]) == 252
    assert set(out["candidates"].columns) >= {"A", "B", "C", "B_cap1", "C_rate025", "H6"}


def test_sharpe_differences_are_reported_with_standard_errors(ran):
    _, out, _, _, _ = ran
    diffs = out["sharpe_differences"].set_index("comparison")
    assert list(diffs.index) == ["A_vs_B", "B_vs_C"]
    assert (diffs["se"] > 0).all()
    assert diffs["diff"].to_numpy() == pytest.approx((diffs["t"] * diffs["se"]).to_numpy())


def test_every_sub_period_and_regime_is_reported(ran):
    _, out, _, _, _ = ran
    sub = out["subperiods"]
    assert {"third_1", "third_2", "third_3"} <= set(sub["label"])
    assert set(sub["variant"]) == {"A", "B", "C", "ls_mom_12_1_raw"}
    assert sub[sub["sharpe"].notna()]["se"].notna().all()
    labels = set(out["regimes"]["label"])
    assert {"high_vol=True", "high_vol=False", "sharp_rebound=True", "sharp_rebound=False",
            "market_up=True", "market_up=False"} <= labels


def test_the_predicted_weakening_check_covers_all_five_signals(ran):
    _, out, _, _, _ = ran
    halves = out["ic_halves"]
    assert list(halves["signal"]) == SIGNALS
    assert {"first", "second", "change"} <= set(halves.columns)


def test_the_sensitivity_table_sets_each_cell_beside_its_baseline(ran):
    _, out, _, _, _ = ran
    table = out["sensitivity"].set_index("cell")
    assert list(table.index) == ["B", "B_cap1", "C", "C_rate025"]
    assert table.loc["B_cap1", "baseline"] == "B" and table.loc["C_rate025", "baseline"] == "C"
    assert (table["net_se"] > 0).all()
    assert table.loc["C_rate025", "mean_turnover"] < table.loc["C", "mean_turnover"]


def test_the_reports_are_written_to_disk(ran):
    study, _, _, _, _ = ran
    for name in ("audit", "folds", "dsr", "pbo", "pbo_logits", "sharpe_differences",
                 "subperiods", "regimes", "ic_halves", "sensitivity"):
        assert (study.processed_dir / f"validation_{name}.csv").exists()
    assert "run_validation" in study.done


def test_a_later_session_can_load_the_saved_portfolios_and_get_the_same_results(ran, tmp_path):
    study, out, _, _, _ = ran
    later = make_study(tmp_path)
    later.processed_dir = study.processed_dir                # where portfolio_monthly.csv lives
    loaded = later.load_portfolios()
    assert set(loaded["monthly"]["variant"]) == {"A", "B", "C"}
    again = later.run_validation(registry_path=tmp_path / "other_trials.csv")
    first = out["dsr"].set_index("strategy")["annual_sharpe"]
    second = again["dsr"].set_index("strategy")["annual_sharpe"]
    for name in ("A", "B", "C"):
        assert second[name] == pytest.approx(first[name], rel=1e-6)
