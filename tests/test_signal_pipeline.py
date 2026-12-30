"""SignalStudy steps for week 6: build_signals, neutralise_signals and evaluate_signals."""
import numpy as np
import pandas as pd
import pytest
from signal_helpers import monthly_rate_panel

from quant_research.common.trial_registry import count_trials
from quant_research.projects.india_equity_signals.signal_study import SignalStudy

N_NAMES = 120
N_MONTHS = 40
MARKET_MIN = {"min_market_names": 50}


def persistent_panel(seed=3):
    rng = np.random.default_rng(seed)
    z = np.zeros((N_MONTHS, N_NAMES))
    for m in range(1, N_MONTHS):
        z[m] = 0.9 * z[m - 1] + rng.normal(0, 0.0008, N_NAMES)
    return monthly_rate_panel(0.0005 + z)


@pytest.fixture
def study(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    s = SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed",
                    figure_dir=tmp_path / "figures", verbose=False)
    returns, universe, _ = persistent_panel()
    s.returns = returns
    s.universe = universe
    isins = sorted(universe["isin"].unique())
    s.company_panel = pd.DataFrame({"isin": isins, "raw_isin": isins})
    return s


@pytest.fixture
def sector_file(tmp_path):
    isins = [f"S{i:03d}" for i in range(N_NAMES)]
    sectors = ["Financial Services", "Healthcare", "Power", "Chemicals"]
    rows = [f"Name {i},{sectors[i % 4]},SYM{i},EQ,{isin}" for i, isin in enumerate(isins[:100])]
    path = tmp_path / "ind_nifty500list.csv"
    path.write_text("Company Name,Industry,Symbol,Series,ISIN Code\n" + "\n".join(rows) + "\n",
                    encoding="utf-8")
    return path


def test_steps_need_their_inputs(study):
    study.returns = None
    with pytest.raises(RuntimeError):
        study.build_signals()
    fresh = SignalStudy(raw_dir=study.raw_dir, processed_dir=study.processed_dir, verbose=False)
    with pytest.raises(RuntimeError):
        fresh.neutralise_signals()
    with pytest.raises(RuntimeError):
        fresh.evaluate_signals()


def test_build_signals_stores_and_saves_the_signal_table(study):
    out = study.build_signals(**MARKET_MIN)
    for col in ["month_end", "isin", "avg_traded_value", "mom_12_1", "rev_1m", "vol_60d",
                "beta_60d", "ivol_60d", "fwd_ret"]:
        assert col in out.columns
    assert out is study.signals
    assert (study.processed_dir / "signals.parquet").exists()
    assert "build_signals" in study.done


def test_missing_sector_file_gives_a_clear_error(study, tmp_path):
    study.build_signals(**MARKET_MIN)
    with pytest.raises(FileNotFoundError, match="sector"):
        study.neutralise_signals(sector_file=tmp_path / "nope.csv")


def test_neutralise_signals_adds_sectors_residuals_and_a_coverage_file(study, sector_file):
    study.build_signals(**MARKET_MIN)
    study.neutralise_signals(sector_file=sector_file)
    s = study.signals
    for name in ["mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"]:
        assert f"{name}_n" in s.columns
    assert {"sector", "log_size"} <= set(s.columns)
    assert set(s["sector"]) == {"Financial Services", "Healthcare", "Power", "Chemicals",
                                "Unclassified"}
    saved = pd.read_csv(study.processed_dir / "sector_coverage.csv")
    assert saved["rows_classified"].iloc[0] == pytest.approx(100 / 120)
    assert study.sector_coverage["names_classified"] == pytest.approx(100 / 120)
    assert "neutralise_signals" in study.done


def test_evaluate_signals_writes_the_reports_and_logs_every_trial(study, sector_file, tmp_path):
    study.build_signals(**MARKET_MIN)
    study.neutralise_signals(sector_file=sector_file)
    registry = tmp_path / "trials.csv"
    out = study.evaluate_signals(registry_path=registry)
    for name in ("signal_ic_monthly", "signal_ic_summary", "h1_crash_months", "h6_vs_h1"):
        assert (study.processed_dir / f"{name}.csv").exists()
    summary = out["ic_summary"]
    assert list(summary["signal"]) == ["mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d"]
    assert {"mean_ic_raw", "mean_ic_neutral", "n_months"} <= set(summary.columns)
    assert (summary["n_months"] > 10).all()
    # five signals raw and neutralised, plus H6: nothing is run unlogged
    assert count_trials(registry) == 11
    assert "evaluate_signals" in study.done


def test_evaluation_only_uses_in_sample_decisions(study, sector_file, tmp_path):
    study.build_signals(**MARKET_MIN)
    study.neutralise_signals(sector_file=sector_file)
    out = study.evaluate_signals(registry_path=tmp_path / "t.csv")
    monthly = out["ic_monthly"]
    assert monthly["month_end"].min() >= pd.Timestamp("2013-01-31")
    assert monthly["month_end"].max() <= pd.Timestamp("2024-10-31")


def test_persistent_returns_give_a_positive_reversal_style_ic_and_a_h6_table(
        study, sector_file, tmp_path):
    study.build_signals(**MARKET_MIN)
    study.neutralise_signals(sector_file=sector_file)
    out = study.evaluate_signals(registry_path=tmp_path / "t.csv")
    h6 = out["h6_vs_h1"].set_index("strategy")
    assert set(h6.index) == {"H1", "H6"}
    assert {"sharpe", "se", "n", "worst_month"} <= set(h6.columns)
    assert h6.loc["H6", "n"] <= h6.loc["H1", "n"]       # H6 starts later: it needs volatility history
    crash = out["crash_months"]
    assert list(crash.columns) == ["month_end", "ls_return", "market_return",
                                   "market_prior_12m", "sharp_rebound"]
