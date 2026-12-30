"""SignalStudy.build_portfolios: three portfolio variants on the neutralised signals, net of costs.

Spec: docs/specs/portfolio.md. Needs cvxpy, so this file skips where it is not installed.
"""
import numpy as np
import pandas as pd
import pytest
from signal_helpers import last_per_month, monthly_rate_panel, uniform_calendar

pytest.importorskip("cvxpy")

from quant_research.common.trial_registry import count_trials
from quant_research.projects.india_equity_signals.signal_study import SignalStudy

N_NAMES, N_MONTHS = 120, 60
VARIANTS = ["A", "B", "C"]


def persistent_panel(seed=3):
    rng = np.random.default_rng(seed)
    z = np.zeros((N_MONTHS, N_NAMES))
    for m in range(1, N_MONTHS):
        z[m] = 0.9 * z[m - 1] + rng.normal(0, 0.0008, N_NAMES)
    values = {f"S{i:03d}": 5e8 for i in range(N_NAMES)}        # Rs 50 crore traded a day each
    return monthly_rate_panel(0.0005 + z, values=values)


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


@pytest.fixture
def built(study, tmp_path):
    registry = tmp_path / "trials.csv"
    return study, study.build_portfolios(registry_path=registry), registry


def test_it_needs_the_neutralised_signals_first(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31"], "status": ["ok"], "format": ["old"],
                  "file": ["a.zip"]}).to_csv(raw / "manifest.csv", index=False)
    fresh = SignalStudy(raw_dir=raw, processed_dir=tmp_path / "p", verbose=False)
    with pytest.raises(RuntimeError):
        fresh.build_portfolios(registry_path=tmp_path / "t.csv")


def test_the_summary_has_one_row_per_variant_with_gross_and_net_sharpe(built):
    _, out, _ = built
    summary = out["summary"].set_index("variant")
    assert list(summary.index) == VARIANTS
    for col in ("gross_sharpe", "gross_se", "net_sharpe", "net_se", "mean_turnover",
                "mean_cost_bps", "n_months", "max_violation", "status_counts"):
        assert col in summary.columns
    assert (summary["n_months"] == summary["n_months"].iloc[0]).all()


def test_the_simulation_starts_once_24_months_of_ic_are_known_and_ends_with_the_data(built):
    _, out, _ = built
    monthly = out["monthly"]
    ends = last_per_month(uniform_calendar(N_MONTHS))
    assert monthly["date"].min() == ends[38]       # in-sample row 25: index 13 + 25
    assert monthly["date"].max() == ends[57]       # the last decision with a forward return
    assert out["summary"]["n_months"].iloc[0] == 20


def test_every_variant_satisfies_every_constraint_on_every_month(built):
    _, out, _ = built
    assert (out["summary"]["max_violation"] <= 1e-6).all()
    assert (out["monthly"]["max_violation"] <= 1e-6).all()


def test_costs_lower_the_return_and_net_is_gross_minus_cost(built):
    _, out, _ = built
    monthly = out["monthly"]
    assert (monthly["cost"] > 0).all()
    assert np.allclose(monthly["net"], monthly["gross"] - monthly["cost"], atol=1e-15, rtol=0)
    summary = out["summary"].set_index("variant")
    assert (summary["mean_cost_bps"] > 0).all()


def test_the_cost_grid_reprices_variants_b_and_c_nine_ways_each(built):
    _, out, _ = built
    grid = out["cost_grid"]
    assert set(grid["variant"]) == {"B", "C"}
    assert len(grid) == 18
    for variant in ("B", "C"):
        base = grid[(grid["variant"] == variant) & (grid["spread_bps"] == 10)
                    & (grid["impact"] == 1.0)].iloc[0]
        row = out["summary"].set_index("variant").loc[variant]
        assert base["net_sharpe"] == pytest.approx(row["net_sharpe"])
        assert base["mean_cost_bps"] == pytest.approx(row["mean_cost_bps"])


def test_exactly_three_trials_are_logged(built):
    _, _, registry = built
    assert count_trials(registry) == 3
    logged = pd.read_csv(registry)
    assert list(logged["signal"]) == ["portfolio_A", "portfolio_B", "portfolio_C"]
    assert (logged["data_window"] == "2013-01-31/2024-10-31").all()


def test_saved_weights_are_dollar_neutral_and_within_the_position_cap(built):
    study, _, _ = built
    weights = pd.read_parquet(study.processed_dir / "portfolio_weights.parquet")
    assert set(weights["variant"]) == set(VARIANTS)
    by_month = weights.groupby(["variant", "month_end"])["weight"]
    assert by_month.sum().abs().max() < 1e-6
    assert weights["weight"].abs().max() <= 0.02 + 1e-6
    assert by_month.apply(lambda w: w.abs().sum()).max() <= 2.0 + 1e-6


def test_the_reports_are_written_to_disk(built):
    study, _, _ = built
    for name in ("portfolio_summary", "portfolio_cost_grid", "portfolio_monthly"):
        assert (study.processed_dir / f"{name}.csv").exists()
    assert (study.processed_dir / "portfolio_weights.parquet").exists()
    assert "build_portfolios" in study.done
