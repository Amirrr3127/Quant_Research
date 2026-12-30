"""Sectors and neutralisation: remove beta, size and sector exposure from a signal each month.

Spec: docs/specs/signals.md. The sector list is the NSE Nifty 500 constituent file.
"""
import numpy as np
import pandas as pd
import pytest

from quant_research.projects.india_equity_signals import neutralise as nz

CSV_HEADER = "Company Name,Industry,Symbol,Series,ISIN Code\n"


def write_sector_file(path, rows):
    lines = [f"{name},{industry},{sym},EQ,{isin}" for name, industry, sym, isin in rows]
    path.write_text(CSV_HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    return path


def exposure_frame(n_months=3, n_names=120, seed=0):
    rng = np.random.default_rng(seed)
    sectors = np.array(["Banks", "IT", "Pharma", "Autos"])
    rows = []
    for m in range(n_months):
        end = pd.Timestamp("2020-01-31") + pd.offsets.MonthEnd(m)
        rows.append(pd.DataFrame({
            "month_end": end, "isin": [f"N{i:03d}" for i in range(n_names)],
            "beta_60d": rng.normal(1.0, 0.3, n_names),
            "log_size": rng.normal(10.0, 1.0, n_names),
            "sector": sectors[rng.integers(0, 4, n_names)],
            "signal": rng.normal(size=n_names),
        }))
    return pd.concat(rows, ignore_index=True)


def design(frame, columns, with_sector=True):
    parts = [np.ones((len(frame), 1))] + [frame[[c]].to_numpy() for c in columns]
    if with_sector:
        parts.append(pd.get_dummies(frame["sector"]).to_numpy(dtype=float))
    return np.hstack(parts)


# ---------------------------------------------------------------- sector file

def test_load_sectors_reads_isin_and_industry(tmp_path):
    path = write_sector_file(tmp_path / "list.csv", [
        ("Alpha Ltd.", "Financial Services", "ALPHA", "INE000A01010"),
        ("Beta Ltd.", "Healthcare", "BETA", "INE000B01011"),
    ])
    out = nz.load_sectors(path)
    assert list(out.columns) == ["isin", "sector"]
    assert dict(zip(out["isin"], out["sector"])) == {
        "INE000A01010": "Financial Services", "INE000B01011": "Healthcare"}


def test_company_sector_follows_any_isin_of_the_company():
    panel = pd.DataFrame({
        "isin": ["OLD", "OLD", "SOLO", "NONE"],
        "raw_isin": ["OLD", "NEW", "SOLO", "NONE"],
    })
    sectors = pd.DataFrame({"isin": ["NEW", "SOLO"], "sector": ["Healthcare", "Power"]})
    out = dict(zip(*nz.company_sectors(panel, sectors).T.to_numpy()))
    assert out == {"OLD": "Healthcare", "SOLO": "Power", "NONE": nz.UNCLASSIFIED}


def test_company_sectors_has_one_row_per_company():
    panel = pd.DataFrame({"isin": ["A", "A", "B"], "raw_isin": ["A", "A2", "B"]})
    sectors = pd.DataFrame({"isin": ["A", "A2"], "sector": ["Power", "Power"]})
    out = nz.company_sectors(panel, sectors)
    assert list(out.columns) == ["isin", "sector"]
    assert not out["isin"].duplicated().any()


def test_sector_coverage_counts_universe_rows_and_names():
    universe = pd.DataFrame({
        "month_end": pd.to_datetime(["2020-01-31"] * 3 + ["2021-01-29"] * 3),
        "isin": ["A", "B", "C", "A", "B", "C"],
    })
    sectors = pd.DataFrame({"isin": ["A", "B", "C"],
                            "sector": ["Power", "Power", nz.UNCLASSIFIED]})
    out = nz.sector_coverage(universe, sectors)
    assert out["rows_classified"] == pytest.approx(4 / 6)
    assert out["names_classified"] == pytest.approx(2 / 3)
    assert out["by_year"][2020] == pytest.approx(2 / 3)


# -------------------------------------------------------------- neutralisation

def test_residual_is_orthogonal_to_every_exposure():
    frame = exposure_frame()
    frame["resid"] = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    for _, g in frame.groupby("month_end"):
        x = design(g, ["beta_60d", "log_size"])
        assert np.abs(x.T @ g["resid"].to_numpy()).max() < 1e-8


def test_residual_has_mean_zero_and_zero_correlation_with_size():
    frame = exposure_frame()
    frame["signal"] = 2.0 * frame["log_size"] + frame["signal"]
    frame["resid"] = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    for _, g in frame.groupby("month_end"):
        assert g["resid"].mean() == pytest.approx(0.0, abs=1e-10)
        assert np.corrcoef(g["resid"], g["log_size"])[0, 1] == pytest.approx(0.0, abs=1e-9)


def test_a_signal_made_only_of_exposures_neutralises_to_zero():
    frame = exposure_frame()
    effect = frame["sector"].map({"Banks": 1.0, "IT": -2.0, "Pharma": 0.5, "Autos": 3.0})
    frame["signal"] = effect + 0.7 * frame["beta_60d"] - 1.2 * frame["log_size"]
    resid = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    assert resid.abs().max() < 1e-8


def test_without_the_sector_columns_sector_effects_stay_in_the_residual():
    frame = exposure_frame()
    frame["signal"] = frame["sector"].map({"Banks": 1.0, "IT": -2.0, "Pharma": 0.5, "Autos": 3.0})
    with_sector = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    without = nz.neutralise(frame, "signal", ("beta_60d", "log_size"), use_sector=False)
    assert with_sector.abs().max() < 1e-8
    assert without.abs().max() > 0.1


def test_rows_with_a_missing_signal_or_exposure_get_no_residual_and_do_not_distort_others():
    frame = exposure_frame(n_months=1)
    frame.loc[frame.index[:5], "signal"] = np.nan
    frame.loc[frame.index[5:8], "beta_60d"] = np.nan
    resid = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    assert resid.iloc[:8].isna().all()
    assert resid.iloc[8:].notna().all()
    good = frame.iloc[8:]
    assert np.abs(design(good, ["beta_60d", "log_size"]).T @ resid.iloc[8:].to_numpy()).max() < 1e-8


def test_months_with_too_few_names_have_no_residual():
    frame = exposure_frame(n_months=2, n_names=120)
    first = frame["month_end"].min()
    frame = frame.drop(frame[frame["month_end"] == first].index[:40])      # 80 names left
    resid = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    assert resid[frame["month_end"] == first].isna().all()
    assert resid[frame["month_end"] != first].notna().all()


def test_result_keeps_the_input_index_and_does_not_change_the_input():
    frame = exposure_frame()
    shuffled = frame.sample(frac=1.0, random_state=1)
    before = shuffled.copy()
    resid = nz.neutralise(shuffled, "signal", ("beta_60d", "log_size"))
    pd.testing.assert_frame_equal(shuffled, before)
    assert resid.index.equals(shuffled.index)
    again = nz.neutralise(frame, "signal", ("beta_60d", "log_size"))
    assert resid.sort_index().to_numpy() == pytest.approx(again.sort_index().to_numpy())


def test_the_beta_signal_is_not_neutralised_against_itself():
    assert nz.EXPOSURES["beta_60d"] == ("log_size",)
    for name in ("mom_12_1", "rev_1m", "vol_60d", "ivol_60d"):
        assert nz.EXPOSURES[name] == ("beta_60d", "log_size")


def test_neutralise_signals_adds_a_residual_column_per_signal_and_the_size_column():
    frame = exposure_frame()
    for name in nz.EXPOSURES:
        frame[name] = frame.get(name, frame["signal"])
    frame["avg_traded_value"] = np.exp(frame["log_size"])
    out = nz.neutralise_signals(frame.drop(columns=["log_size"]))
    for name in nz.EXPOSURES:
        assert f"{name}_n" in out.columns
    assert out["log_size"].to_numpy() == pytest.approx(frame["log_size"].to_numpy())
    assert out["mom_12_1_n"].notna().all()
    assert out["beta_60d_n"].notna().all()
