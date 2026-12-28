import pandas as pd
import pytest

from quant_research.projects.india_equity_signals.signal_study import SignalStudy

pre = pytest.importorskip("quant_research.common.preprocessing")
plots = pytest.importorskip("quant_research.projects.india_equity_signals.survivorship_plots")

RULES = {
    "top_n": 5,
    "min_price": 10.0,
    "min_history_days": 20,
    "liquidity_window_days": 10,
    "recent_trade_days": 5,
}

GAP_COLUMNS = ["month_end", "n_pit", "n_survivor", "n_missing", "n_replacements",
               "pct_missing", "tv_pit", "tv_missing", "pct_tv_missing"]
SUMMARY_KEYS = {"mean_pct_missing", "max_pct_missing", "mean_pct_tv_missing",
                "max_pct_tv_missing", "n_names", "n_vanished", "pct_vanished"}

M1, M2, M3 = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28"), pd.Timestamp("2020-03-31")


def skip_last_day(panel, isin):
    """Remove one name's row on the panel's last date only: a live stock with no trade that day."""
    last = panel["date"].max()
    return panel[~((panel["isin"] == isin) & (panel["date"] == last))].reset_index(drop=True)


def hand_frames():
    """Point-in-time and survivor-only universes small enough to check by hand.

    Jan: A, B, C in the point-in-time list; the survivor list has A, B and D (D replaces C).
    Feb: same names in both. Mar: C is the only name and the survivor list is empty.
    """
    pit = pd.DataFrame({
        "month_end": [M1, M1, M1, M2, M2, M3],
        "isin": ["A", "B", "C", "A", "B", "C"],
        "avg_traded_value": [50.0, 30.0, 20.0, 50.0, 30.0, 10.0],
    })
    survivor = pd.DataFrame({
        "month_end": [M1, M1, M1, M2, M2],
        "isin": ["A", "B", "D", "A", "B"],
        "avg_traded_value": [50.0, 30.0, 15.0, 50.0, 30.0],
    })
    return pit, survivor


def hand_vanished():
    return pd.DataFrame({
        "isin": ["A", "B", "C", "D"],
        "first_date": pd.to_datetime(["2020-01-01"] * 4),
        "last_date": pd.to_datetime(["2021-02-23", "2021-02-23", "2020-06-18", "2021-02-23"]),
        "vanished": [False, False, True, False],
    })


# ---------------------------------------------------------------- alive_isins

def test_alive_means_traded_within_the_last_n_market_days(panel_factory):
    panel = skip_last_day(panel_factory(isins=("AAA", "BBB", "CCC"), spans={"CCC": (None, 140)}),
                          "BBB")
    assert pre.alive_isins(panel, 1) == {"AAA"}
    assert pre.alive_isins(panel, 10) == {"AAA", "BBB"}


def test_alive_window_longer_than_the_data_keeps_every_name(panel_factory):
    panel = panel_factory(isins=("AAA", "CCC"), spans={"CCC": (None, 140)})
    assert pre.alive_isins(panel, 10_000) == {"AAA", "CCC"}


def test_alive_window_must_be_at_least_one_day(panel_factory):
    with pytest.raises(ValueError):
        pre.alive_isins(panel_factory(), 0)


def test_default_alive_window_matches_the_spec_ten_days():
    assert pre.ALIVE_WITHIN_DAYS == 10


# ------------------------------------------------------ survivor_only_universe

def test_survivor_universe_keeps_a_live_name_that_skipped_the_last_day(panel_factory):
    panel = skip_last_day(panel_factory(isins=("AAA", "BBB")), "BBB")
    assert "BBB" in set(pre.survivor_only_universe(panel, **RULES)["isin"])


def test_survivor_universe_drops_that_name_when_the_window_is_one_day(panel_factory):
    panel = skip_last_day(panel_factory(isins=("AAA", "BBB")), "BBB")
    out = pre.survivor_only_universe(panel, alive_within_days=1, **RULES)
    assert "BBB" not in set(out["isin"])
    assert "AAA" in set(out["isin"])


def test_survivor_universe_still_drops_names_that_really_stopped_trading(panel_factory):
    panel = panel_factory(isins=("AAA", "GONE"), spans={"GONE": (None, 140)})
    assert "GONE" not in set(pre.survivor_only_universe(panel, **RULES)["isin"])


# ------------------------------------------------------------- survivorship_gap

def test_gap_has_the_documented_columns_one_row_per_month_sorted():
    pit, survivor = hand_frames()
    gap = pre.survivorship_gap(pit, survivor)
    assert list(gap.columns) == GAP_COLUMNS
    assert list(gap["month_end"]) == [M1, M2, M3]


def test_gap_january_counts_and_percentages_match_a_hand_calculation():
    pit, survivor = hand_frames()
    row = pre.survivorship_gap(pit, survivor).set_index("month_end").loc[M1]
    assert (row["n_pit"], row["n_survivor"], row["n_missing"], row["n_replacements"]) == (3, 3, 1, 1)
    assert row["pct_missing"] == pytest.approx(100 / 3)
    assert row["tv_pit"] == pytest.approx(100.0)
    assert row["tv_missing"] == pytest.approx(20.0)
    assert row["pct_tv_missing"] == pytest.approx(20.0)


def test_gap_is_zero_when_the_two_universes_agree():
    pit, survivor = hand_frames()
    row = pre.survivorship_gap(pit, survivor).set_index("month_end").loc[M2]
    assert (row["n_missing"], row["n_replacements"]) == (0, 0)
    assert row["pct_missing"] == 0.0
    assert row["pct_tv_missing"] == 0.0


def test_gap_is_total_when_the_survivor_list_is_empty_for_a_month():
    pit, survivor = hand_frames()
    row = pre.survivorship_gap(pit, survivor).set_index("month_end").loc[M3]
    assert (row["n_survivor"], row["n_missing"], row["n_replacements"]) == (0, 1, 0)
    assert row["pct_missing"] == pytest.approx(100.0)
    assert row["pct_tv_missing"] == pytest.approx(100.0)


def test_gap_of_a_universe_against_itself_is_zero_everywhere():
    pit, _ = hand_frames()
    gap = pre.survivorship_gap(pit, pit)
    assert (gap["n_missing"] == 0).all()
    assert (gap["pct_missing"] == 0).all()
    assert (gap["pct_tv_missing"] == 0).all()


def test_gap_does_not_change_its_inputs():
    pit, survivor = hand_frames()
    pit_before, survivor_before = pit.copy(), survivor.copy()
    pre.survivorship_gap(pit, survivor)
    pd.testing.assert_frame_equal(pit, pit_before)
    pd.testing.assert_frame_equal(survivor, survivor_before)


# -------------------------------------------------------------- vanished_names

def test_vanished_names_lists_every_name_that_was_ever_in_the_universe(panel_factory):
    panel = panel_factory(isins=("AAA", "GONE", "PENNY"), spans={"GONE": (None, 140)},
                          base_prices={"PENNY": 1.0})
    universe = pre.build_universe(panel, **RULES)
    out = pre.vanished_names(panel, universe)
    assert list(out.columns) == ["isin", "first_date", "last_date", "vanished"]
    assert set(out["isin"]) == set(universe["isin"]) == {"AAA", "GONE"}
    assert not out["isin"].duplicated().any()


def test_vanished_flag_and_dates_for_a_name_that_stops_trading(panel_factory):
    panel = panel_factory(isins=("AAA", "GONE"), spans={"GONE": (None, 140)})
    out = pre.vanished_names(panel, pre.build_universe(panel, **RULES)).set_index("isin")
    gone_dates = panel.loc[panel["isin"] == "GONE", "date"]
    assert bool(out.loc["GONE", "vanished"]) is True
    assert out.loc["GONE", "first_date"] == gone_dates.min()
    assert out.loc["GONE", "last_date"] == gone_dates.max()
    assert bool(out.loc["AAA", "vanished"]) is False


def test_name_that_skipped_only_the_last_day_is_not_vanished_by_default(panel_factory):
    panel = skip_last_day(panel_factory(isins=("AAA", "BBB")), "BBB")
    universe = pre.build_universe(panel, **RULES)
    default = pre.vanished_names(panel, universe).set_index("isin")
    strict = pre.vanished_names(panel, universe, alive_within_days=1).set_index("isin")
    assert bool(default.loc["BBB", "vanished"]) is False
    assert bool(strict.loc["BBB", "vanished"]) is True


# ------------------------------------------------------------------- summary

def test_summary_numbers_match_a_hand_calculation():
    pit, survivor = hand_frames()
    gap = pre.survivorship_gap(pit, survivor)
    summary = pre.survivorship_summary(gap, hand_vanished())
    assert set(summary) == SUMMARY_KEYS
    assert summary["mean_pct_missing"] == pytest.approx((100 / 3 + 0 + 100) / 3)
    assert summary["max_pct_missing"] == pytest.approx(100.0)
    assert summary["mean_pct_tv_missing"] == pytest.approx((20 + 0 + 100) / 3)
    assert summary["max_pct_tv_missing"] == pytest.approx(100.0)
    assert (summary["n_names"], summary["n_vanished"]) == (4, 1)
    assert summary["pct_vanished"] == pytest.approx(25.0)


# --------------------------------------------------------------- sensitivity

def test_sensitivity_has_one_row_per_window_and_a_stricter_window_finds_more_loss(panel_factory):
    panel = skip_last_day(panel_factory(isins=("AAA", "BBB", "GONE"), spans={"GONE": (None, 140)}),
                          "BBB")
    pit = pre.build_universe(panel, **RULES)
    out = pre.survivorship_sensitivity(panel, pit, windows=(1, 10), **RULES)
    assert list(out["alive_within_days"]) == [1, 10]
    assert SUMMARY_KEYS <= set(out.columns)
    strict, default = out.iloc[0], out.iloc[1]
    assert (strict["n_vanished"], default["n_vanished"]) == (2, 1)
    assert strict["mean_pct_missing"] > default["mean_pct_missing"]


# ------------------------------------------------------------------- the plot

def test_gap_plot_is_one_panel_with_two_lines():
    pit, survivor = hand_frames()
    fig = plots.plot_gap(pre.survivorship_gap(pit, survivor))
    assert len(fig.axes) == 1
    assert len(fig.axes[0].lines) == 2


def test_vanished_plot_is_one_panel_of_bars():
    pit, survivor = hand_frames()
    fig = plots.plot_vanished(pre.survivorship_gap(pit, survivor), hand_vanished())
    assert len(fig.axes) == 1
    assert len(fig.axes[0].lines) == 0


def test_plot_counts_vanished_names_per_year_including_years_with_none():
    pit, survivor = hand_frames()
    gap = pre.survivorship_gap(pit, survivor)
    vanished = pd.DataFrame({
        "isin": ["A", "B", "C"],
        "first_date": pd.to_datetime(["2020-01-01"] * 3),
        "last_date": pd.to_datetime(["2020-06-18", "2022-03-02", "2022-09-30"]),
        "vanished": [True, True, True],
    })
    fig = plots.plot_vanished(gap, vanished)
    heights = [p.get_height() for p in fig.axes[0].patches]
    assert heights == [1, 0, 2]


def test_plot_handles_no_vanished_names():
    pit, survivor = hand_frames()
    gap = pre.survivorship_gap(pit, survivor)
    vanished = hand_vanished().iloc[0:0]
    fig = plots.plot_vanished(gap, vanished)
    assert all(p.get_height() == 0 for p in fig.axes[0].patches)


def test_plots_save_png_files_and_create_the_folder(tmp_path):
    pit, survivor = hand_frames()
    gap = pre.survivorship_gap(pit, survivor)
    gap_path = tmp_path / "figs" / "gap.png"
    vanished_path = tmp_path / "figs" / "vanished.png"
    plots.plot_gap(gap, path=gap_path)
    plots.plot_vanished(gap, hand_vanished(), path=vanished_path)
    for path in (gap_path, vanished_path):
        assert path.exists()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ----------------------------------------------- SignalStudy.survivorship_report

@pytest.fixture
def study(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    return SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed",
                       figure_dir=tmp_path / "figures", verbose=False)


def test_report_needs_the_prices_to_be_loaded_first(study):
    with pytest.raises(RuntimeError):
        study.survivorship_report(**RULES)


def test_report_writes_three_csvs_and_the_figure(study, panel_factory):
    study.prices_raw = skip_last_day(
        panel_factory(isins=("AAA", "BBB", "GONE"), spans={"GONE": (None, 140)}), "BBB")
    study.survivorship_report(windows=(1, 10), **RULES)
    for name in ("survivorship_gap", "survivorship_vanished", "survivorship_sensitivity"):
        assert (study.processed_dir / f"{name}.csv").exists()
    assert (study.figure_dir / "survivorship_gap.png").exists()
    assert (study.figure_dir / "survivorship_vanished.png").exists()
    assert "survivorship_report" in study.done


def test_report_csv_round_trips_the_gap_table(study, panel_factory):
    study.prices_raw = panel_factory(isins=("AAA", "GONE"), spans={"GONE": (None, 140)})
    result = study.survivorship_report(windows=(10,), **RULES)
    saved = pd.read_csv(study.processed_dir / "survivorship_gap.csv", parse_dates=["month_end"])
    assert list(saved.columns) == GAP_COLUMNS
    pd.testing.assert_frame_equal(saved, result["gap"], check_dtype=False)


def test_report_marks_the_vanished_name_and_shows_a_gap(study, panel_factory):
    study.prices_raw = panel_factory(isins=("AAA", "GONE"), spans={"GONE": (None, 140)})
    result = study.survivorship_report(windows=(10,), **RULES)
    vanished = result["vanished"].set_index("isin")
    assert bool(vanished.loc["GONE", "vanished"]) is True
    assert result["summary"]["n_vanished"] == 1
    assert result["gap"]["pct_missing"].max() > 0
