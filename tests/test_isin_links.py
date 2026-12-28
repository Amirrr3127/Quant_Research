import pandas as pd
import pytest

from quant_research.projects.india_equity_signals.signal_study import SignalStudy

pre = pytest.importorskip("quant_research.common.preprocessing")

RULES = {"top_n": 5, "min_price": 10.0, "min_history_days": 20,
         "liquidity_window_days": 10, "recent_trade_days": 5}


def company(panel_factory, new_start=141, new_symbol="XYZ"):
    """AAA runs the whole time. OLD ends on day 140 and NEW starts on new_start, same symbol."""
    spans = {"OLD": (None, 140), "NEW": (new_start, None)}
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=spans)
    panel.loc[panel["isin"] == "OLD", "symbol"] = "XYZ"
    panel.loc[panel["isin"] == "NEW", "symbol"] = new_symbol
    return panel


def vanished_of(panel):
    return pre.vanished_names(panel, pd.DataFrame({"isin": panel["isin"].unique()}))


def links(panel, **kw):
    return pre.link_isin_changes(panel, vanished_of(panel), **kw)


def test_new_isin_starting_the_next_day_is_linked(panel_factory):
    out = links(company(panel_factory)).iloc[0]
    assert (out["old_isin"], out["new_isin"], out["gap_market_days"]) == ("OLD", "NEW", 1)


def test_a_gap_inside_the_window_is_still_linked(panel_factory):
    out = links(company(panel_factory, new_start=143))
    assert list(out["gap_market_days"]) == [3]


def test_a_gap_beyond_the_window_is_not_linked(panel_factory):
    assert links(company(panel_factory, new_start=160)).empty


def test_different_symbol_is_not_linked(panel_factory):
    assert links(company(panel_factory, new_symbol="OTHER")).empty


def test_short_overlap_is_linked_long_overlap_is_not(panel_factory):
    out = links(company(panel_factory, new_start=137))
    assert list(out["gap_market_days"]) == [-3]
    assert links(company(panel_factory, new_start=130)).empty


def test_alive_names_are_never_matched(panel_factory):
    panel = company(panel_factory)
    panel.loc[panel["isin"] == "AAA", "symbol"] = "XYZ"
    assert set(links(panel)["old_isin"]) == {"OLD"}


def test_the_nearest_candidate_wins(panel_factory):
    panel = panel_factory(isins=("OLD", "NEAR", "FAR"),
                          spans={"OLD": (None, 140), "NEAR": (141, None), "FAR": (146, None)})
    panel["symbol"] = "XYZ"
    assert list(links(panel)["new_isin"]) == ["NEAR"]


def test_close_ratio_is_new_first_close_over_old_last_close(panel_factory):
    panel = company(panel_factory)
    old_last = panel[panel["isin"] == "OLD"].sort_values("date")["close"].iloc[-1]
    new_first = panel[panel["isin"] == "NEW"].sort_values("date")["close"].iloc[0]
    assert links(panel).iloc[0]["close_ratio"] == pytest.approx(new_first / old_last)


def test_classify_labels_each_name(panel_factory):
    panel = company(panel_factory)
    gone = panel_factory(isins=("GONE",), spans={"GONE": (None, 100)})
    panel = pd.concat([panel, gone], ignore_index=True)
    vanished = vanished_of(panel)
    out = pre.classify_vanished(vanished, pre.link_isin_changes(panel, vanished))
    kinds = out.set_index("isin")["exit_type"].to_dict()
    assert kinds == {"AAA": "alive", "OLD": "isin_change", "NEW": "alive", "GONE": "no_link"}
    assert out.set_index("isin").loc["OLD", "new_isin"] == "NEW"


@pytest.fixture
def study(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    return SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed",
                       figure_dir=tmp_path / "figures", verbose=False)


def test_report_needs_the_survivorship_report_first(study):
    with pytest.raises(RuntimeError):
        study.isin_change_report()


def test_report_writes_three_csvs_and_counts_by_year(study, panel_factory):
    study.prices_raw = company(panel_factory)
    # A close ratio far above 1 makes this a review link: the company panel leaves OLD and NEW
    # apart, so OLD still counts as vanished and the report has an ISIN change to find.
    study.prices_raw.loc[study.prices_raw["isin"] == "NEW", "close"] *= 10
    study.survivorship_report(windows=(10,), **RULES)
    result = study.isin_change_report()
    for name in ("isin_links", "vanished_classified", "vanished_by_year"):
        assert (study.processed_dir / f"{name}.csv").exists()
    assert result["by_year"]["isin_change"].sum() == 1
