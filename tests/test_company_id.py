"""Company identity: follow a company across an ISIN change so its history stays in one piece.

Design the tests pin down:
- A link (old ISIN -> new ISIN, same symbol, starts next to the old one's last day) is classified
  by close_ratio = new first close / old last close:
    same    within tolerance of 1: a pure ISIN change, no price adjustment
    split   ratio below 1 - tolerance: a split or bonus with a new ISIN, adjust old history by it
    review  ratio above 1 + tolerance: a consolidation or a false link, NOT merged, shown for review
- Merged ISINs share one company id, the earliest ISIN of the chain.
- On days when both ISINs traded, the row with the larger traded value is kept.
"""
import numpy as np
import pandas as pd
import pytest

from quant_research.projects.india_equity_signals.signal_study import SignalStudy

pre = pytest.importorskip("quant_research.common.preprocessing")

D = pd.Timestamp
SPANS = {"OLD": (None, 140), "NEW": (141, None)}


def link(old, new, ratio=1.0, gap=1, last="2020-07-17", first="2020-07-20"):
    return {"old_isin": old, "new_isin": new, "symbol": "XYZ", "last_date": D(last),
            "new_first_date": D(first), "gap_market_days": gap, "close_ratio": ratio}


def classified(*rows, **kw):
    return pre.classify_links(pd.DataFrame(list(rows)), **kw)


def mapping(*rows):
    out = pre.company_map(classified(*rows))
    return dict(zip(out["isin"], out["company_id"]))


def isin_change_panel(panel_factory, ratio=1.0):
    """AAA runs the whole time. OLD ends on day 140, NEW starts on day 141, same symbol.

    NEW's prices are rescaled so that its first close is exactly ratio times OLD's last close.
    """
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=SPANS)
    panel.loc[panel["isin"].isin(["OLD", "NEW"]), "symbol"] = "XYZ"
    old_last = panel[panel["isin"] == "OLD"].sort_values("date")["close"].iloc[-1]
    new = panel["isin"] == "NEW"
    new_first = panel[new].sort_values("date")["close"].iloc[0]
    panel.loc[new, "close"] *= ratio * old_last / new_first
    panel.loc[new, "traded_value"] = panel.loc[new, "close"] * panel.loc[new, "volume"]
    return panel


# ------------------------------------------------------------------ classify_links

@pytest.mark.parametrize("ratio, kind", [
    (1.0, "same"), (0.76, "same"), (1.24, "same"),
    (0.74, "split"), (0.5, "split"), (0.1, "split"),
    (1.26, "review"), (9.4, "review"),
])
def test_link_type_follows_the_close_ratio(ratio, kind):
    assert classified(link("A", "B", ratio))["link_type"].iloc[0] == kind


def test_factor_is_one_for_same_the_ratio_for_split_and_missing_for_review():
    out = classified(link("A", "B", 1.0), link("C", "D", 0.5), link("E", "F", 9.4))
    out = out.set_index("old_isin")
    assert out.loc["A", "factor"] == 1.0
    assert out.loc["C", "factor"] == pytest.approx(0.5)
    assert np.isnan(out.loc["E", "factor"])


def test_tolerance_can_be_changed():
    assert classified(link("A", "B", 0.85))["link_type"].iloc[0] == "same"
    assert classified(link("A", "B", 0.85), tolerance=0.1)["link_type"].iloc[0] == "split"


def test_classify_keeps_every_row_and_does_not_change_its_input():
    raw = pd.DataFrame([link("A", "B", 0.5), link("C", "D", 1.0)])
    before = raw.copy()
    out = pre.classify_links(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert len(out) == 2
    assert set(before.columns) <= set(out.columns)


# -------------------------------------------------------------------- company_map

def test_one_link_puts_both_isins_under_the_older_one():
    assert mapping(link("A", "B")) == {"A": "A", "B": "A"}


def test_split_links_are_merged_too():
    assert mapping(link("A", "B", ratio=0.5)) == {"A": "A", "B": "A"}


def test_a_chain_resolves_to_the_first_isin_whatever_the_row_order():
    expected = {"A": "A", "B": "A", "C": "A"}
    assert mapping(link("A", "B"), link("B", "C")) == expected
    assert mapping(link("B", "C"), link("A", "B")) == expected


def test_isins_without_a_link_are_not_in_the_map():
    assert "Z" not in mapping(link("A", "B"))


def test_review_links_are_not_merged():
    assert mapping(link("A", "B", ratio=9.4)) == {}


def test_two_old_isins_pointing_at_one_new_isin_keep_only_the_nearest():
    assert mapping(link("A", "C", gap=3), link("B", "C", gap=1)) == {"B": "B", "C": "B"}


def test_nearest_is_judged_by_the_size_of_the_gap_not_its_sign():
    assert mapping(link("A", "C", gap=-1), link("B", "C", gap=2)) == {"A": "A", "C": "A"}


def test_a_two_isin_loop_terminates_and_shares_one_id():
    out = mapping(link("A", "B"), link("B", "A"))
    assert out["A"] == out["B"] == "A"


# ------------------------------------------------------------- apply_company_ids

def test_linked_isins_share_one_company_id_and_the_original_is_kept(panel_factory):
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=SPANS)
    out = pre.apply_company_ids(panel, classified(link("OLD", "NEW")))
    assert set(out["isin"]) == {"AAA", "OLD"}
    assert set(out["raw_isin"]) == {"AAA", "OLD", "NEW"}
    assert (out.loc[out["raw_isin"] == "NEW", "isin"] == "OLD").all()


def test_unlinked_names_are_untouched(panel_factory):
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=SPANS)
    out = pre.apply_company_ids(panel, classified(link("OLD", "NEW")))
    aaa = out[out["raw_isin"] == "AAA"]
    assert (aaa["isin"] == "AAA").all()
    assert len(aaa) == (panel["isin"] == "AAA").sum()


def test_without_overlap_no_rows_are_lost_and_each_company_day_is_unique(panel_factory):
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=SPANS)
    out = pre.apply_company_ids(panel, classified(link("OLD", "NEW")))
    assert len(out) == len(panel)
    assert not out.duplicated(["isin", "date"]).any()


def test_result_is_sorted_by_company_and_date(panel_factory):
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=SPANS)
    out = pre.apply_company_ids(panel, classified(link("OLD", "NEW")))
    assert out.equals(out.sort_values(["isin", "date"]).reset_index(drop=True))


def test_overlap_days_keep_the_row_with_the_larger_traded_value(panel_factory):
    panel = panel_factory(isins=("OLD", "NEW"), spans={"OLD": (None, 140), "NEW": (137, None)})
    old_days = set(panel.loc[panel["isin"] == "OLD", "date"])
    overlap = sorted(old_days & set(panel.loc[panel["isin"] == "NEW", "date"]))
    assert len(overlap) == 4

    def kept(old_value, new_value):
        p = panel.copy()
        p.loc[(p["isin"] == "OLD") & p["date"].isin(overlap), "traded_value"] = old_value
        p.loc[(p["isin"] == "NEW") & p["date"].isin(overlap), "traded_value"] = new_value
        out = pre.apply_company_ids(p, classified(link("OLD", "NEW", gap=-3)))
        assert len(out) == len(panel) - len(overlap)
        return set(out.loc[out["date"].isin(overlap), "raw_isin"])

    assert kept(1e12, 1.0) == {"OLD"}
    assert kept(1.0, 1e12) == {"NEW"}


def test_applying_company_ids_does_not_change_the_input_panel(panel_factory):
    panel = panel_factory(isins=("AAA", "OLD", "NEW"), spans=SPANS)
    before = panel.copy()
    pre.apply_company_ids(panel, classified(link("OLD", "NEW")))
    pd.testing.assert_frame_equal(panel, before)


def test_no_links_leaves_the_panel_as_it_was(panel_factory):
    panel = panel_factory(isins=("AAA", "OLD"), spans={"OLD": (None, 140)})
    no_links = classified(link("X", "Y")).iloc[0:0]
    out = pre.apply_company_ids(panel, no_links)
    assert len(out) == len(panel)
    assert (out["isin"] == out["raw_isin"]).all()


# ------------------------------------------------------------------ link_actions

def test_a_split_link_becomes_one_event_keyed_on_the_company():
    out = pre.link_actions(classified(link("A", "B", ratio=0.5, first="2020-07-20")))
    assert list(out.columns) == ["isin", "ex_date", "factor"]
    assert out.to_dict("records") == [{"isin": "A", "ex_date": D("2020-07-20"), "factor": 0.5}]


def test_same_and_review_links_make_no_events():
    out = pre.link_actions(classified(link("A", "B", 1.0), link("C", "D", 9.4)))
    assert out.empty
    assert list(out.columns) == ["isin", "ex_date", "factor"]


def test_events_along_a_chain_are_keyed_on_the_first_isin():
    out = pre.link_actions(classified(link("A", "B", 0.5, first="2020-03-02"),
                                      link("B", "C", 0.1, first="2020-09-01")))
    assert set(out["isin"]) == {"A"}
    assert sorted(out["factor"]) == pytest.approx([0.1, 0.5])


def test_a_link_that_lost_the_nearest_contest_makes_no_event():
    out = pre.link_actions(classified(link("A", "C", 0.5, gap=3), link("B", "C", 0.5, gap=1)))
    assert list(out["isin"]) == ["B"]


# ---------------------------- the point of it all: returns across an ISIN change

def split_with_new_isin(n=300, split_at=141, ratio=2.0, seed=1):
    """One company whose value follows known returns. At split_at it splits ratio:1 and the
    shares move to a new ISIN under the same symbol."""
    rng = np.random.default_rng(seed)
    true_ret = np.clip(rng.normal(0.0005, 0.015, n), -0.05, 0.05)
    true_ret[0] = np.nan
    value = 100.0 * np.cumprod(1.0 + np.nan_to_num(true_ret))
    dates = pd.bdate_range("2020-01-01", periods=n)
    after = np.arange(n) >= split_at
    shares = np.where(after, ratio, 1.0)
    close = value / shares
    panel = pd.DataFrame({
        "date": dates, "isin": np.where(after, "NEW", "OLD"), "symbol": "XYZ", "series": "EQ",
        "close": close, "volume": 1e5 * shares, "traded_value": close * 1e5 * shares,
    })
    return panel, pd.Series(true_ret, index=dates)


def test_a_split_with_a_new_isin_leaves_every_other_daily_return_unchanged():
    panel, true_ret = split_with_new_isin()
    vanished = pre.vanished_names(panel, pd.DataFrame({"isin": ["OLD", "NEW"]}))
    links = pre.classify_links(pre.link_isin_changes(panel, vanished))
    assert list(links["link_type"]) == ["split"]
    company = pre.apply_company_ids(panel, links)
    rets = pre.adjusted_returns(company, pre.link_actions(links)).set_index("date")["ret"]

    expected = true_ret.copy()
    expected.iloc[141] = 0.0  # the event day itself is set to zero: the factor is the observed ratio
    pd.testing.assert_series_equal(rets.iloc[1:], expected.iloc[1:], check_names=False,
                                   check_freq=False, atol=1e-12, rtol=0)


def test_the_company_keeps_one_unbroken_history():
    panel, _ = split_with_new_isin()
    vanished = pre.vanished_names(panel, pd.DataFrame({"isin": ["OLD", "NEW"]}))
    links = pre.classify_links(pre.link_isin_changes(panel, vanished))
    company = pre.apply_company_ids(panel, links)
    assert company["isin"].nunique() == 1
    assert len(company) == len(panel)
    rets = pre.adjusted_returns(company, pre.link_actions(links))["ret"]
    assert rets.isna().sum() == 1  # only the very first day has no return


def test_without_linking_each_isin_loses_a_day_and_the_history_is_cut():
    panel, _ = split_with_new_isin()
    empty = pd.DataFrame({"isin": pd.Series(dtype=str), "ex_date": pd.Series(dtype="datetime64[ns]"),
                          "factor": pd.Series(dtype=float)})
    rets = pre.adjusted_returns(panel, empty)
    assert rets["ret"].isna().sum() == 2  # first day of OLD and first day of NEW


# ------------------------------------------------------ SignalStudy.link_companies

@pytest.fixture
def study(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    return SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed",
                       figure_dir=tmp_path / "figures", verbose=False)


def test_link_companies_needs_the_prices_loaded_first(study):
    with pytest.raises(RuntimeError):
        study.link_companies()


def test_link_companies_merges_a_pure_isin_change(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=1.0)
    study.link_companies()
    assert study.company_panel["isin"].nunique() == study.prices_raw["isin"].nunique() - 1
    assert not study.company_panel.duplicated(["isin", "date"]).any()
    assert list(study.company_links["link_type"]) == ["same"]
    assert study.company_actions.empty
    assert "link_companies" in study.done


def test_link_companies_turns_a_split_link_into_an_event(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=0.5)
    study.link_companies()
    assert list(study.company_links["link_type"]) == ["split"]
    assert list(study.company_actions["factor"]) == pytest.approx([0.5])
    assert list(study.company_actions["isin"]) == ["OLD"]


def test_link_companies_does_not_merge_a_review_link(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=9.4)
    study.link_companies()
    assert list(study.company_links["link_type"]) == ["review"]
    assert study.company_panel["isin"].nunique() == study.prices_raw["isin"].nunique()
    assert study.company_actions.empty


def test_link_companies_saves_the_links_as_csv(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=0.5)
    study.link_companies()
    saved = pd.read_csv(study.processed_dir / "company_links.csv")
    assert list(saved["old_isin"]) == ["OLD"]
    assert {"link_type", "factor", "close_ratio"} <= set(saved.columns)


def test_link_companies_leaves_the_raw_panel_alone(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=0.5)
    before = study.prices_raw.copy()
    study.link_companies()
    pd.testing.assert_frame_equal(study.prices_raw, before)
