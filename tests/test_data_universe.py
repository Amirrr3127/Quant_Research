import pandas as pd
import pytest

universe = pytest.importorskip("quant_research.common.preprocessing")

RULES = {
    "top_n": 2,
    "min_price": 10.0,
    "min_history_days": 20,
    "liquidity_window_days": 10,
    "recent_trade_days": 5,
}


def members(frame):
    return set(map(tuple, frame[["month_end", "isin"]].itertuples(index=False, name=None)))


def month_ends_of(panel):
    dates = pd.Series(sorted(panel["date"].unique()))
    return set(dates.groupby(dates.dt.to_period("M")).max())


def test_universe_has_one_row_per_month_end_and_name(panel_factory):
    out = universe.build_universe(panel_factory(), **RULES)
    assert not out.duplicated(["month_end", "isin"]).any()
    assert set(out["month_end"]) <= month_ends_of(panel_factory())


def test_only_the_most_liquid_names_are_kept(panel_factory):
    panel = panel_factory(isins=("BIG1", "BIG2", "SMALL"),
                          volume_scale={"BIG1": 1e6, "BIG2": 9e5, "SMALL": 1e3})
    out = universe.build_universe(panel, **RULES)
    assert set(out["isin"]) == {"BIG1", "BIG2"}
    assert out.groupby("month_end").size().max() <= RULES["top_n"]


def test_low_priced_names_are_excluded_even_if_liquid(panel_factory):
    panel = panel_factory(isins=("PENNY", "AAA"), base_prices={"PENNY": 5.0, "AAA": 200.0},
                          volume_scale={"PENNY": 1e7, "AAA": 1e5})
    out = universe.build_universe(panel, **RULES)
    assert "PENNY" not in set(out["isin"])
    assert "AAA" in set(out["isin"])


def test_names_need_enough_history_before_entering(panel_factory):
    panel = panel_factory(isins=("OLD", "NEW"), spans={"NEW": (130, None)})
    out = universe.build_universe(panel, **RULES)
    first_date = panel[panel["isin"] == "NEW"]["date"].min()
    history_days = panel.loc[panel["isin"] == "NEW", "date"].sort_values().reset_index(drop=True)
    new_rows = out[out["isin"] == "NEW"]
    assert len(new_rows) > 0
    for month_end in new_rows["month_end"]:
        assert (history_days <= month_end).sum() >= RULES["min_history_days"]
        assert month_end >= first_date


def test_universe_never_holds_a_name_outside_its_trading_span(panel_factory):
    panel = panel_factory(isins=("OLD", "NEW", "GONE"),
                          spans={"NEW": (60, None), "GONE": (None, 140)})
    out = universe.build_universe(panel, **RULES)
    span = panel.groupby("isin")["date"].agg(["min", "max"])
    for month_end, isin in members(out):
        assert span.loc[isin, "min"] <= month_end <= span.loc[isin, "max"]


def test_delisted_name_stays_in_while_eligible_then_drops_out(panel_factory):
    panel = panel_factory(isins=("OLD", "GONE"), spans={"GONE": (None, 140)})
    out = universe.build_universe(panel, **{**RULES, "top_n": 5})
    gone_months = out.loc[out["isin"] == "GONE", "month_end"]
    last_date = panel.loc[panel["isin"] == "GONE", "date"].max()
    assert len(gone_months) > 0
    assert (gone_months <= last_date).all()


def test_truncation_does_not_change_membership_up_to_the_cut(panel_factory):
    panel = panel_factory(isins=("AAA", "BBB", "CCC", "DDD"),
                          spans={"DDD": (50, 200)})
    full = universe.build_universe(panel, **RULES)
    for cut in sorted(month_ends_of(panel))[4:10]:
        truncated = universe.build_universe(panel[panel["date"] <= cut], **RULES)
        expected = {m for m in members(full) if m[0] <= cut}
        assert members(truncated) == expected


def test_changing_future_data_does_not_change_the_past(panel_factory):
    panel = panel_factory(isins=("AAA", "BBB", "CCC"))
    cut = sorted(month_ends_of(panel))[6]
    changed = panel.copy()
    boosted = (changed["date"] > cut) & (changed["isin"] == "AAA")
    changed.loc[boosted, "volume"] = changed.loc[boosted, "volume"] * 1e4
    changed["traded_value"] = changed["close"] * changed["volume"]
    before = {m for m in members(universe.build_universe(panel, **RULES)) if m[0] <= cut}
    after = {m for m in members(universe.build_universe(changed, **RULES)) if m[0] <= cut}
    assert before == after


def test_survivor_only_universe_misses_names_that_later_delist(panel_factory):
    panel = panel_factory(isins=("OLD", "GONE"), spans={"GONE": (None, 140)})
    rules = {**RULES, "top_n": 5}
    point_in_time = universe.build_universe(panel, **rules)
    survivors = universe.survivor_only_universe(panel, **rules)
    assert "GONE" in set(point_in_time["isin"])
    assert "GONE" not in set(survivors["isin"])
    assert members(survivors) <= members(point_in_time)
