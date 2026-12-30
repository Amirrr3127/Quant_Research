"""The company panel feeds the rest of the pipeline: adjustment, universe and survivorship.

Pins down:
- drop_funds removes fund and ETF ISINs (prefix INF) and nothing else.
- to_company_ids re-keys adjustment events from a raw ISIN to its company id.
- link_companies leaves funds out of the company panel and never links fund ISINs.
- adjust_prices, select_universe and survivorship_report work on the company panel, building it
  if it is missing.
- run() calls the steps in this order: load, quality, link companies, adjust, universe,
  survivorship.
"""
import numpy as np
import pandas as pd
import pytest

from quant_research.projects.india_equity_signals.signal_study import SignalStudy

pre = pytest.importorskip("quant_research.common.preprocessing")

D = pd.Timestamp
SPANS = {"OLD": (None, 140), "NEW": (141, None)}
RULES = {"top_n": 5, "min_price": 10.0, "min_history_days": 20,
         "liquidity_window_days": 10, "recent_trade_days": 5}


def link(old, new, ratio=1.0, gap=1, last="2020-07-17", first="2020-07-20"):
    return {"old_isin": old, "new_isin": new, "symbol": "XYZ", "last_date": D(last),
            "new_first_date": D(first), "gap_market_days": gap, "close_ratio": ratio}


def classified(*rows):
    return pre.classify_links(pd.DataFrame(list(rows)))


def events(*rows):
    return pd.DataFrame(list(rows), columns=["isin", "ex_date", "factor"])


def isin_change_panel(panel_factory, ratio=1.0, old="OLD", new="NEW"):
    """AAA runs the whole time. old ends on day 140, new starts on day 141, same symbol.

    The new ISIN's prices are rescaled so its first close is ratio times the old one's last close.
    """
    panel = panel_factory(isins=("AAA", old, new), spans={old: (None, 140), new: (141, None)})
    panel.loc[panel["isin"].isin([old, new]), "symbol"] = "XYZ"
    old_last = panel[panel["isin"] == old].sort_values("date")["close"].iloc[-1]
    is_new = panel["isin"] == new
    new_first = panel[is_new].sort_values("date")["close"].iloc[0]
    panel.loc[is_new, "close"] *= ratio * old_last / new_first
    panel.loc[is_new, "traded_value"] = panel.loc[is_new, "close"] * panel.loc[is_new, "volume"]
    return panel


def split_with_new_isin(n=300, split_at=141, ratio=2.0, seed=1):
    """One company with known returns. At split_at it splits ratio:1 and moves to a new ISIN."""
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


@pytest.fixture
def study(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    return SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed",
                       figure_dir=tmp_path / "figures", verbose=False)


# ------------------------------------------------------------------- drop_funds

def test_fund_prefix_default_is_inf():
    assert pre.FUND_PREFIXES == ("INF",)


def test_drop_funds_removes_inf_isins_and_keeps_company_shares(panel_factory):
    panel = panel_factory(isins=("INE001A01010", "INF002A01011", "IN9003A01012"))
    out = pre.drop_funds(panel)
    assert set(out["isin"]) == {"INE001A01010", "IN9003A01012"}
    assert len(out) == 2 * 300


def test_drop_funds_prefixes_can_be_changed(panel_factory):
    panel = panel_factory(isins=("INE001A01010", "INF002A01011", "IN9003A01012"))
    out = pre.drop_funds(panel, prefixes=("IN9",))
    assert set(out["isin"]) == {"INE001A01010", "INF002A01011"}


def test_drop_funds_does_not_change_its_input(panel_factory):
    panel = panel_factory(isins=("INE001A01010", "INF002A01011"))
    before = panel.copy()
    pre.drop_funds(panel)
    pd.testing.assert_frame_equal(panel, before)


# -------------------------------------------------------------- to_company_ids

def test_an_event_on_a_new_isin_is_rekeyed_to_the_company():
    out = pre.to_company_ids(events(("B", D("2020-09-01"), 0.5)), classified(link("A", "B")))
    assert list(out["isin"]) == ["A"]


def test_events_on_unlinked_isins_are_unchanged():
    ev = events(("Z", D("2020-09-01"), 0.5))
    pd.testing.assert_frame_equal(pre.to_company_ids(ev, classified(link("A", "B"))), ev)


def test_events_along_a_chain_map_to_the_first_isin():
    links = classified(link("A", "B"), link("B", "C"))
    ev = events(("A", D("2020-01-02"), 0.5), ("B", D("2020-02-03"), 0.2),
                ("C", D("2020-03-04"), 0.1))
    assert list(pre.to_company_ids(ev, links)["isin"]) == ["A", "A", "A"]


def test_rekeying_keeps_the_columns_order_dates_and_factors():
    ev = events(("B", D("2020-09-01"), 0.5), ("Z", D("2020-03-02"), 0.25))
    out = pre.to_company_ids(ev, classified(link("A", "B")))
    assert list(out.columns) == ["isin", "ex_date", "factor"]
    assert list(out["ex_date"]) == list(ev["ex_date"])
    assert list(out["factor"]) == list(ev["factor"])
    assert list(out["isin"]) == ["A", "Z"]


def test_rekeying_an_empty_event_table_gives_an_empty_table():
    ev = events(("B", D("2020-09-01"), 0.5)).iloc[0:0]
    out = pre.to_company_ids(ev, classified(link("A", "B")))
    assert out.empty
    assert list(out.columns) == ["isin", "ex_date", "factor"]


def test_rekeying_does_not_change_its_input():
    ev = events(("B", D("2020-09-01"), 0.5))
    before = ev.copy()
    pre.to_company_ids(ev, classified(link("A", "B")))
    pd.testing.assert_frame_equal(ev, before)


# ------------------------------------------------------------ link_companies

def test_link_companies_leaves_funds_out_of_the_company_panel(study, panel_factory):
    study.prices_raw = panel_factory(isins=("INE001A01010", "INF002A01011"))
    study.link_companies()
    assert set(study.company_panel["isin"]) == {"INE001A01010"}
    assert set(study.prices_raw["isin"]) == {"INE001A01010", "INF002A01011"}


def test_link_companies_never_links_fund_isins(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, old="INF001A01010", new="INF002A01011")
    study.link_companies()
    assert study.company_links.empty
    assert set(study.company_panel["isin"]) == {"AAA"}


# -------------------------------------------------------------- adjust_prices

def test_adjust_prices_keeps_one_unbroken_history_across_an_isin_change(study):
    panel, true_ret = split_with_new_isin()
    study.prices_raw = panel
    returns = study.adjust_prices()
    assert returns["isin"].nunique() == 1
    assert returns["ret"].isna().sum() == 1
    expected = true_ret.copy()
    expected.iloc[141] = 0.0  # the event day itself is set to zero, as for any detected split
    pd.testing.assert_series_equal(returns.set_index("date")["ret"].iloc[1:], expected.iloc[1:],
                                   check_names=False, check_freq=False, atol=1e-12, rtol=0)


def test_the_isin_change_split_is_adjusted_exactly_once(study):
    panel, _ = split_with_new_isin()
    study.prices_raw = panel
    study.adjust_prices()
    assert list(study.actions["isin"]) == ["OLD"]
    assert study.actions["factor"].iloc[0] == pytest.approx(0.5, abs=0.05)


def test_adjust_prices_still_adjusts_a_split_inside_one_isin(study):
    rng = np.random.default_rng(2)
    true_ret = np.clip(rng.normal(0.0005, 0.015, 300), -0.05, 0.05)
    value = 100.0 * np.cumprod(1.0 + true_ret)
    shares = np.where(np.arange(300) >= 100, 2.0, 1.0)
    close = value / shares
    study.prices_raw = pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=300), "isin": "AAA", "symbol": "SYMAAA",
        "series": "EQ", "close": close, "volume": 1e5 * shares,
        "traded_value": close * 1e5 * shares,
    })
    returns = study.adjust_prices()
    assert returns["ret"].abs().max() < 0.1
    assert list(study.actions["isin"]) == ["AAA"]


def test_adjust_prices_ignores_funds(study, panel_factory):
    panel = panel_factory(isins=("INE001A01010", "INF002A01011"))
    study.prices_raw = panel
    returns = study.adjust_prices()
    assert set(returns["isin"]) == {"INE001A01010"}


# ------------------------------------------------------------- select_universe

def test_universe_follows_a_company_across_an_isin_change(study, panel_factory):
    panel = isin_change_panel(panel_factory, ratio=1.0)
    study.prices_raw = panel
    study.select_universe(**{**RULES, "min_history_days": 120})
    universe = study.universe
    dates = sorted(panel["date"].unique())
    assert "NEW" not in set(universe["isin"])
    # Before the new ISIN could have 120 days of its own history, the company is already in.
    early = universe[(universe["isin"] == "OLD")
                     & (universe["month_end"] > dates[141])
                     & (universe["month_end"] < dates[141 + 119])]
    assert len(early) > 0


def test_universe_excludes_funds(study, panel_factory):
    study.prices_raw = panel_factory(isins=("INE001A01010", "INF002A01011"))
    study.select_universe(**RULES)
    assert set(study.universe["isin"]) == {"INE001A01010"}


# ----------------------------------------------------------------- survivorship

def test_survivorship_does_not_call_a_pure_isin_change_a_vanished_name(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=1.0)
    study.survivorship_report(windows=(10,), **RULES)
    assert study.survivorship["summary"]["n_vanished"] == 0
    assert study.survivorship["gap"]["pct_missing"].max() == 0


def test_survivorship_still_counts_an_unmerged_review_link_as_vanished(study, panel_factory):
    study.prices_raw = isin_change_panel(panel_factory, ratio=9.4)
    study.survivorship_report(windows=(10,), **RULES)
    assert study.survivorship["summary"]["n_vanished"] == 1
    assert study.survivorship["gap"]["pct_missing"].max() > 0


# ------------------------------------------------------------------------ run()

def test_run_calls_the_steps_in_order(study, monkeypatch):
    calls = []
    steps = ["load_raw_prices", "flag_quality", "link_companies", "adjust_prices",
             "select_universe", "survivorship_report", "build_signals", "neutralise_signals"]
    for name in steps:
        monkeypatch.setattr(study, name, lambda n=name: calls.append(n))
    assert study.run() is study
    assert calls == steps
