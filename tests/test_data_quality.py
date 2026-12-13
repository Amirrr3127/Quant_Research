import pandas as pd
import pytest

quality = pytest.importorskip("quant_research.common.preprocessing")


def inject_duplicate_date(panel, isin, row_in_isin):
    rows = panel.index[panel["isin"] == isin]
    dup = panel.loc[[rows[row_in_isin]]]
    return pd.concat([panel, dup], ignore_index=True), dup["date"].iloc[0]


def inject_stale_price(panel, isin, start, days):
    out = panel.copy()
    idx = out.index[out["isin"] == isin][start:start + days]
    out.loc[idx, "close"] = out.loc[idx[0], "close"]
    return out, out.loc[idx, "date"].tolist()


def inject_missing_split(panel, isin, ex_row, ratio=0.5):
    # Raw prices drop by the split ratio from the ex-date with no adjustment applied.
    out = panel.copy()
    idx = out.index[out["isin"] == isin][ex_row:]
    out.loc[idx, "close"] = out.loc[idx, "close"] * ratio
    out.loc[idx, "volume"] = out.loc[idx, "volume"] / ratio
    return out, out.loc[idx[0], "date"]


def test_clean_panel_raises_no_flags(panel_factory):
    flags = quality.run_quality_suite(panel_factory())
    assert set(flags) == {"duplicates", "stale", "jumps"}
    assert all(len(frame) == 0 for frame in flags.values())


def test_duplicated_date_is_flagged(panel_factory):
    panel = panel_factory()
    bad, dup_date = inject_duplicate_date(panel, "BBB", 40)
    flagged = quality.run_quality_suite(bad)["duplicates"]
    assert ((flagged["isin"] == "BBB") & (flagged["date"] == dup_date)).any()
    assert set(flagged["isin"]) == {"BBB"}


def test_stale_price_is_flagged(panel_factory):
    panel = panel_factory()
    bad, stale_dates = inject_stale_price(panel, "CCC", 60, 10)
    flagged = quality.run_quality_suite(bad)["stale"]
    assert set(flagged["isin"]) == {"CCC"}
    assert flagged["start"].min() <= stale_dates[0]
    assert flagged["end"].max() >= stale_dates[-1]


def test_short_flat_run_is_not_flagged_as_stale(panel_factory):
    panel = panel_factory()
    bad, _ = inject_stale_price(panel, "CCC", 60, 3)
    assert len(quality.run_quality_suite(bad)["stale"]) == 0


def test_missing_split_is_flagged(panel_factory):
    panel = panel_factory()
    bad, ex_date = inject_missing_split(panel, "AAA", 120)
    flagged = quality.run_quality_suite(bad)["jumps"]
    assert ((flagged["isin"] == "AAA") & (flagged["date"] == ex_date)).any()
    assert set(flagged["isin"]) == {"AAA"}


def test_all_three_injected_errors_are_caught_together(panel_factory):
    panel = panel_factory()
    bad, dup_date = inject_duplicate_date(panel, "BBB", 40)
    bad, _ = inject_stale_price(bad, "CCC", 60, 10)
    bad, ex_date = inject_missing_split(bad, "AAA", 120)
    flags = quality.run_quality_suite(bad)
    assert ((flags["duplicates"]["isin"] == "BBB") & (flags["duplicates"]["date"] == dup_date)).any()
    assert "CCC" in set(flags["stale"]["isin"])
    assert ((flags["jumps"]["isin"] == "AAA") & (flags["jumps"]["date"] == ex_date)).any()


def test_suite_does_not_modify_its_input(panel_factory):
    panel = panel_factory()
    bad, _ = inject_missing_split(panel, "AAA", 120)
    before = bad.copy()
    quality.run_quality_suite(bad)
    pd.testing.assert_frame_equal(bad, before)
