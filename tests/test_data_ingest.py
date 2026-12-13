from datetime import date

import pandas as pd
import pytest

ingest = pytest.importorskip("quant_research.common.preprocessing")

COMMON = ["date", "isin", "symbol", "series", "open", "high", "low", "close",
          "prev_close", "volume", "traded_value"]


def old_rows():
    return pd.DataFrame({
        "SYMBOL": ["ABC", "XYZ"], "SERIES": ["EQ", "BE"],
        "OPEN": [100.0, 20.0], "HIGH": [105.0, 21.0], "LOW": [99.0, 19.5],
        "CLOSE": [104.0, 20.5], "LAST": [104.0, 20.5], "PREVCLOSE": [100.0, 20.0],
        "TOTTRDQTY": [1000, 500], "TOTTRDVAL": [104000.0, 10250.0],
        "TIMESTAMP": ["02-JAN-2012", "02-JAN-2012"], "TOTALTRADES": [50, 20],
        "ISIN": ["INE000A01010", "INE000B01011"],
    })


def udiff_rows():
    return pd.DataFrame({
        "TradDt": ["2024-08-01", "2024-08-01"],
        "ISIN": ["INE000A01010", "INE000B01011"],
        "TckrSymb": ["ABC", "XYZ"], "SctySrs": ["EQ", "BE"],
        "OpnPric": [100.0, 20.0], "HghPric": [105.0, 21.0], "LwPric": [99.0, 19.5],
        "ClsPric": [104.0, 20.5], "LastPric": [104.0, 20.5], "PrvsClsgPric": [100.0, 20.0],
        "TtlTradgVol": [1000, 500], "TtlTrfVal": [104000.0, 10250.0],
        "TtlNbOfTxsExctd": [50, 20],
    })


def test_old_format_maps_to_common_columns():
    out = ingest.parse_old(old_rows())
    assert list(out.columns)[:len(COMMON)] == COMMON
    first = out.iloc[0]
    assert first["date"] == pd.Timestamp("2012-01-02")
    assert first["isin"] == "INE000A01010"
    assert first["symbol"] == "ABC"
    assert first["close"] == 104.0
    assert first["prev_close"] == 100.0
    assert first["volume"] == 1000
    assert first["traded_value"] == 104000.0


def test_udiff_format_maps_to_the_same_columns():
    out = ingest.parse_udiff(udiff_rows())
    assert list(out.columns)[:len(COMMON)] == COMMON
    first = out.iloc[0]
    assert first["date"] == pd.Timestamp("2024-08-01")
    assert first["isin"] == "INE000A01010"
    assert first["close"] == 104.0
    assert first["volume"] == 1000


def test_both_formats_give_the_same_values_for_the_same_data():
    old = ingest.parse_old(old_rows().assign(TIMESTAMP="01-AUG-2024"))
    new = ingest.parse_udiff(udiff_rows())
    pd.testing.assert_frame_equal(
        old[COMMON].reset_index(drop=True), new[COMMON].reset_index(drop=True),
        check_dtype=False,
    )


def test_file_date_inside_file_must_match_expected_date():
    parsed = ingest.parse_old(old_rows())
    ingest.check_file_date(parsed, date(2012, 1, 2))
    with pytest.raises(ValueError):
        ingest.check_file_date(parsed, date(2012, 1, 3))


def test_series_filter_keeps_only_listed_series():
    raw = ingest.parse_old(old_rows())
    out = ingest.filter_series(raw, keep=("EQ",))
    assert set(out["series"]) == {"EQ"}


def test_series_filter_keeps_eq_when_a_name_has_two_rows_on_a_date():
    parsed = ingest.parse_old(old_rows())
    twin = parsed.iloc[[1]].copy()
    twin["isin"] = parsed.iloc[0]["isin"]
    both = pd.concat([parsed.iloc[[0]], twin], ignore_index=True)
    out = ingest.filter_series(both, keep=("EQ", "BE"))
    assert len(out) == 1
    assert out.iloc[0]["series"] == "EQ"


def test_overlapping_formats_that_agree_report_no_differences():
    old = ingest.parse_old(old_rows().assign(TIMESTAMP="01-AUG-2024"))
    new = ingest.parse_udiff(udiff_rows())
    assert len(ingest.compare_formats(old, new)) == 0


def test_overlapping_formats_that_disagree_are_reported():
    old = ingest.parse_old(old_rows().assign(TIMESTAMP="01-AUG-2024"))
    new = ingest.parse_udiff(udiff_rows())
    new.loc[0, "close"] = 110.0
    diff = ingest.compare_formats(old, new)
    assert len(diff) == 1
    assert diff.iloc[0]["isin"] == "INE000A01010"
