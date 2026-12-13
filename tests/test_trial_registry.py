import csv
import json
from datetime import date

import pytest

from quant_research.common.trial_registry import COLUMNS, count_trials, log_trial


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log(path, **overrides):
    args = {
        "signal": "mom_12_1",
        "parameters": {"formation": 12, "skip": 1},
        "data_window": ("2012-01-02", "2024-12-31"),
        "result": {"rank_ic": 0.02, "t_stat": 1.4},
        "path": path,
        "trial_date": date(2026, 12, 7),
    }
    args.update(overrides)
    return log_trial(**args)


def test_first_trial_creates_file_with_header_and_id_one(tmp_path):
    path = tmp_path / "trials.csv"
    assert log(path) == 1
    assert list(read_rows(path)[0].keys()) == COLUMNS


def test_ids_increase_and_count_matches(tmp_path):
    path = tmp_path / "trials.csv"
    ids = [log(path), log(path), log(path)]
    assert ids == [1, 2, 3]
    assert count_trials(path) == 3


def test_count_is_zero_when_no_file(tmp_path):
    assert count_trials(tmp_path / "missing.csv") == 0


def test_identical_reruns_each_count(tmp_path):
    path = tmp_path / "trials.csv"
    log(path)
    log(path)
    assert count_trials(path) == 2


def test_discarded_variant_still_counts(tmp_path):
    path = tmp_path / "trials.csv"
    log(path, result="abandoned: wrong sign")
    assert count_trials(path) == 1


def test_log_is_append_only(tmp_path):
    path = tmp_path / "trials.csv"
    log(path)
    before = path.read_text(encoding="utf-8")
    log(path, signal="rev_1m")
    after = path.read_text(encoding="utf-8")
    assert after.startswith(before)


def test_parameter_order_does_not_change_stored_text(tmp_path):
    path = tmp_path / "trials.csv"
    log(path, parameters={"formation": 12, "skip": 1})
    log(path, parameters={"skip": 1, "formation": 12})
    rows = read_rows(path)
    assert rows[0]["parameters"] == rows[1]["parameters"]


def test_round_trip_of_parameters_window_and_date(tmp_path):
    path = tmp_path / "trials.csv"
    log(path)
    row = read_rows(path)[0]
    assert json.loads(row["parameters"]) == {"formation": 12, "skip": 1}
    assert row["data_window"] == "2012-01-02/2024-12-31"
    assert row["date"] == "2026-12-07"
    assert json.loads(row["result"]) == {"rank_ic": 0.02, "t_stat": 1.4}


def test_string_window_and_string_result_are_kept_as_given(tmp_path):
    path = tmp_path / "trials.csv"
    log(path, data_window="in-sample", result="no result yet")
    row = read_rows(path)[0]
    assert row["data_window"] == "in-sample"
    assert row["result"] == "no result yet"


def test_commas_quotes_and_newlines_survive(tmp_path):
    path = tmp_path / "trials.csv"
    nasty = 'a, "quoted"\nsecond line'
    log(path, result=nasty)
    assert read_rows(path)[0]["result"] == nasty
    assert count_trials(path) == 1


def test_default_date_is_today(tmp_path):
    path = tmp_path / "trials.csv"
    log(path, trial_date=None)
    assert read_rows(path)[0]["date"] == date.today().isoformat()


def test_empty_signal_is_rejected_and_nothing_is_written(tmp_path):
    path = tmp_path / "trials.csv"
    with pytest.raises(ValueError):
        log(path, signal="   ")
    assert not path.exists()


def test_parameters_must_be_a_dict(tmp_path):
    path = tmp_path / "trials.csv"
    with pytest.raises(TypeError):
        log(path, parameters="formation=12")
    assert count_trials(path) == 0


def test_window_tuple_must_have_two_entries(tmp_path):
    path = tmp_path / "trials.csv"
    with pytest.raises(ValueError):
        log(path, data_window=("2012-01-02",))
    assert count_trials(path) == 0
