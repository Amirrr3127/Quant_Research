import csv
import json
from datetime import date

import pandas as pd
import pytest

from quant_research.common.trial_registry import COLUMNS, count_trials
from quant_research.projects.india_equity_signals.signal_study import (
    HOLDOUT_START,
    IN_SAMPLE,
    SignalStudy,
)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def study(tmp_path):
    """A SignalStudy on a tiny fake raw folder. No real data is read or written."""
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({
        "date": ["2013-01-31", "2013-02-01"],
        "status": ["ok", "ok"],
        "format": ["old", "old"],
        "file": ["a.zip", "b.zip"],
    }).to_csv(raw / "manifest.csv", index=False)
    return SignalStudy(raw_dir=raw, processed_dir=tmp_path / "processed", verbose=False)


@pytest.fixture
def registry(tmp_path):
    return tmp_path / "trials.csv"


def log(study, registry, **overrides):
    args = {
        "signal": "mom_12_1",
        "parameters": {"formation": 12, "skip": 1},
        "result": {"rank_ic": 0.02},
        "registry_path": registry,
    }
    args.update(overrides)
    return study.log_trial(**args)


def test_first_call_returns_id_one_and_writes_header(study, registry):
    assert log(study, registry) == 1
    assert list(read_rows(registry)[0].keys()) == COLUMNS


def test_each_call_adds_one_row_with_increasing_ids(study, registry):
    ids = [log(study, registry), log(study, registry, signal="rev_1m"), log(study, registry)]
    assert ids == [1, 2, 3]
    assert count_trials(registry) == 3


def test_row_holds_signal_parameters_and_result(study, registry):
    log(study, registry)
    row = read_rows(registry)[0]
    assert row["signal"] == "mom_12_1"
    assert json.loads(row["parameters"]) == {"formation": 12, "skip": 1}
    assert json.loads(row["result"]) == {"rank_ic": 0.02}


def test_window_is_always_the_in_sample_window(study, registry):
    log(study, registry)
    start, end = IN_SAMPLE
    assert read_rows(registry)[0]["data_window"] == f"{start}/{end}"


def test_caller_cannot_override_the_window(study, registry):
    with pytest.raises(TypeError):
        log(study, registry, data_window=("2013-01-31", "2026-11-30"))


def test_in_sample_window_ends_before_the_holdout(study):
    assert IN_SAMPLE[0] < IN_SAMPLE[1] < HOLDOUT_START
    assert HOLDOUT_START == date(2024, 12, 1)


def test_bad_input_is_rejected_and_nothing_is_written(study, registry):
    with pytest.raises(ValueError):
        log(study, registry, signal="  ")
    with pytest.raises(TypeError):
        log(study, registry, parameters="formation=12")
    assert count_trials(registry) == 0


def test_building_the_study_does_not_log_a_trial(study, registry):
    assert count_trials(registry) == 0
