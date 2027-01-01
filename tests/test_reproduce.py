"""One-command reproduction and the ledger that ties the notes to the code.

Spec: docs/specs/reproduction.md. The end-to-end runs use a synthetic raw dataset, so they prove the
machinery without the real data. The full run on the real data is a manual command.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from conftest import build_panel

from quant_research.common.trial_registry import count_trials, log_trial
from quant_research.projects.india_equity_signals import reproduce as rp

ROOT = Path(__file__).resolve().parents[1]
N_NAMES = 120


# ------------------------------------------------------------------ small helpers

def test_file_hash_is_the_sha256_of_the_bytes(tmp_path):
    path = tmp_path / "x.txt"
    path.write_bytes(b"abc")
    assert rp.file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_library_versions_name_the_libraries_that_matter():
    versions = rp.library_versions()
    for name in ("python", "numpy", "pandas", "scipy", "platform"):
        assert name in versions


# ---------------------------------------------------------------------- config

def test_the_config_snapshot_has_every_group_of_parameters():
    pytest.importorskip("cvxpy")
    snap = rp.config_snapshot()
    for group in ("sample", "universe", "links", "signals", "neutralisation", "evaluation",
                  "inference", "portfolio", "validation"):
        assert group in snap
    assert snap["sample"]["in_sample_end"] == "2024-10-31"
    assert snap["portfolio"]["limits"]["cap"] == 0.02
    assert snap["validation"]["embargo_months"] == 2


def test_the_committed_expected_config_matches_the_code():
    pytest.importorskip("cvxpy")
    assert rp.config_differences(ROOT / "reproduction" / "config_expected.json") == []


def test_changing_a_parameter_makes_the_config_check_fail(monkeypatch):
    pytest.importorskip("cvxpy")
    from quant_research.projects.india_equity_signals import evaluation
    monkeypatch.setattr(evaluation, "H6_WINDOW", 100)
    diffs = rp.config_differences(ROOT / "reproduction" / "config_expected.json")
    assert len(diffs) == 1 and "h6_window" in diffs[0]


# ------------------------------------------------------------- registry comparison

def make_registry(path, rows):
    for signal, params, result, day in rows:
        log_trial(signal, params, ("2013-01-31", "2024-10-31"), result, path=path,
                  trial_date=pd.Timestamp(day).date())


BASE_ROWS = [("mom_12_1", {"a": 1}, {"ic": 0.0298, "n": 142}, "2026-12-30"),
             ("rev_1m", {"a": 2}, {"ic": 0.0075, "n": 142}, "2026-12-30")]


def test_the_registry_comparison_ignores_dates_and_accepts_equal_rows(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    make_registry(a, BASE_ROWS)
    make_registry(b, [(s, p, r, "2027-03-01") for s, p, r, _ in BASE_ROWS])
    assert rp.compare_registries(a, b) == []


def test_the_registry_comparison_flags_a_different_parameter_result_or_row_count(tmp_path):
    base = tmp_path / "base.csv"
    make_registry(base, BASE_ROWS)
    other = tmp_path / "param.csv"
    make_registry(other, [("mom_12_1", {"a": 9}, {"ic": 0.0298, "n": 142}, "2026-12-30"),
                          BASE_ROWS[1]])
    assert any("row 1" in d and "parameters" in d for d in rp.compare_registries(other, base))
    result = tmp_path / "result.csv"
    make_registry(result, [("mom_12_1", {"a": 1}, {"ic": 0.0301, "n": 142}, "2026-12-30"),
                           BASE_ROWS[1]])
    assert any("row 1" in d and "result" in d for d in rp.compare_registries(result, base))
    short = tmp_path / "short.csv"
    make_registry(short, BASE_ROWS[:1])
    assert any("rows" in d for d in rp.compare_registries(short, base))


def test_a_tiny_numeric_difference_in_a_result_is_within_tolerance(tmp_path):
    base, close = tmp_path / "base.csv", tmp_path / "close.csv"
    make_registry(base, BASE_ROWS)
    make_registry(close, [("mom_12_1", {"a": 1}, {"ic": 0.0298 + 1e-9, "n": 142}, "2026-12-30"),
                          BASE_ROWS[1]])
    assert rp.compare_registries(close, base) == []


# ------------------------------------------------------------------------ ledger

def write_toy(tmp_path, ledger_rows, note_text="the value is 4.25 and the count is 3"):
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"g": ["a", "a", "b"], "x": [1.0, 2.5, 10.0]}).to_csv(
        processed / "table.csv", index=False)
    (tmp_path / "note.md").write_text(note_text, encoding="utf-8")
    columns = ["id", "claim", "display", "note_ref", "file", "query", "column", "agg", "value",
               "tol_abs", "tol_rel", "produced_by", "config_keys"]
    ledger = pd.DataFrame(ledger_rows, columns=columns)
    path = tmp_path / "ledger.csv"
    ledger.to_csv(path, index=False)
    return path, {"processed": processed, "trial_registry": tmp_path, "notes": tmp_path}


def row(**kw):
    base = {"id": "L1", "claim": "c", "display": "4.25", "note_ref": "note.md",
            "file": "processed/table.csv", "query": "g == 'a'", "column": "x", "agg": "sum",
            "value": 3.5, "tol_abs": 0.01, "tol_rel": 0.0, "produced_by": "f", "config_keys": ""}
    base.update(kw)
    return base


def test_the_ledger_verifier_passes_a_correct_ledger_and_computes_every_aggregation(tmp_path):
    rows = [row(id="L1", agg="sum", value=3.5, display="4.25"),
            row(id="L2", agg="mean", value=1.75, display="4.25"),
            row(id="L3", agg="max", value=2.5, display="4.25"),
            row(id="L4", agg="min", value=1.0, display="4.25"),
            row(id="L5", agg="count", value=2, column="x", display="3"),
            row(id="L6", query="g == 'b'", agg="value", value=10.0, display="4.25")]
    path, roots = write_toy(tmp_path, rows)
    out = rp.verify_ledger(path, roots, repo_root=tmp_path)
    assert out["ok"].all(), out[~out["ok"]]
    assert list(out["id"]) == ["L1", "L2", "L3", "L4", "L5", "L6"]


def test_the_ledger_verifier_fails_a_wrong_value_but_allows_the_tolerance(tmp_path):
    path, roots = write_toy(tmp_path, [row(id="W", value=3.7),
                                       row(id="T", value=3.505, tol_abs=0.01),
                                       row(id="R", value=3.55, tol_abs=0.0, tol_rel=0.02)])
    out = rp.verify_ledger(path, roots, repo_root=tmp_path).set_index("id")
    assert not out.loc["W", "ok"] and "value" in out.loc["W", "message"]
    assert out.loc["T", "ok"] and out.loc["R", "ok"]


def test_the_ledger_verifier_fails_a_missing_file_a_missing_column_and_an_empty_query(tmp_path):
    path, roots = write_toy(tmp_path, [row(id="F", file="processed/nope.csv"),
                                       row(id="C", column="nope"),
                                       row(id="Q", query="g == 'zzz'")])
    out = rp.verify_ledger(path, roots, repo_root=tmp_path).set_index("id")
    assert not out["ok"].any()
    assert "file" in out.loc["F", "message"]
    assert "column" in out.loc["C", "message"]
    assert "no rows" in out.loc["Q", "message"]


def test_the_ledger_verifier_fails_a_display_that_is_not_in_the_note(tmp_path):
    path, roots = write_toy(tmp_path, [row(id="D", display="9.99")])
    out = rp.verify_ledger(path, roots, repo_root=tmp_path).set_index("id")
    assert not out.loc["D", "ok"] and "display" in out.loc["D", "message"]


def test_the_ledger_verifier_reads_the_trial_registry_by_row_count(tmp_path):
    registry = tmp_path / "trials.csv"
    make_registry(registry, BASE_ROWS)
    path, roots = write_toy(tmp_path, [row(id="N", file="trial_registry/trials.csv", query="",
                                           column="signal", agg="count", value=2, display="3")])
    out = rp.verify_ledger(path, roots, repo_root=tmp_path)
    assert out["ok"].all(), out["message"].tolist()


def test_the_real_ledger_is_well_formed():
    ledger = pd.read_csv(ROOT / "reproduction" / "ledger.csv")
    assert not ledger["id"].duplicated().any()
    for column in ("id", "claim", "display", "note_ref", "file", "column", "agg", "value",
                   "produced_by"):
        assert ledger[column].notna().all(), column
    assert set(ledger["agg"]) <= {"value", "mean", "max", "min", "sum", "count"}
    assert len(ledger) >= 30
    for note in ledger["note_ref"].unique():
        assert (ROOT / note).exists(), note


# ------------------------------------------------------------ the end-to-end run

def synthetic_raw(tmp_path, seed=0):
    """A raw folder with a manifest and a Nifty list, and a synthetic prices_raw parquet."""
    raw = tmp_path / "raw"
    (raw / "nifty500").mkdir(parents=True)
    pd.DataFrame({"date": ["2013-01-31", "2013-02-01"], "status": ["ok", "ok"],
                  "format": ["old", "old"], "file": ["a.zip", "b.zip"]}
                 ).to_csv(raw / "manifest.csv", index=False)
    isins = [f"INE{i:06d}A01010" for i in range(N_NAMES)]
    sectors = ["Financial Services", "Healthcare", "Power", "Chemicals"]
    rows = [f"Name {i},{sectors[i % 4]},SYM{i},EQ,{isin}" for i, isin in enumerate(isins[:100])]
    (raw / "nifty500" / "ind_nifty500list.csv").write_text(
        "Company Name,Industry,Symbol,Series,ISIN Code\n" + "\n".join(rows) + "\n",
        encoding="utf-8")
    panel = build_panel(isins=tuple(isins), n_days=1200, start="2012-01-02", seed=seed)
    parquet = tmp_path / f"prices_raw_{seed}.parquet"
    panel.to_parquet(parquet, index=False)
    return raw, parquet


@pytest.fixture(scope="module")
def fast_runs(tmp_path_factory):
    """The reproduction without the cvxpy stages, run twice into separate folders."""
    tmp = tmp_path_factory.mktemp("reproduce")
    raw, parquet = synthetic_raw(tmp)
    repo_registry = ROOT / "trial_registry" / "trials.csv"
    before = repo_registry.read_bytes() if repo_registry.exists() else None
    outs = []
    for k in (1, 2):
        out = tmp / f"out{k}"
        result = rp.run(out_dir=out, raw_dir=raw, stage="analysis", from_parquet=parquet,
                        skip_portfolio=True, verbose=False)
        outs.append((out, result))
    return outs, before, repo_registry


def test_a_run_writes_its_outputs_under_the_out_dir_and_leaves_the_repository_registry_alone(
        fast_runs):
    outs, before, repo_registry = fast_runs
    out, _ = outs[0]
    for name in ("processed/survivorship_gap.csv", "processed/signal_ic_summary.csv",
                 "processed/signal_inference.csv", "processed/signals.parquet",
                 "trial_registry/trials.csv", "run_manifest.json"):
        assert (out / name).exists(), name
    after = repo_registry.read_bytes() if repo_registry.exists() else None
    assert after == before


def test_the_reproduced_registry_logs_the_eleven_signal_trials_only_when_portfolios_are_skipped(
        fast_runs):
    outs, _, _ = fast_runs
    assert count_trials(outs[0][0] / "trial_registry" / "trials.csv") == 11


def test_two_runs_on_the_same_data_agree(fast_runs):
    outs, _, _ = fast_runs
    (a, _), (b, _) = outs
    assert rp.compare_registries(a / "trial_registry" / "trials.csv",
                                 b / "trial_registry" / "trials.csv") == []
    for name in ("signal_ic_summary", "signal_inference", "survivorship_gap",
                 "decile_turnover", "ic_half_life"):
        first = pd.read_csv(a / "processed" / f"{name}.csv")
        second = pd.read_csv(b / "processed" / f"{name}.csv")
        pd.testing.assert_frame_equal(first, second, check_exact=False, rtol=1e-9, atol=1e-12)


def test_the_manifest_records_what_is_needed_to_trust_a_run(fast_runs):
    outs, _, _ = fast_runs
    manifest = json.loads((outs[0][0] / "run_manifest.json").read_text(encoding="utf-8"))
    for key in ("git_commit", "git_clean", "utc_time", "versions", "config", "inputs",
                "stage_seconds", "outputs", "registry", "random_numbers"):
        assert key in manifest, key
    assert manifest["random_numbers"] == "none used in the production code"
    assert manifest["registry"]["rows"] == 11
    assert any(o["path"].endswith("signal_ic_summary.csv") and len(o["sha256"]) == 64
               for o in manifest["outputs"])
    assert {"raw_manifest.csv", "nifty500_list.csv", "prices_raw.parquet"} <= set(
        manifest["inputs"])
    assert all(len(h) == 64 for h in manifest["inputs"].values())


def test_the_run_report_says_what_was_done(fast_runs):
    outs, _, _ = fast_runs
    result = outs[0][1]
    assert result["stages_run"] == ["analysis"]
    assert result["skipped_portfolio"] is True
    assert result["ok"] is True


def test_the_verify_stage_can_run_alone_against_an_existing_output_folder(fast_runs, tmp_path):
    outs, _, _ = fast_runs
    out = outs[0][0]
    committed = tmp_path / "committed.csv"
    shutil.copy(out / "trial_registry" / "trials.csv", committed)
    path, roots = write_toy(tmp_path, [row(id="X", display="4.25")])
    result = rp.run(out_dir=out, stage="verify", committed_registry=committed, ledger=path,
                    ledger_roots=roots, repo_root=tmp_path, expected_config=None, verbose=False)
    assert result["stages_run"] == ["verify"]
    assert result["ok"] is True
    assert result["registry_differences"] == []


def test_a_failing_ledger_makes_the_verification_fail(fast_runs, tmp_path):
    outs, _, _ = fast_runs
    path, roots = write_toy(tmp_path, [row(id="X", value=99.0)])
    result = rp.run(out_dir=outs[0][0], stage="verify", committed_registry=None, ledger=path,
                    ledger_roots=roots, repo_root=tmp_path, expected_config=None, verbose=False)
    assert result["ok"] is False
    assert not result["ledger"]["ok"].all()


def test_the_command_line_has_the_documented_options():
    parser = rp.build_parser()
    args = parser.parse_args(["--stage", "analysis", "--skip-portfolio", "--out-dir", "x",
                              "--from-parquet", "p.parquet"])
    assert args.stage == "analysis" and args.skip_portfolio and args.out_dir == "x"
    assert parser.parse_args([]).stage == "all"


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    pytest.importorskip("cvxpy")
    tmp = tmp_path_factory.mktemp("reproduce_full")
    raw, parquet = synthetic_raw(tmp, seed=3)
    out = tmp / "out"
    return out, rp.run(out_dir=out, raw_dir=raw, stage="analysis", from_parquet=parquet,
                       skip_portfolio=False, verbose=False)


def test_the_full_run_logs_sixteen_trials_in_its_own_registry(full_run):
    out, result = full_run
    registry = pd.read_csv(out / "trial_registry" / "trials.csv")
    assert len(registry) == 16
    assert list(registry["signal"].iloc[11:]) == [
        "portfolio_A", "portfolio_B", "portfolio_C", "portfolio_B_cap1", "portfolio_C_rate025"]
    for name in ("portfolio_summary.csv", "validation_dsr.csv", "validation_pbo.csv"):
        assert (out / "processed" / name).exists()
    assert result["skipped_portfolio"] is False


def test_the_skip_flag_stops_before_the_portfolio_outputs(fast_runs):
    outs, _, _ = fast_runs
    assert not (outs[0][0] / "processed" / "portfolio_summary.csv").exists()


# ------------------------------------------------------------ derived tables

def test_the_config_includes_the_publication_dates():
    pytest.importorskip("cvxpy")
    dates = rp.config_snapshot()["validation"]["publication_dates"]
    assert dates["mom_12_1"] == "1993-03" and dates["vol_60d"] == "2014-01"


def test_derive_tables_builds_the_publication_split_from_the_saved_ic_table(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    index = pd.date_range("2013-01-31", periods=30, freq=pd.offsets.MonthEnd())
    ic = pd.concat([pd.DataFrame({"month_end": index, "signal": name, "ic_neutral": 0.02})
                    for name in ("mom_12_1", "rev_1m", "vol_60d", "beta_60d", "ivol_60d")])
    ic.to_csv(processed / "signal_ic_monthly.csv", index=False)
    assert rp.derive_tables(tmp_path) == ["validation_publication_split.csv"]
    table = pd.read_csv(processed / "validation_publication_split.csv")
    assert len(table) == 5 and not table["estimable"].any()
    assert rp.derive_tables(tmp_path / "nothing_here") == []
