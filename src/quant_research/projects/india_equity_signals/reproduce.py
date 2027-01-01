"""One-command reproduction of Project A, and the ledger that ties the notes to the code.

    python -m quant_research.projects.india_equity_signals.reproduce --help

Spec: docs/specs/reproduction.md. Everything a run writes goes under --out-dir, including its own
trial registry, so a reproduction never changes the repository's results or its trial count.
"""
import argparse
import hashlib
import inspect
import json
import math
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from quant_research.common import preprocessing
from quant_research.projects.india_equity_signals import (
    evaluation,
    inference,
    neutralise,
    signal_study,
    validation,
)
from quant_research.projects.india_equity_signals import signals as signal_features
from quant_research.projects.india_equity_signals.signal_study import SignalStudy

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RAW = ROOT / "data" / "raw"
DEFAULT_EXPECTED_CONFIG = ROOT / "reproduction" / "config_expected.json"
DEFAULT_LEDGER = ROOT / "reproduction" / "ledger.csv"
DEFAULT_REGISTRY = ROOT / "trial_registry" / "trials.csv"
SECTOR_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
STAGES = ("data", "analysis", "verify", "all")


# ------------------------------------------------------------------ small helpers

def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions() -> dict:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "matplotlib", "pyarrow", "cvxpy", "clarabel"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _git(*args) -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                             timeout=30, check=False)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _default(func, name):
    return inspect.signature(func).parameters[name].default


# ------------------------------------------------------------------------ config

def config_snapshot() -> dict:
    """Every parameter that affects a Project A result, as read from the code today."""
    from quant_research.projects.india_equity_signals import portfolio

    limits = portfolio.Limits()
    snapshot = {
        "sample": {
            "in_sample_start": str(signal_study.IN_SAMPLE[0]),
            "in_sample_end": str(signal_study.IN_SAMPLE[1]),
            "holdout_start": str(signal_study.HOLDOUT_START),
            "last_decision": str(signal_study.LAST_DECISION),
        },
        "universe": {
            "top_n": _default(preprocessing.build_universe, "top_n"),
            "min_price": _default(preprocessing.build_universe, "min_price"),
            "min_history_days": _default(preprocessing.build_universe, "min_history_days"),
            "liquidity_window_days": _default(preprocessing.build_universe,
                                              "liquidity_window_days"),
            "recent_trade_days": _default(preprocessing.build_universe, "recent_trade_days"),
            "alive_within_days": preprocessing.ALIVE_WITHIN_DAYS,
            "jump_threshold": preprocessing.JUMP_THRESHOLD,
        },
        "links": {
            "link_tolerance": preprocessing.LINK_TOLERANCE,
            "max_gap_days": _default(preprocessing.link_isin_changes, "max_gap_days"),
            "max_overlap_days": _default(preprocessing.link_isin_changes, "max_overlap_days"),
            "fund_prefixes": list(preprocessing.FUND_PREFIXES),
        },
        "signals": {
            "window": signal_features.WINDOW,
            "min_obs": signal_features.MIN_OBS,
            "beta_shrink": signal_features.SHRINK,
            "fallback_days": signal_features.FALLBACK_DAYS,
            "min_market_names": signal_features.MIN_MARKET_NAMES,
            "orientation": dict(signal_features.ORIENTATION),
        },
        "neutralisation": {
            "exposures": {k: list(v) for k, v in neutralise.EXPOSURES.items()},
            "min_names": neutralise.MIN_NAMES,
        },
        "evaluation": {
            "min_names": evaluation.MIN_NAMES,
            "h6_window": evaluation.H6_WINDOW,
            "h6_min_obs": evaluation.H6_MIN_OBS,
            "h6_target": evaluation.H6_TARGET,
            "h6_cap": evaluation.H6_CAP,
        },
        "inference": {
            "nw_lags": inference.NW_LAGS,
            "min_names": inference.MIN_NAMES,
            "no_decay_lambda": inference.NO_DECAY_LAMBDA,
            "horizons": [1, 60],
        },
        "portfolio": {
            "limits": {k: v for k, v in vars(limits).items()},
            "capital": portfolio.CAPITAL,
            "spread_bps": portfolio.SPREAD_BPS,
            "impact": portfolio.IMPACT,
            "ic_lag": portfolio.IC_LAG,
            "min_ic_months": portfolio.MIN_IC_MONTHS,
            "ic_floor": portfolio.IC_FLOOR,
            "cost_grid_spread_bps": [5, 10, 20],
            "cost_grid_impact": [0.5, 1.0, 1.5],
        },
        "validation": {
            "embargo_months": validation.EMBARGO_MONTHS,
            "n_folds": validation.N_FOLDS,
            "n_blocks": validation.N_BLOCKS,
            "min_months": validation.MIN_MONTHS,
            "dsr_variance_rule": "1/T (no skill), observed spread as a check",
            "publication_dates": dict(validation.PUBLICATION_DATES),
            "min_publication_months": validation.MIN_PUBLICATION_MONTHS,
        },
    }
    return json.loads(json.dumps(snapshot, default=str))


def _flatten(tree, prefix=""):
    flat = {}
    for key, value in tree.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten(value, name))
        else:
            flat[name] = value
    return flat


def config_differences(expected_path) -> list:
    """Parameters whose value in the code differs from the committed expected config."""
    expected = _flatten(json.loads(Path(expected_path).read_text(encoding="utf-8")))
    actual = _flatten(config_snapshot())
    diffs = []
    for key in sorted(set(expected) | set(actual)):
        if key not in actual:
            diffs.append(f"{key}: in the expected config but not in the code")
        elif key not in expected:
            diffs.append(f"{key}: in the code but not in the expected config")
        elif expected[key] != actual[key]:
            diffs.append(f"{key}: expected {expected[key]!r}, code has {actual[key]!r}")
    return diffs


# ------------------------------------------------------------------ registry check

def _close(a, b, rel_tol) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], rel_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, rel_tol) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-12)
    return a == b


def compare_registries(reproduced, committed, rel_tol: float = 1e-6) -> list:
    """Differences between two trial registries, ignoring the dates: the row count, and for each
    row the signal name, data window, parameters and result (numbers within rel_tol)."""
    a = pd.read_csv(reproduced, dtype=str, keep_default_na=False)
    b = pd.read_csv(committed, dtype=str, keep_default_na=False)
    diffs = []
    if len(a) != len(b):
        diffs.append(f"rows: reproduced {len(a)}, committed {len(b)}")
    for i in range(min(len(a), len(b))):
        x, y = a.iloc[i], b.iloc[i]
        if x["signal"] != y["signal"]:
            diffs.append(f"row {i + 1}: signal differs ({x['signal']} against {y['signal']})")
        if x["data_window"] != y["data_window"]:
            diffs.append(f"row {i + 1}: data_window differs")
        for column in ("parameters", "result"):
            same = _close(_load_json(x[column]), _load_json(y[column]), rel_tol)
            if not same:
                word = "parameters differ" if column == "parameters" else "result differs"
                diffs.append(f"row {i + 1}: {word} ({x['signal']})")
    return diffs


def _load_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


# -------------------------------------------------------------------------- ledger

AGGREGATIONS = ("value", "mean", "max", "min", "sum", "count")


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _check_row(row, roots: dict, repo_root: Path) -> tuple:
    """(computed value or NaN, list of problems) for one ledger row."""
    problems, computed = [], float("nan")
    root_key, _, rest = str(row["file"]).partition("/")
    if root_key not in roots:
        return computed, [f"file: unknown root {root_key!r}"]
    path = Path(roots[root_key]) / rest
    note = repo_root / str(row["note_ref"])
    if not note.exists() or str(row["display"]) not in note.read_text(encoding="utf-8"):
        problems.append(f"display {row['display']!r} not found in {row['note_ref']}")
    if not path.exists():
        return computed, [f"file not found: {row['file']}"] + problems
    table = _read_table(path)
    query = row["query"]
    if isinstance(query, str) and query.strip():
        try:
            table = table.query(query)
        except (NameError, SyntaxError, TypeError, ValueError, KeyError) as error:
            # a bad query is a ledger error, not a crash
            return computed, [f"query failed: {error}"] + problems
        if table.empty:
            return computed, [f"query matched no rows: {query}"] + problems
    if row["column"] not in table.columns:
        return computed, [f"column not found: {row['column']}"] + problems
    column, agg = table[row["column"]], row["agg"]
    if agg == "count":
        computed = float(column.notna().sum())
    elif agg == "value":
        if len(column) != 1:
            return computed, [f"agg value needs exactly one row, got {len(column)}"] + problems
        computed = float(column.iloc[0])
    elif agg in ("mean", "max", "min", "sum"):
        computed = float(getattr(column, agg)())
    else:
        return computed, [f"unknown agg {agg!r}"] + problems
    expected = float(row["value"])
    allowed = max(float(row["tol_abs"] or 0.0), float(row["tol_rel"] or 0.0) * abs(expected))
    if not abs(computed - expected) <= allowed:
        problems.append(f"value {computed:.6g} differs from expected {expected:.6g} "
                        f"(allowed {allowed:.3g})")
    return computed, problems


def verify_ledger(ledger_path, roots: dict, repo_root=ROOT) -> pd.DataFrame:
    """Check every ledger row against the output tables and its note.

    roots maps the first path component of a ledger file ("processed", "trial_registry") to a
    folder. A row passes when the computed number is within tolerance of its expected value and
    its display string appears in its note. Returns id, ok, computed, expected, message.
    """
    ledger = pd.read_csv(ledger_path, dtype={"id": str, "display": str})
    repo_root = Path(repo_root)
    rows = []
    for _, row in ledger.iterrows():
        computed, problems = _check_row(row, roots, repo_root)
        rows.append({"id": row["id"], "ok": not problems, "computed": computed,
                     "expected": row["value"], "message": "; ".join(problems)})
    return pd.DataFrame(rows, columns=["id", "ok", "computed", "expected", "message"])


# ------------------------------------------------------------------------ manifest

def _registry_digest(path: Path) -> dict:
    if not path.exists():
        return {"rows": 0, "digest": None}
    table = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns=["date"],
                                                                      errors="ignore")
    text = table.to_csv(index=False).encode("utf-8")
    return {"rows": len(table), "digest": hashlib.sha256(text).hexdigest()}


def build_manifest(out_dir: Path, inputs: dict, stage_seconds: dict, skipped_portfolio: bool) -> dict:
    out_dir = Path(out_dir)
    outputs = [{"path": p.relative_to(out_dir).as_posix(), "size": p.stat().st_size,
                "sha256": file_sha256(p)}
               for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "run_manifest.json"]
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_clean": _git("status", "--porcelain") == "",
        "utc_time": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": library_versions(),
        "config": config_snapshot(),
        "inputs": {name: file_sha256(path) for name, path in inputs.items() if Path(path).exists()},
        "stage_seconds": stage_seconds,
        "skipped_portfolio": skipped_portfolio,
        "outputs": outputs,
        "registry": _registry_digest(out_dir / "trial_registry" / "trials.csv"),
        "random_numbers": "none used in the production code",
    }


# --------------------------------------------------------------------------- stages

def download_inputs(raw_dir: Path) -> None:
    """The data stage: the resumable bhavcopy downloader and the Nifty 500 list."""
    from quant_research.projects.india_equity_signals import download_bhavcopy

    if Path(raw_dir).resolve() != DEFAULT_RAW.resolve():
        raise ValueError("the bhavcopy downloader writes to data/raw/bhavcopy, so the data stage "
                         "needs the default --raw-dir")
    download_bhavcopy.main()
    target = Path(raw_dir) / "nifty500" / "ind_nifty500list.csv"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(SECTOR_URL, headers=download_bhavcopy.HEADERS)
        with urllib.request.urlopen(request, timeout=60) as response:
            target.write_bytes(response.read())


def derive_tables(out_dir) -> list:
    """Cheap tables computed from saved outputs, rebuilt every time so they cannot go stale.

    Today that is the publication-date split (docs/specs/publication_split.md), made from the
    saved monthly IC table. Returns the names of the files written.
    """
    processed = Path(out_dir) / "processed"
    source = processed / "signal_ic_monthly.csv"
    if not source.exists():
        return []
    ic = pd.read_csv(source, parse_dates=["month_end"])
    validation.publication_split(ic).to_csv(processed / "validation_publication_split.csv",
                                            index=False)
    return ["validation_publication_split.csv"]


def run_analysis(out_dir: Path, raw_dir: Path, from_parquet, skip_portfolio: bool,
                 verbose: bool) -> dict:
    """Rebuild every table and chart under out_dir with a fresh trial registry of its own."""
    out_dir = Path(out_dir)
    registry = out_dir / "trial_registry" / "trials.csv"
    registry.parent.mkdir(parents=True, exist_ok=True)
    if registry.exists():
        registry.unlink()                      # a reproduction logs its own trials, from zero
    study = SignalStudy(raw_dir=Path(raw_dir) / "bhavcopy" if (Path(raw_dir) / "bhavcopy").is_dir()
                        else Path(raw_dir),
                        processed_dir=out_dir / "processed", figure_dir=out_dir / "figures",
                        sector_file=Path(raw_dir) / "nifty500" / "ind_nifty500list.csv",
                        verbose=verbose)
    if from_parquet is not None:
        study.prices_raw = pd.read_parquet(from_parquet)
    seconds = {}

    def timed(name, step):
        start = time.time()
        step()
        seconds[name] = round(time.time() - start, 1)

    timed("run", study.run)
    timed("evaluate_signals", lambda: study.evaluate_signals(registry_path=registry))
    timed("infer_signals", lambda: study.infer_signals(registry_path=registry))
    if not skip_portfolio:
        timed("build_portfolios", lambda: study.build_portfolios(registry_path=registry))
        timed("run_validation", lambda: study.run_validation(registry_path=registry))
    return seconds


def run(out_dir, raw_dir=DEFAULT_RAW, stage: str = "all", from_parquet=None,
        skip_portfolio: bool = False, committed_registry=DEFAULT_REGISTRY, ledger=DEFAULT_LEDGER,
        ledger_roots=None, repo_root=ROOT, expected_config=DEFAULT_EXPECTED_CONFIG,
        verbose: bool = True) -> dict:
    """Run the stages asked for and return a report. ok is False if any check failed."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    out_dir, raw_dir = Path(out_dir), Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = ("data", "analysis", "verify") if stage == "all" else (stage,)
    report = {"stages_run": [], "skipped_portfolio": bool(skip_portfolio), "ok": True,
              "ledger": None, "registry_differences": [], "config_differences": []}
    seconds = {}

    if "data" in wanted:
        start = time.time()
        download_inputs(raw_dir)
        seconds["data"] = round(time.time() - start, 1)
        report["stages_run"].append("data")

    if "analysis" in wanted:
        seconds.update(run_analysis(out_dir, raw_dir, from_parquet, skip_portfolio, verbose))
        derive_tables(out_dir)
        inputs ={"raw_manifest.csv": raw_dir / "manifest.csv",
                  "nifty500_list.csv": raw_dir / "nifty500" / "ind_nifty500list.csv"}
        if (raw_dir / "bhavcopy" / "manifest.csv").exists():
            inputs["raw_manifest.csv"] = raw_dir / "bhavcopy" / "manifest.csv"
        if from_parquet is not None:
            inputs["prices_raw.parquet"] = Path(from_parquet)
        manifest = build_manifest(out_dir, inputs, seconds, skip_portfolio)
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2),
                                                   encoding="utf-8")
        report["stages_run"].append("analysis")

    if "verify" in wanted:
        derive_tables(out_dir)
        roots = ledger_roots or {"processed": out_dir / "processed",
                                 "trial_registry": out_dir / "trial_registry",
                                 "notes": repo_root}
        if expected_config is not None and Path(expected_config).exists():
            report["config_differences"] = config_differences(expected_config)
        if committed_registry is not None and Path(committed_registry).exists():
            report["registry_differences"] = compare_registries(
                out_dir / "trial_registry" / "trials.csv", committed_registry)
        if ledger is not None and Path(ledger).exists():
            report["ledger"] = verify_ledger(ledger, roots, repo_root)
        report["stages_run"].append("verify")
        report["ok"] = (not report["config_differences"] and not report["registry_differences"]
                        and (report["ledger"] is None or bool(report["ledger"]["ok"].all())))
    return report


# ----------------------------------------------------------------------- command line

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reproduce", description="Rebuild every Project A table and chart from the raw "
        "data in a fresh folder, then check the numbers in the notes against the outputs.")
    parser.add_argument("--out-dir", default=str(ROOT / "reproduction" / "out"),
                        help="where everything is written (default reproduction/out)")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW),
                        help="folder with bhavcopy/ and nifty500/ (default data/raw)")
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--from-parquet", default=None,
                        help="start from a saved prices_raw.parquet, skipping the zip parse")
    parser.add_argument("--skip-portfolio", action="store_true",
                        help="stop before the cvxpy steps (portfolios and validation)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run(out_dir=args.out_dir, raw_dir=args.raw_dir, stage=args.stage,
                 from_parquet=args.from_parquet, skip_portfolio=args.skip_portfolio)
    print(f"stages run: {report['stages_run']}")
    for line in report["config_differences"]:
        print("config:", line)
    for line in report["registry_differences"]:
        print("registry:", line)
    if report["ledger"] is not None:
        bad = report["ledger"][~report["ledger"]["ok"]]
        print(f"ledger: {len(report['ledger']) - len(bad)} of {len(report['ledger'])} numbers "
              "verified")
        for _, row in bad.iterrows():
            print(f"  {row['id']}: {row['message']}")
    print("OK" if report["ok"] else "FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
