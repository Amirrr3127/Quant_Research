# Spec: one-command reproduction and traceability of Project A (week 10)

Module: `src/quant_research/projects/india_equity_signals/reproduce.py`
Tests: `tests/test_reproduce.py`
Written before the code. Choices marked "fixed here" were made on 2026-12-30.

## Purpose
Anyone with the repository and the raw data can rebuild every Project A table and chart with one
command, and can check that every number in the written notes is what the code produces. Nothing
is edited by hand between the raw files and the numbers in the note.

## The command
`python -m quant_research.projects.india_equity_signals.reproduce` with these options:
- `--out-dir DIR` (default `reproduction/out`, gitignored): everything the run writes goes here: processed tables, figures, a fresh trial registry, and the run manifest. The repository's own `trial_registry/trials.csv`, `data/processed/` and `docs/figures/` are never touched.
- `--raw-dir DIR` (default `data/raw`): the bhavcopy zips and `nifty500/ind_nifty500list.csv`.
- `--stage` one of `data`, `analysis`, `verify`, `all` (default `all`).
- `--from-parquet FILE`: start the analysis from a saved `prices_raw.parquet` and skip the 15-minute parse of 3,700 zips.
- `--skip-portfolio`: stop before the cvxpy steps, for a machine without cvxpy.

Stages, in order:
1. **data** (needs the network, only if asked): the resumable bhavcopy downloader, and the Nifty 500 list from niftyindices.com. Records the SHA-256 of `manifest.csv` and the sector file so a run can say exactly which inputs it used.
2. **analysis:** `SignalStudy.run()` (data layer, company panel, adjustment, universe, survivorship, signals, neutralisation), then `evaluate_signals`, `infer_signals`, `build_portfolios` and `run_validation`. Every logging step is given the registry inside `--out-dir`, so a reproduction logs its own 16 trials into its own registry. It never adds to the repository's.
3. **verify:** the ledger check below, then a comparison of the reproduced registry with the committed one: same 16 rows in the same order with the same signal names, parameters and data windows, results equal within tolerance, dates ignored.

## Determinism and seeds (fixed here)
The production code uses no random numbers, so there are no seeds to set. The manifest says so. The only sources of variation are library versions and floating-point differences between machines, so everything is compared with tolerances (below) and the manifest records Python, numpy, pandas, scipy, cvxpy and the solver versions.

## Configuration in files (fixed here)
The parameters live in code constants. `reproduction/config_expected.json` (committed) lists every parameter that affects a result: sample window and holdout start, last decision date, universe rules, alive window, link tolerance and windows, signal windows and minimum observations, neutralisation exposures, optimiser limits, cost parameters, trading rate, validation settings (embargo, folds, blocks, DSR variance rule), and the cost and sensitivity grids. Each run writes the actual values it used to `run_manifest.json`. A test and the verify stage fail if the code's values differ from the committed file, so a parameter cannot change without the change being committed and visible.

## The run manifest
`run_manifest.json`: git commit and whether the working tree was clean, UTC time, platform, library versions, the config values used, input hashes, wall time per stage, the list of output files with sizes and SHA-256 hashes, and the trial registry digest (row count and a hash of the non-date columns).

## The ledger (fixed here)
`reproduction/ledger.csv` (committed) has one row per number quoted in the notes. Columns:
- `id`: L001, L002, and so on.
- `claim`: the sentence the number supports, and `display`: the number exactly as written in the note.
- `note_ref`: the note file the number appears in.
- `file`: the output table that holds it (relative to the out directory), `query`: a pandas filter selecting the rows (may be empty), `column`, and `agg`: one of value, mean, max, min, sum, count.
- `value`, `tol_abs`, `tol_rel`: the expected value and the allowed difference.
- `produced_by`: the function that makes the table, and `config_keys`: the config entries it depends on.
The verifier computes each number from the reproduced outputs and checks it against `value` within tolerance. It also checks that `display` appears in `note_ref`, so a note cannot drift from the ledger. A row whose source file or column does not exist is an error.

The first ledger covers the headline numbers of the week 5 to 9 notes: survivorship (the averages and the vanished count), company links, IC and Newey-West results, the Holm and Benjamini-Hochberg values, the decile spread and turnover, the three portfolios, the deflated Sharpe ratios, PBO, and the registry count.

## The research note and the ledger
The week 10 research note is written from a template where every number is a placeholder naming a ledger id. A render step fills the placeholders from the verified outputs, and fails if a placeholder has no ledger row or a ledger row fails verification. So every number in the note comes from the code by construction. A check lists any digits in the prose outside placeholders, for review.

## CI
CI already runs from a fresh clone on every push. The fast reproduction test runs the analysis stage on a small synthetic dataset seeded as `prices_raw.parquet`, so CI proves the machinery without the real data. The full run on the real data is a manual command, and its manifest is committed once so a stranger can compare.

## What would make it wrong
- **A run that changes the repository's results or registry:** Guard: all output goes to `--out-dir`, tested by checking the repository files are unchanged after a run.
- **A parameter changed without notice:** Guard: the config-expected check.
- **A note number that no longer matches the code:** Guard: the ledger check and the display check.
- **A reproduction that only works on this machine:** Guard: the manifest records versions, tolerances absorb floating-point noise, and a clean-environment run is the acceptance test.
- **A reproduction that inflates the trial count:** Guard: it uses its own registry and the verify stage compares it with the committed one.

## Tests this spec requires
- A run on synthetic data writes every expected output under `--out-dir` and nothing outside it; the repository registry and `data/processed` are unchanged.
- The reproduced registry has the same rows (apart from dates) as a second reproduction on the same data.
- Two runs on the same data give outputs that agree within tolerance.
- The manifest contains the commit, versions, config, input hashes, timings and output hashes.
- The config check passes for the code as committed and fails when a constant is changed.
- The ledger verifier passes a correct toy ledger and fails each of: a wrong value, a missing file, a missing column, a display string absent from its note, and a query that matches no rows.
- The registry comparison fails when a parameter or a result differs beyond tolerance, and ignores dates.
- Stage selection works, and `--skip-portfolio` stops before the cvxpy steps.
