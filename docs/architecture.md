# Architecture: what lives where

Updated 2026-12-13, after the restructure.

## The repo

```mermaid
flowchart TB
  subgraph PKG["src/quant_research/  (the importable package)"]
    subgraph COMMON["common/  (shared tools, usable from any script)"]
      ca["corporate_actions.py<br/>split and bonus helpers"]
      tr["trial_registry.py<br/>log_trial, count_trials"]
      pre["preprocessing.py<br/>one script, four stages in order:<br/>load raw files, flag bad data, adjust for corporate actions, select universe<br/>(only ingest stubs exist so far)"]
    end
    subgraph MINI["mini_projects/  (rungs: small finance-as-code exercises)"]
      bp["bond_pricing/bond.py<br/>rung 1"]
      lob["limit_order_book/order_book.py<br/>rung 2"]
    end
    subgraph PROJ["projects/  (flagship research)"]
      subgraph ISP["india_equity_signals/"]
        study["signal_study.py<br/>class SignalStudy"]
        main["signal_study_main.py<br/>thin wrapper"]
        dl["download_bhavcopy.py"]
        hyp["hypothesis_log.md"]
      end
    end
  end

  TESTS["tests/<br/>judge the package, fake data only"]
  DATA["data/  (gitignored)<br/>raw/bhavcopy zips, processed/"]
  DOCS["docs/specs/*.md<br/>specs the tests were written from"]
  CI[".github/workflows/ci.yml<br/>ruff and pytest on every push"]

  main -- "creates and runs" --> study
  study -- "calls" --> pre
  dl -- "writes raw zips" --> DATA
  DATA -- "reads" --> study
  study -- "writes Parquet" --> DATA
  TESTS -- "checks" --> COMMON
  TESTS -- "checks" --> MINI
  DOCS -. "tests were written from" .-> TESTS
  CI -- "runs" --> TESTS
```

**How to read it**

| Symbol | Meaning |
|---|---|
| Box with a title in `( )` | A folder. Boxes inside it are files or sub-folders. |
| Solid arrow `A -- word --> B` | A really does that to B: calls its code, reads or writes its files, runs it. The word on the arrow says which. |
| Dashed arrow `A -.-> B` | A softer link: A is a source of ideas for B, not a code dependency. Here, the specs inspired the tests. |
| Arrow direction | Points from the one doing the action to the one it acts on. |
| No arrow between two boxes | They don't depend on each other. `corporate_actions.py` and `trial_registry.py` have no arrows from code yet, because nothing in `src/` calls them. Only the tests do. |

## What happens when you run the main script

```mermaid
flowchart LR
  m["signal_study_main.py"] --> s["SignalStudy()<br/>__post_init__ checks paths,<br/>loads manifest.csv"]
  s --> r["run()"] --> i["load_raw_prices()"]
  i --> a["read_zip"] --> b["parse_old or parse_udiff"] --> c["check_file_date"] --> d["filter_series"] --> e["stack into prices_raw"]
```

In this second diagram an arrow means "then": the next thing happens after the previous one finishes.

## Where things go

| Place | What goes there |
|---|---|
| `src/quant_research/common/` | Reusable tools any script can import. Tested. `preprocessing.py` holds all four data stages. |
| `src/quant_research/mini_projects/<name>/` | One folder per rung or small exercise. |
| `src/quant_research/projects/<name>/` | One folder per flagship project: its class, its main script, its downloader and its hypothesis log. |
| `tests/` | One test file per module. Uses small fake data, so CI needs no raw files. |
| `data/` | Raw and processed data files. Not code, not in git. |
| `docs/specs/` | The written spec for each piece, written before the code. |

Rule of thumb: if another project could reuse it, it goes in `common/`. If only this study needs it, it goes in the project folder.

## Run it

```
pip install -e ".[dev]"
python src/quant_research/projects/india_equity_signals/signal_study_main.py
pytest -q
```

## Not in git

`data/`, `docs/*.pdf`, `papers/**/*.pdf` and `notes/todo*.md` are gitignored, so CI never sees them.
