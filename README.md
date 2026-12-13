# Quant Research

A portfolio of quantitative finance work. Small finance-as-code exercises build the
foundations, and one flagship study tests signals on Indian equities. Everything is
written spec first, then tests, then code, and runs under CI.

![ci](https://github.com/Amirrr3127/Quant-Research/actions/workflows/ci.yml/badge.svg)

## The flagship study: India equity signals

Do volatility-managed momentum, short-term reversal and low-risk signals earn a premium
in Indian large and mid caps, after removing market, size and sector exposure and after
trading costs? Is any premium stable across sub-periods?

- Data: NSE daily prices (bhavcopy), 2012 to 2026, adjusted for splits and bonus issues.
- Universe: the 250 most liquid stocks at each month-end, using only past data.
  Names that later delisted stay in, to limit survivorship bias.
- Every hypothesis is written down before any returns are looked at
  ([hypothesis log](src/quant_research/projects/india_equity_signals/hypothesis_log.md)).
- Every experiment is logged in a trial registry, so p-values can be corrected for the
  number of variants tried.

## Status

| Piece | Status |
|---|---|
| Rung 1: bond pricing, yield, duration, convexity | done |
| Rung 2: limit order book, corporate-action helpers | done |
| Project A: research design, trial registry, data spec | done |
| Project A: data preprocessing | in progress |
| Project A: signals, neutralisation, costs | planned |

## Layout

```
src/quant_research/
├── common/          shared tools: preprocessing, corporate actions, trial registry
├── mini_projects/   small exercises: bond_pricing, limit_order_book
└── projects/
    └── india_equity_signals/   the study: class, main script, downloader, hypothesis log
tests/               one test file per module, small fake data only
docs/specs/          the written spec for each piece
data/                raw and processed data (not in git)
```

Full diagrams and a reading guide: [docs/architecture.md](docs/architecture.md).

## How it is built

1. Write a spec: inputs, outputs, units, what would make it wrong.
2. Write the tests from the spec, including injected errors.
3. Write the code until the tests pass.
4. CI runs `ruff` and `pytest` on every push.

## Run it

```
pip install -e ".[dev]"
pytest -q
```

Raw data is not in the repo. To fetch the NSE files (about 300 MB):

```
python src/quant_research/projects/india_equity_signals/download_bhavcopy.py
```

Then run the study:

```
python src/quant_research/projects/india_equity_signals/signal_study_main.py
```

## Specs

[Rung 1: bonds](docs/specs/rung1_bonds.md) ·
[Rung 2: order book](docs/specs/rung2_order_book.md) ·
[Data layer](docs/specs/data_layer.md)

## Limits

Signals are price-based, with no point-in-time fundamentals. Returns are price-only,
with no dividends. Delisting returns are not available, so delistings use an explicit
assumption.
