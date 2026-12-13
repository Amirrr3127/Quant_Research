# Spec: Project A data layer, NSE daily prices to a clean panel and universe

Module: `src/quant_research/common/preprocessing.py` (ingest, quality, adjust, universe stages), orchestrated by `src/quant_research/projects/india_equity_signals/signal_study.py`
Tests: `tests/test_data_layer.py` (proposed)
Written before the code, as step 1 of the nine-step loop. Items marked [CONFIRM] are checked against the real files at the coverage check, before any returns are looked at.

## Purpose

Turn the raw NSE cash-market bhavcopy files into (1) a tidy daily panel, (2) a corporate-action adjusted return series and (3) a point-in-time investable universe for each month-end, including names that later delisted. Every later result in Project A rests on this layer, so each step is checked by tests that inject known errors.

## Inputs and outputs, with units

Inputs: raw zips in `data/raw/bhavcopy/`, never edited. Two formats:

| Format | Period | Key columns |
|---|---|---|
| Old (`old/`) | 2012 to mid-2024 | `SYMBOL, SERIES, OPEN, HIGH, LOW, CLOSE, LAST, PREVCLOSE, TOTTRDQTY, TOTTRDVAL, TIMESTAMP`, plus `TOTALTRADES, ISIN` in the 2012 files sampled |
| UDiFF (`udiff/`) | 2024 onward | `TradDt, ISIN, TckrSymb, SctySrs, OpnPric, HghPric, LwPric, ClsPric, LastPric, PrvsClsgPric, TtlTradgVol, TtlTrfVal, TtlNbOfTxsExctd` |

The exact hand-over date is somewhere in the first half of 2024. Where both formats exist for a date, prefer UDiFF and check that the two agree.

Outputs:

| Name | Meaning | Unit and convention |
|---|---|---|
| `prices_raw` | One row per date and security | Columns: `date, isin, symbol, series, open, high, low, close, prev_close, volume, traded_value, n_trades, source_format` |
| `prices_adj` | Adjusted close and daily return | Return is a decimal: 0.01 means 1% |
| `universe` | Eligible names at each month-end | One row per month-end and `isin` |

Units: prices and traded value in Indian rupees, volume in shares. Checked on one file: traded value divided by volume is close to the closing price (median ratio 0.997), so traded value is in rupees. Dates are trading dates with no time zone. Raw zips in `data/raw/` stay exactly as downloaded and are never converted. Each processed stage output is stored as Parquet in `data/processed/` (needs `pyarrow`), because about 6 million rows is slow to read back from CSV.

## Information set

- At the close of day t, what is known is every security's open, high, low, close and volume for day t and all earlier days. Nothing later.
- The universe at month-end t uses data up to and including t only (liquidity, price and history rules below).
- A price adjustment is applied only once its ex-date has passed. History is never adjusted using an event that is after the decision date.
- Signals are computed at the month-end close and traded at the next trading day's close (design choice in the hypothesis log).

## Assumptions

- A security that does not appear in a day's file did not trade that day.
- One row per security per day after filtering (see identifiers).
- The close price is the official NSE closing price for that day. No intraday data.
- NSE trades on weekdays except holidays. Special weekend or evening sessions exist and are not in the weekday download, so a few real trading days are missing. The next return then spans two sessions. A second pass over weekends can fill these in later.

## Method

1. **Ingest.** Parse each raw file by its format into the common columns. Check the date inside the file equals the date in the filename.
2. **Filter series.** Keep ordinary equity series `EQ` and `BE` only. Many other codes appear (for example `SM` and `ST`, `GS` and `GB`, `BZ`, and codes starting with `N`, `Y` and `Z`) and are dropped. Fix the final keep list from the coverage check. `BE` is kept because stocks move between `EQ` and `BE`, and dropping `BE` would make names vanish for weeks. If a security has two rows on a date, keep `EQ`.
3. **Identifier.** Key on `isin`, with `symbol` as an attribute, because symbols change and get reused. Some corporate actions in India assign a new ISIN, so link old and new identifiers explicitly and do not assume continuity [CONFIRM how often this occurs].
4. **Quality checks** (see tests): duplicate dates, stale prices, long gaps, extreme returns, missing days.
5. **Corporate actions.** Detect splits and bonus issues from large overnight jumps in `CLOSE` against `PREVCLOSE`, read together with volume. Checked on 2012 to early 2013: `PREVCLOSE` is not adjusted for splits (it matches the prior close), so an unadjusted split shows up directly as a large overnight return. Do not use `PREVCLOSE` to build returns, use the `CLOSE` series. Use any action files available. Build an adjustment factor per event, applied to history before the ex-date.
6. **Adjusted returns.** Daily return from adjusted closes. A split or bonus must leave total return unchanged.
7. **Universe.** At each month-end t, a security is eligible if all hold, using data up to t only:
   - average daily traded value over the past 6 months ranks in the top 250,
   - closing price is at least Rs 10,
   - at least 252 trading days of history,
   - it has traded within the last 10 trading days (a fixed judgement choice, not a standard), and it has a price on the month-end date itself, so it can be priced and traded then. Eligibility filters are applied first, then the top 250 are ranked among the eligible names.

## Treatment of delistings

Bhavcopy shows a security while it trades, so the last date it appears is its last trading date. It does not say why it left (merger, delisting, suspension). No delisting returns are available.

- A security stays in the universe while eligible, including in months before it later delists.
- After its last traded close, three treatments are compared and the spread reported: **drop** the position at the last close, **assume 0%** for the final period, and **assume a stress return** of [CONFIRM stress value, to be justified] for names that disappear while below the price threshold.
- The bias is bounded by reporting survivor-only against point-in-time results, and the spread across the three treatments.

## Edge cases

- **Stock splits and bonus issues:** a one-day price drop with a volume jump. Adjust history so total return is unchanged.
- **Dividends:** no adjustment in the price panel. Returns are price-only, and the final note states this as a limit.
- **Symbol change or ISIN change:** same company under a new key. The link table joins them, and the return across the change is continuous.
- **Gaps:** a name absent for many days. Return across the gap runs from the last close, and the name is not eligible until it has traded within the last 10 days.
- **Special sessions and missing days:** weekend sessions are not downloaded.
- **Relisting or IPO:** a first-day return has no prior close, so no return is computed for the first day.
- **Price below Rs 10 or illiquid names:** excluded from the universe, not from the panel.

## What would make it wrong

- **Wrong file date:** a file whose internal date differs from its name. Guard: compare the two for every file.
- **Missed corporate action:** an unadjusted split shows as a -50% return and creates a false reversal signal. Guard: the injected-split test and the extreme-return flag.
- **Stale price read as a real price:** a name with the same close for many days looks like zero volatility and a perfect low-risk stock. Guard: stale-price flag.
- **Survivorship:** using only names that exist today. Guard: the universe is built month by month from files of that date, and names that later vanish stay in.
- **Lookahead in the universe:** ranking by a window that includes later data. Guard: the truncation test.
- **Series filter dropping names that move between series:** names disappear for weeks. Guard: keep `EQ` and `BE`.
- **Symbol reuse:** two different companies sharing a symbol are treated as one. Guard: key on ISIN.
- **Two formats disagree on units or columns around the switch:** a jump in traded value at the hand-over date. Guard: compare both formats on overlapping dates.

## Tests this spec requires

- **Injected errors:** into a copy of the data, insert a missing split, a stale price (unchanged for many days) and a duplicated date. The quality suite must flag all three.
- **Synthetic corporate actions:** a synthetic split and bonus issue applied to a synthetic series leave total return unchanged. The helper is shared with rung 2 in `quant_research/common`.
- **Truncation:** cut the data at month-end t. Universe membership up to t does not change.
- **Universe bounds:** the universe never contains a name before its first trading date or after its last.
- **Format overlap:** where both formats exist for a date, the key columns agree.
- **File date:** the date inside each file equals the filename date.
- **Survivorship estimate:** report survivor-only against point-in-time results, or the bound under the delisting assumption.

## Limits (for the one-page note)

Price-based only: no point-in-time fundamentals. No delisting reasons or returns, so delistings use an explicit assumption. Raw bhavcopy as downloaded, with weekend special sessions missing. Prices only, no dividends unless added. Index membership history is not used: the universe comes from past-only liquidity and price rules.
