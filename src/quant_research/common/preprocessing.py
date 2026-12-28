"""Data preprocessing, one script, four stages in order: load raw files, flag bad data, adjust for
corporate actions, select the monthly universe.

Stages: ingest (read_zip to compare_formats), quality flags (run_quality_suite), corporate-action
adjustment (adjusted_close, adjusted_returns) and the monthly universe (build_universe).
Survivorship diagnostics (survivorship_gap and friends) sit at the end and compare the
point-in-time universe with a survivor-only one.
tests/test_data_*.py and tests/test_survivorship.py judge the bodies.
"""
from datetime import date

import numpy as np
import pandas as pd

COMMON = ["date", "isin", "symbol", "series", "open", "high", "low", "close",
          "prev_close", "volume", "traded_value"]

# A name counts as alive at the end of the data if it traded within this many market days.
# Same judgement choice as the universe's "traded in the last 10 days" rule.
ALIVE_WITHIN_DAYS = 10

# An ISIN link whose close ratio is within this of 1 is a pure ISIN change. Same size as the
# one-day jump threshold: a move this big in one day is not an ordinary move.
LINK_TOLERANCE = 0.25

GAP_COLUMNS = ["month_end", "n_pit", "n_survivor", "n_missing", "n_replacements",
               "pct_missing", "tv_pit", "tv_missing", "pct_tv_missing"]


def read_zip(path) -> pd.DataFrame:
    """Read the single csv inside one raw zip into a DataFrame, untouched."""
    # index_col=False stops pandas shifting columns when rows end with a trailing comma
    return pd.read_csv(path, compression="zip", index_col=False, dtype={"ISIN": str})


def _parse_old_dates(s: pd.Series) -> pd.Series:
    """Parse 02-JAN-2012 and 13-Jul-20 style dates (month names are case-insensitive)."""
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    short = out.isna()
    if short.any():
        out[short] = pd.to_datetime(s[short], format="%d-%b-%y", errors="coerce")
    if out.isna().any():
        raise ValueError(f"unparseable dates: {s[out.isna()].unique()[:5].tolist()}")
    return out


def _tidy(out: pd.DataFrame) -> pd.DataFrame:
    out["isin"] = out["isin"].astype(str).str.strip()
    out["symbol"] = out["symbol"].astype(str).str.strip()
    out["series"] = out["series"].astype(str).str.strip()
    return out[COMMON + ["n_trades"]].reset_index(drop=True)


def parse_old(df: pd.DataFrame) -> pd.DataFrame:
    """Old format (2012 to 2023-12-29) to the COMMON columns, in that order.

    TIMESTAMP is like 02-JAN-2012, and some files use a two-digit year (13-Jul-20).
    """
    out = pd.DataFrame({
        "date": _parse_old_dates(df["TIMESTAMP"]),
        "isin": df["ISIN"],
        "symbol": df["SYMBOL"],
        "series": df["SERIES"],
        "open": df["OPEN"],
        "high": df["HIGH"],
        "low": df["LOW"],
        "close": df["CLOSE"],
        "prev_close": df["PREVCLOSE"],
        "volume": df["TOTTRDQTY"],
        "traded_value": df["TOTTRDVAL"],
        "n_trades": df["TOTALTRADES"] if "TOTALTRADES" in df else float("nan"),
    })
    return _tidy(out)


def parse_udiff(df: pd.DataFrame) -> pd.DataFrame:
    """UDiFF format (2024-01-01 onward) to the same COMMON columns."""
    out = pd.DataFrame({
        "date": pd.to_datetime(df["TradDt"].astype(str).str.strip(), format="%Y-%m-%d"),
        "isin": df["ISIN"],
        "symbol": df["TckrSymb"],
        "series": df["SctySrs"],
        "open": df["OpnPric"],
        "high": df["HghPric"],
        "low": df["LwPric"],
        "close": df["ClsPric"],
        "prev_close": df["PrvsClsgPric"],
        "volume": df["TtlTradgVol"],
        "traded_value": df["TtlTrfVal"],
        "n_trades": df["TtlNbOfTxsExctd"] if "TtlNbOfTxsExctd" in df else float("nan"),
    })
    return _tidy(out)


def check_file_date(parsed: pd.DataFrame, expected: date) -> None:
    """Raise ValueError unless every date inside the file equals the filename date."""
    bad = parsed.loc[parsed["date"] != pd.Timestamp(expected), "date"].unique()
    if len(bad):
        raise ValueError(f"file for {expected} contains other dates: {list(bad[:5])}")


def filter_series(df: pd.DataFrame, keep=("EQ", "BE")) -> pd.DataFrame:
    """Keep only the listed series. If an isin has two rows on a date, keep EQ."""
    out = df[df["series"].isin(keep)].copy()
    # EQ sorts first among the kept series, so the first row per (date, isin) is EQ when present
    out["_rank"] = (out["series"] != "EQ").astype(int)
    out = (out.sort_values(["date", "isin", "_rank"], kind="stable")
              .drop_duplicates(["date", "isin"], keep="first")
              .drop(columns="_rank"))
    return out.reset_index(drop=True)


KEY_COLUMNS = ["open", "high", "low", "close", "prev_close", "volume", "traded_value"]


def compare_formats(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Rows where the two formats disagree on the key columns, matched on date and isin."""
    m = old.merge(new, on=["date", "isin", "series"], suffixes=("_old", "_new"))
    differs = pd.Series(False, index=m.index)
    for c in KEY_COLUMNS:
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        differs |= ~(((a - b).abs() <= 1e-6) | (a.isna() & b.isna()))
    return m[differs].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Stage 2: quality flags. These only report, they never change the panel.
# ---------------------------------------------------------------------------------------------

STALE_MIN_RUN = 5       # same close on this many consecutive rows counts as stale
JUMP_THRESHOLD = 0.25   # one-day move in CLOSE beyond this (up or down) is flagged


def _one_row_per_day(panel: pd.DataFrame) -> pd.DataFrame:
    return (panel.drop_duplicates(["isin", "date"], keep="first")
                 .sort_values(["isin", "date"], kind="stable"))


def flag_duplicates(panel: pd.DataFrame) -> pd.DataFrame:
    """Every (isin, date) that appears more than once, with the number of rows."""
    counts = panel.groupby(["isin", "date"]).size().rename("n_rows").reset_index()
    return counts[counts["n_rows"] > 1].reset_index(drop=True)


def flag_stale(panel: pd.DataFrame, min_run: int = STALE_MIN_RUN) -> pd.DataFrame:
    """Runs of at least min_run consecutive rows with an identical close, per isin."""
    p = _one_row_per_day(panel)
    new_run = (p["close"] != p["close"].shift()) | (p["isin"] != p["isin"].shift())
    p = p.assign(_run=new_run.cumsum())
    runs = (p.groupby("_run")
              .agg(isin=("isin", "first"), start=("date", "min"), end=("date", "max"),
                   days=("date", "size"), close=("close", "first"))
              .reset_index(drop=True))
    return runs[runs["days"] >= min_run].reset_index(drop=True)


def flag_jumps(panel: pd.DataFrame, threshold: float = JUMP_THRESHOLD) -> pd.DataFrame:
    """One-day moves in CLOSE (against the previous row of the same isin) beyond threshold.

    Uses CLOSE, not PREVCLOSE: PREVCLOSE is not adjusted for splits, so a split shows up here.
    """
    p = _one_row_per_day(panel)
    g = p.groupby("isin")
    p = p.assign(prev_row_close=g["close"].shift(), prev_row_volume=g["volume"].shift())
    p["ret"] = p["close"] / p["prev_row_close"] - 1.0
    p["volume_ratio"] = p["volume"] / p["prev_row_volume"]
    out = p[p["ret"].abs() > threshold]
    return out[["isin", "date", "prev_row_close", "close", "ret", "volume_ratio"]].reset_index(drop=True)


def run_quality_suite(panel: pd.DataFrame) -> dict:
    """Run all checks on a copy. Returns {'duplicates', 'stale', 'jumps'} frames, empty if clean."""
    panel = panel.copy()
    return {"duplicates": flag_duplicates(panel),
            "stale": flag_stale(panel),
            "jumps": flag_jumps(panel)}


def detect_actions(panel: pd.DataFrame, threshold: float = JUMP_THRESHOLD,
                   min_volume_ratio: float = 1.3) -> pd.DataFrame:
    """Candidate splits and bonuses from CLOSE drops, for review before they are used.

    Returns isin, ex_date, factor (close / previous close, the multiplier for earlier history)
    and likely, which is True when volume also rose by min_volume_ratio. Only drops are
    candidates. Review `likely == False` rows by hand: a crash with no volume jump is usually
    a real loss, not a split. Reverse splits (large rises) are listed by flag_jumps only.
    """
    j = flag_jumps(panel, threshold)
    j = j[j["ret"] < 0]
    return pd.DataFrame({
        "isin": j["isin"], "ex_date": j["date"], "factor": j["close"] / j["prev_row_close"],
        "likely": j["volume_ratio"] >= min_volume_ratio,
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Stage 3: corporate-action adjustment. actions has columns isin, ex_date, factor, where factor
# multiplies every price strictly before ex_date (see common/corporate_actions.py).
# ---------------------------------------------------------------------------------------------

def adjusted_close(panel: pd.DataFrame, actions: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Close adjusted for the events whose ex_date is on or before as_of (default: all of them).

    Events after as_of are not applied, so nothing is adjusted with information from the future.
    """
    out = panel.sort_values(["isin", "date"], kind="stable").reset_index(drop=True)
    factor = np.ones(len(out))
    if as_of is not None:
        actions = actions[actions["ex_date"] <= pd.Timestamp(as_of)]
    # Work one isin at a time on its own rows only. A mask over the whole panel per event is
    # far too slow on the full 6 million rows.
    rows_of = out.groupby("isin").indices
    dates = out["date"].to_numpy()
    for isin, events in actions.groupby("isin"):
        rows = rows_of.get(isin)
        if rows is None:
            continue
        local = np.ones(len(rows))
        row_dates = dates[rows]
        for ex_date, f in events[["ex_date", "factor"]].itertuples(index=False):
            local[row_dates < np.datetime64(ex_date)] *= f
        factor[rows] = local
    out["close"] = out["close"] * factor
    return out


def adjusted_returns(panel: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Daily decimal return per isin from adjusted closes. First row of each isin is NaN."""
    adj = adjusted_close(panel, actions)
    adj["ret"] = adj.groupby("isin")["close"].pct_change()
    return adj[["date", "isin", "close", "ret"]].rename(columns={"close": "adj_close"})


# ---------------------------------------------------------------------------------------------
# Stage 4: monthly point-in-time universe.
# ---------------------------------------------------------------------------------------------

def _universe(panel, top_n, min_price, min_history_days, liquidity_window_days,
              recent_trade_days, only_isins=None) -> pd.DataFrame:
    p = panel.drop_duplicates(["date", "isin"])
    close = p.pivot(index="date", columns="isin", values="close").sort_index()
    value = p.pivot(index="date", columns="isin", values="traded_value").reindex(close.index)

    traded = close.notna()
    history = traded.cumsum()
    # Absent days count as zero traded value, so gaps lower the average.
    liquidity = value.fillna(0.0).rolling(liquidity_window_days, min_periods=1).sum() / liquidity_window_days
    # Traded at least once in the last recent_trade_days market days.
    recent = traded.astype(int).rolling(recent_trade_days, min_periods=1).sum() > 0

    dates = pd.Series(close.index, index=close.index)
    month_ends = dates.groupby(dates.dt.to_period("M")).max()

    rows = []
    for month_end in month_ends:
        ok = (traded.loc[month_end]
              & (close.loc[month_end] >= min_price)
              & (history.loc[month_end] >= min_history_days)
              & recent.loc[month_end])
        if only_isins is not None:
            ok &= close.columns.isin(only_isins)
        liq = liquidity.loc[month_end][ok].sort_index()
        top = liq.sort_values(ascending=False, kind="stable").head(top_n)
        rows.extend((month_end, isin, v) for isin, v in top.items())
    return pd.DataFrame(rows, columns=["month_end", "isin", "avg_traded_value"])


def build_universe(panel: pd.DataFrame, top_n: int = 250, min_price: float = 10.0,
                   min_history_days: int = 252, liquidity_window_days: int = 126,
                   recent_trade_days: int = 10) -> pd.DataFrame:
    """Eligible names at each month-end (last trading date of each calendar month), one row each.

    Uses data up to and including the month-end only. Eligible means: priced on the month-end,
    close >= min_price, at least min_history_days of history, traded within the last
    recent_trade_days market days. Eligible names are then ranked by average traded value over
    the last liquidity_window_days market days and the top_n are kept. Names that later delist
    stay in for the months they qualified.
    """
    return _universe(panel, top_n, min_price, min_history_days, liquidity_window_days,
                     recent_trade_days)


def alive_isins(panel: pd.DataFrame, within_days: int = ALIVE_WITHIN_DAYS) -> set:
    """ISINs that traded in the last within_days market days of the panel.

    within_days=1 means "traded on the panel's last date". A live stock can miss a single day
    (common in series BE), so the default is the spec's 10 days. If the panel has fewer market
    days than within_days, every name in it counts as alive.
    """
    if within_days < 1:
        raise ValueError("within_days must be at least 1")
    market_days = panel["date"].drop_duplicates().sort_values()
    cutoff = market_days.iloc[max(len(market_days) - within_days, 0)]
    return set(panel.loc[panel["date"] >= cutoff, "isin"])


def survivor_only_universe(panel: pd.DataFrame, *, alive_within_days: int = ALIVE_WITHIN_DAYS,
                           **rules) -> pd.DataFrame:
    """Same rules, but only names still alive at the end of the data. Shows the bias.

    Alive means traded within the last alive_within_days market days (see alive_isins).
    """
    alive = alive_isins(panel, alive_within_days)
    defaults = {"top_n": 250, "min_price": 10.0, "min_history_days": 252,
                "liquidity_window_days": 126, "recent_trade_days": 10}
    defaults.update(rules)
    return _universe(panel, only_isins=alive, **defaults)


# ---------------------------------------------------------------------------------------------
# Survivorship diagnostics: how different is the survivor-only universe from the point-in-time one.
# ---------------------------------------------------------------------------------------------

def survivorship_gap(pit: pd.DataFrame, survivor: pd.DataFrame) -> pd.DataFrame:
    """Compare two universes month by month. One row per month-end of the point-in-time universe.

    pit and survivor come from build_universe and survivor_only_universe (columns month_end,
    isin, avg_traded_value). Traded value is the point-in-time universe's average daily traded
    value in rupees. Columns: n_pit, n_survivor, n_missing (in pit, not in survivor),
    n_replacements (in survivor, not in pit: next-ranked names pulled in), pct_missing,
    tv_pit, tv_missing, pct_tv_missing. Percentages run 0 to 100.
    """
    survivor_keys = pd.MultiIndex.from_frame(survivor[["month_end", "isin"]])
    work = pit[["month_end", "isin", "avg_traded_value"]].copy()
    work["missing"] = ~pd.MultiIndex.from_frame(work[["month_end", "isin"]]).isin(survivor_keys)
    work["tv_missing"] = work["avg_traded_value"].where(work["missing"], 0.0)
    gap = work.groupby("month_end").agg(
        n_pit=("isin", "size"), n_missing=("missing", "sum"),
        tv_pit=("avg_traded_value", "sum"), tv_missing=("tv_missing", "sum"))
    gap["n_missing"] = gap["n_missing"].astype(int)
    gap["n_survivor"] = survivor.groupby("month_end").size().reindex(gap.index).fillna(0).astype(int)
    gap["n_replacements"] = gap["n_survivor"] - (gap["n_pit"] - gap["n_missing"])
    gap["pct_missing"] = 100.0 * gap["n_missing"] / gap["n_pit"]
    gap["pct_tv_missing"] = 100.0 * gap["tv_missing"] / gap["tv_pit"].replace(0.0, np.nan)
    return gap.reset_index()[GAP_COLUMNS]


def vanished_names(panel: pd.DataFrame, universe: pd.DataFrame,
                   alive_within_days: int = ALIVE_WITHIN_DAYS) -> pd.DataFrame:
    """One row per ISIN that was ever in the universe: first and last trading date, vanished flag.

    Dates are the first and last day the name appears anywhere in the panel. Vanished means not
    alive at the end of the data (see alive_isins). It does not say why: a merger, an ISIN
    change, a move to another series and a real delisting all look the same here.
    """
    ever = universe["isin"].unique()
    span = (panel[panel["isin"].isin(ever)].groupby("isin")["date"]
            .agg(first_date="min", last_date="max"))
    span["vanished"] = ~span.index.isin(list(alive_isins(panel, alive_within_days)))
    return span.reset_index()


def survivorship_summary(gap: pd.DataFrame, vanished: pd.DataFrame) -> dict:
    """The headline numbers for the note: how big the gap is and how many names vanished."""
    n_names = len(vanished)
    n_vanished = int(vanished["vanished"].sum())
    return {
        "mean_pct_missing": float(gap["pct_missing"].mean()),
        "max_pct_missing": float(gap["pct_missing"].max()),
        "mean_pct_tv_missing": float(gap["pct_tv_missing"].mean()),
        "max_pct_tv_missing": float(gap["pct_tv_missing"].max()),
        "n_names": n_names,
        "n_vanished": n_vanished,
        "pct_vanished": 100.0 * n_vanished / n_names if n_names else float("nan"),
    }


def survivorship_sensitivity(panel: pd.DataFrame, pit: pd.DataFrame,
                             windows=(1, ALIVE_WITHIN_DAYS, 20), **rules) -> pd.DataFrame:
    """Repeat the survivorship comparison for several definitions of "alive".

    One row per window in days (1 = traded on the last date only). pit must have been built with
    the same rules. Shows how much the estimate depends on that judgement choice.
    """
    rows = []
    for window in windows:
        survivor = survivor_only_universe(panel, alive_within_days=window, **rules)
        gap = survivorship_gap(pit, survivor)
        vanished = vanished_names(panel, pit, alive_within_days=window)
        rows.append({"alive_within_days": window, **survivorship_summary(gap, vanished)})
    return pd.DataFrame(rows)


def link_isin_changes(panel: pd.DataFrame, vanished: pd.DataFrame,
                      max_gap_days: int = 10, max_overlap_days: int = 5) -> pd.DataFrame:
    """Match each vanished ISIN to a new ISIN with the same symbol that starts trading near its end.

    gap_market_days is the new first date minus the old last date, in market days (negative
    means the two overlapped). If several ISINs match, the nearest wins. close_ratio is the new
    first close over the old last close: near 1 for a pure ISIN change, near the split factor if
    a split came with it. Symbol reuse by an unrelated company is possible but rare inside this
    window.
    """
    days = panel["date"].drop_duplicates().sort_values()
    position = pd.Series(np.arange(len(days)), index=days.to_numpy())
    gone = vanished.loc[vanished["vanished"], ["isin", "last_date"]]
    last = (gone.merge(panel[["isin", "date", "symbol", "close"]],
                       left_on=["isin", "last_date"], right_on=["isin", "date"])
            .drop(columns="date")
            .rename(columns={"isin": "old_isin", "close": "old_close"})
            .drop_duplicates("old_isin"))
    first = (panel.loc[panel.groupby("isin")["date"].idxmin(), ["isin", "date", "symbol", "close"]]
             .rename(columns={"isin": "new_isin", "date": "new_first_date", "close": "new_close"}))
    pairs = last.merge(first, on="symbol")
    pairs = pairs[pairs["old_isin"] != pairs["new_isin"]].copy()
    pairs["gap_market_days"] = (position[pairs["new_first_date"]].to_numpy()
                                - position[pairs["last_date"]].to_numpy())
    pairs = pairs[pairs["gap_market_days"].between(-max_overlap_days, max_gap_days)].copy()
    pairs["close_ratio"] = pairs["new_close"] / pairs["old_close"]
    pairs["distance"] = pairs["gap_market_days"].abs()
    pairs = pairs.sort_values(["old_isin", "distance", "new_isin"]).drop_duplicates("old_isin")
    return pairs[["old_isin", "symbol", "last_date", "new_isin", "new_first_date",
                  "gap_market_days", "close_ratio"]].reset_index(drop=True)


def classify_vanished(vanished: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Add new_isin and exit_type to the vanished table: alive, isin_change or no_link.

    no_link is not the same as a delisting: mergers and moves to other series land here too.
    """
    out = (vanished.merge(links[["old_isin", "new_isin"]], left_on="isin", right_on="old_isin",
                          how="left").drop(columns="old_isin"))
    out["exit_type"] = np.where(~out["vanished"], "alive",
                                np.where(out["new_isin"].notna(), "isin_change", "no_link"))
    return out


# ---------------------------------------------------------------------------------------------
# Company identity: follow a company across an ISIN change so its history stays in one piece.
# ---------------------------------------------------------------------------------------------

def classify_links(links: pd.DataFrame, tolerance: float = LINK_TOLERANCE) -> pd.DataFrame:
    """Add link_type and factor to the output of link_isin_changes, by close_ratio.

    same: ratio within tolerance of 1, a pure ISIN change, factor 1.
    split: ratio below 1 - tolerance, a split or bonus that came with a new ISIN. factor is the
    ratio: multiply the old history by it so the return across the change is zero (the same
    approximation detect_actions makes).
    review: ratio above 1 + tolerance, a consolidation or a false link. factor is NaN and the
    link is not used to merge anything.
    """
    out = links.copy()
    ratio = out["close_ratio"].astype(float)
    out["link_type"] = np.select([ratio < 1.0 - tolerance, ratio > 1.0 + tolerance],
                                 ["split", "review"], default="same")
    out["factor"] = np.where(out["link_type"] == "same", 1.0,
                             np.where(out["link_type"] == "split", ratio, np.nan))
    return out


def _accepted_links(links: pd.DataFrame) -> pd.DataFrame:
    """Links used to merge ISINs: review links dropped, and one old ISIN per new ISIN (nearest)."""
    ok = links[links["link_type"] != "review"].copy()
    ok["distance"] = ok["gap_market_days"].abs()
    return ok.sort_values(["new_isin", "distance", "old_isin"]).drop_duplicates("new_isin")


def company_map(links: pd.DataFrame) -> pd.DataFrame:
    """Map each linked ISIN to a company_id: the first ISIN of its chain (A -> B -> C gives A).

    links is the output of classify_links. ISINs that take part in no accepted link are not in
    the result. A loop (A -> B -> A) ends and uses the smallest ISIN in the loop.
    """
    accepted = _accepted_links(links)
    parent = dict(zip(accepted["new_isin"], accepted["old_isin"]))

    def root(isin):
        seen = []
        while isin in parent and isin not in seen:
            seen.append(isin)
            isin = parent[isin]
        if isin in seen:
            return min(seen[seen.index(isin):])
        return isin

    members = sorted(set(parent) | set(parent.values()))
    return pd.DataFrame({"isin": members, "company_id": [root(i) for i in members]})


def apply_company_ids(panel: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Replace each linked ISIN by its company id, so a company has one history.

    The isin column then holds the company id and raw_isin keeps the original. On days when two
    ISINs of one company both traded, the row with the larger traded value is kept. The result
    has one row per company and day, sorted by isin and date.
    """
    mapping = company_map(links).set_index("isin")["company_id"]
    out = panel.assign(raw_isin=panel["isin"])
    mapped = out["raw_isin"].map(mapping)
    out["isin"] = mapped.where(mapped.notna(), out["raw_isin"])
    return (out.sort_values(["isin", "date", "traded_value", "raw_isin"], kind="stable",
                            na_position="first")
               .drop_duplicates(["isin", "date"], keep="last")
               .reset_index(drop=True))


def link_actions(links: pd.DataFrame) -> pd.DataFrame:
    """Adjustment events from split links: isin (company id), ex_date, factor.

    Same shape as the actions that adjusted_close takes. Only links that were used to merge
    ISINs give an event, and same and review links give none.
    """
    accepted = _accepted_links(links)
    splits = accepted[accepted["link_type"] == "split"]
    root = company_map(links).set_index("isin")["company_id"]
    return pd.DataFrame({
        "isin": splits["new_isin"].map(root),
        "ex_date": splits["new_first_date"],
        "factor": splits["factor"],
    }).reset_index(drop=True)


def to_company_ids(events: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Re-key adjustment events (isin, ex_date, factor) from a raw ISIN to its company id.

    The company panel is keyed on company id, and adjusted_close matches events by that key.
    Events on ISINs that took part in no accepted link are returned unchanged.
    """
    mapping = company_map(links).set_index("isin")["company_id"]
    out = events.copy()
    mapped = out["isin"].map(mapping)
    out["isin"] = mapped.where(mapped.notna(), out["isin"])
    return out


# Fund and ETF units have ISINs starting INF. They are not ordinary shares, so they stay out of
# the company panel (the raw panel keeps them).
FUND_PREFIXES = ("INF",)


def drop_funds(panel: pd.DataFrame, prefixes=FUND_PREFIXES) -> pd.DataFrame:
    """Rows whose ISIN does not start with one of the fund prefixes (default INF)."""
    return panel[~panel["isin"].str.startswith(tuple(prefixes))].reset_index(drop=True)
