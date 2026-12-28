"""India equity signals study: the class that holds config and data and runs each step.

run() is the table of contents: read it to see every step in order. Each step is a method below,
with a docstring that says what it reads, what it produces and where it stores the result.
The small tested tools live in quant_research.common.preprocessing. This class only orchestrates them.
"""
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from quant_research.common import preprocessing, trial_registry

ROOT = Path(__file__).resolve().parents[4]
FORMAT_FOLDER = {"old": "old", "udiff": "udiff"}
IN_SAMPLE = (date(2013, 1, 31), date(2024, 11, 29))
HOLDOUT_START = date(2024, 12, 1)  # nothing from here on is used until the final test


@dataclass
class SignalStudy:
    raw_dir: Path = ROOT / "data" / "raw" / "bhavcopy"
    processed_dir: Path = ROOT / "data" / "processed"
    figure_dir: Path = ROOT / "docs" / "figures"
    keep_series: tuple = ("EQ", "BE")
    start: date = date(2012, 1, 2)
    end: date = date(2026, 12, 4)
    verbose: bool = True
    progress_every: int = 100  # print a progress line every this many files

    manifest: pd.DataFrame = field(init=False, repr=False)
    prices_raw: pd.DataFrame = field(init=False, repr=False, default=None)
    quality: dict = field(init=False, repr=False, default=None)
    actions: pd.DataFrame = field(init=False, repr=False, default=None)
    returns: pd.DataFrame = field(init=False, repr=False, default=None)
    universe: pd.DataFrame = field(init=False, repr=False, default=None)
    survivorship: dict = field(init=False, repr=False, default=None)
    isin_links: dict = field(init=False, repr=False, default=None)
    company_links: pd.DataFrame = field(init=False, repr=False, default=None)
    company_panel: pd.DataFrame = field(init=False, repr=False, default=None)
    company_actions: pd.DataFrame = field(init=False, repr=False, default=None)
    done: list = field(init=False, default_factory=list)

    def __post_init__(self):
        self.raw_dir = Path(self.raw_dir)
        self.processed_dir = Path(self.processed_dir)
        self.figure_dir = Path(self.figure_dir)
        if not self.raw_dir.is_dir():
            raise FileNotFoundError(f"raw data folder not found: {self.raw_dir}")
        if self.start > self.end:
            raise ValueError("start must not be after end")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        m = pd.read_csv(self.raw_dir / "manifest.csv", parse_dates=["date"])
        m = m[m["status"] == "ok"]
        m = m[(m["date"] >= pd.Timestamp(self.start)) & (m["date"] <= pd.Timestamp(self.end))]
        self.manifest = m.sort_values("date").reset_index(drop=True)
        if self.manifest.empty:
            raise ValueError("no files in the manifest for this window")

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    def _path(self, name: str) -> Path:
        return self.processed_dir / f"{name}.parquet"

    def _need_company_panel(self) -> pd.DataFrame:
        """The company panel, built from prices_raw first if it does not exist yet."""
        if self.company_panel is None:
            self.link_companies()
        return self.company_panel

    def load_raw_prices(self, refresh: bool = False) -> pd.DataFrame:
        """Read every raw NSE file into one tidy table of ordinary shares (series EQ and BE).

        Reads the zips listed in the manifest, in either file format. Checks that the date inside
        each file matches its filename. Stores the result in self.prices_raw: one row per stock
        per day with the columns date, isin, symbol, series, open, high, low, close, prev_close,
        volume, traded_value, n_trades.

        Parsing about 3,700 zips takes roughly 15 minutes, so the result is saved to
        data/processed/prices_raw.parquet and read back from there next time. The raw zips are
        never touched. The saved file is reused only if it covers exactly the manifest's dates;
        pass refresh=True to rebuild it.
        """
        path = self._path("prices_raw")
        if path.exists() and not refresh:
            cached = pd.read_parquet(path)
            if set(cached["date"].unique()) <= set(self.manifest["date"]) \
                    and cached["date"].min() == self.manifest["date"].min() \
                    and cached["date"].max() == self.manifest["date"].max():
                self.prices_raw = cached
                self.company_panel = None  # built from the old prices, so it is stale now
                self._log(f"load_raw_prices: read {len(cached):,} rows from {path.name}")
                self.done.append("load_raw_prices (from parquet)")
                return self.prices_raw

        parsers = {"old": preprocessing.parse_old, "udiff": preprocessing.parse_udiff}
        frames = []
        n_files = len(self.manifest)
        started = time.time()
        self._log(f"load_raw_prices: parsing {n_files:,} zips (no saved file found or refresh requested)")
        for i, row in enumerate(self.manifest.itertuples(), start=1):
            file = self.raw_dir / FORMAT_FOLDER[row.format] / row.file
            parsed = parsers[row.format](preprocessing.read_zip(file))
            preprocessing.check_file_date(parsed, row.date.date())
            frames.append(preprocessing.filter_series(parsed, self.keep_series))
            if i % self.progress_every == 0 or i == n_files:
                elapsed = time.time() - started
                eta = elapsed / i * (n_files - i)
                self._log(f"  file {i:,}/{n_files:,} ({row.date.date()}), "
                          f"{elapsed / 60:.1f} min elapsed, about {eta / 60:.1f} min left")
        self._log("load_raw_prices: joining and writing parquet")
        self.prices_raw = (pd.concat(frames, ignore_index=True)
                             .sort_values(["isin", "date"]).reset_index(drop=True))
        self.prices_raw.to_parquet(path, index=False)
        self.company_panel = None
        self.done.append("load_raw_prices")
        self._log(f"load_raw_prices: done, {len(self.prices_raw):,} rows")
        return self.prices_raw

    def flag_quality(self) -> dict:
        """Run the duplicate, stale-price and jump checks on prices_raw.

        Stores the flag tables in self.quality and in data/processed/quality_<name>.parquet.
        Reports only; the panel is not changed.
        """
        self._log("flag_quality: running duplicate, stale and jump checks")
        self.quality = preprocessing.run_quality_suite(self.prices_raw)
        for name, frame in self.quality.items():
            frame.to_parquet(self._path(f"quality_{name}"), index=False)
        self.done.append("flag_quality")
        self._log(f"flag_quality: done {({k: len(v) for k, v in self.quality.items()})}")
        return self.quality

    def adjust_prices(self) -> pd.DataFrame:
        """Adjust for splits and bonuses, then compute daily returns from adjusted closes.

        Works on the company panel (built by link_companies, which this calls if needed), so the
        isin column of self.returns is the company id. There is no corporate-actions file yet, so
        two kinds of events are used: splits and bonuses guessed from large CLOSE drops that
        come with a volume jump (detect_actions on the raw ISIN panel, likely rows only, re-keyed
        to company ids), and splits that came with an ISIN change (company_actions, from the
        close ratio of the link). The raw detector cannot see the second kind, since neither
        ISIN has a jump of its own, so no split is adjusted twice. Candidates are saved to
        data/processed/actions.parquet for review. Stores returns in self.returns (date, isin,
        adj_close, ret) and data/processed/returns.parquet.
        """
        panel = self._need_company_panel()
        self._log("adjust_prices: detecting split and bonus candidates")
        candidates = preprocessing.detect_actions(preprocessing.drop_funds(self.prices_raw))
        detected = candidates[candidates["likely"]][["isin", "ex_date", "factor"]]
        detected = preprocessing.to_company_ids(detected, self.company_links)
        parts = [part for part in (detected, self.company_actions) if not part.empty]
        self.actions = (pd.concat(parts, ignore_index=True) if parts
                        else detected.iloc[0:0].reset_index(drop=True))
        candidates.to_parquet(self._path("actions"), index=False)
        self._log(f"adjust_prices: applying {len(self.actions):,} events "
                  f"({len(candidates):,} candidates saved for review)")
        self.returns = preprocessing.adjusted_returns(panel, self.actions)
        self.returns.to_parquet(self._path("returns"), index=False)
        self.done.append("adjust_prices")
        self._log("adjust_prices: done")
        return self.returns

    def select_universe(self, **rules) -> pd.DataFrame:
        """Pick the investable names at each month-end from past data only.

        Rules default to the spec: top 250 by 126-day average traded value, price at least Rs 10,
        252 days of history, traded in the last 10 days. Names that later delist stay in while
        they qualified. Works on the company panel, so a company keeps its history across an ISIN
        change and funds are excluded. The isin column of the result is the company id. Stores the
        result in self.universe and data/processed/universe.parquet.
        """
        self._log("select_universe: ranking names at each month-end")
        self.universe = preprocessing.build_universe(self._need_company_panel(), **rules)
        self.universe.to_parquet(self._path("universe"), index=False)
        self.done.append("select_universe")
        self._log(f"select_universe: done, {len(self.universe):,} rows over "
                  f"{self.universe['month_end'].nunique()} month-ends")
        return self.universe

    def survivorship_report(self, windows=(1, preprocessing.ALIVE_WITHIN_DAYS, 20),
                            **rules) -> dict:
        """Compare the point-in-time universe with a survivor-only one and save the result.

        Needs prices_raw, and works on the company panel (built if missing), so a company that
        only changed ISIN is not counted as vanished. Uses self.universe if select_universe()
        has run and no rules are passed, otherwise builds the point-in-time universe from the
        rules (defaults match the spec). "Alive" means traded within the last
        ALIVE_WITHIN_DAYS market days. Writes survivorship_gap.csv, survivorship_vanished.csv
        and survivorship_sensitivity.csv to processed_dir (the sensitivity file repeats the
        comparison for each window in windows), and survivorship_gap.png and
        survivorship_vanished.png to figure_dir. Stores the tables and the headline numbers in
        self.survivorship. Not a trial: nothing here is logged in the registry.
        """
        if self.prices_raw is None:
            raise RuntimeError("load_raw_prices() must run before survivorship_report()")
        from quant_research.projects.india_equity_signals import survivorship_plots

        self._log("survivorship_report: comparing point-in-time and survivor-only universes")
        panel = self._need_company_panel()
        if self.universe is not None and not rules:
            pit = self.universe
        else:
            pit = preprocessing.build_universe(panel, **rules)
        survivor = preprocessing.survivor_only_universe(panel, **rules)
        gap = preprocessing.survivorship_gap(pit, survivor)
        vanished = preprocessing.vanished_names(panel, pit)
        summary = preprocessing.survivorship_summary(gap, vanished)
        self._log("survivorship_report: repeating for other definitions of alive")
        sensitivity = preprocessing.survivorship_sensitivity(panel, pit, windows, **rules)

        gap.to_csv(self.processed_dir / "survivorship_gap.csv", index=False)
        vanished.to_csv(self.processed_dir / "survivorship_vanished.csv", index=False)
        sensitivity.to_csv(self.processed_dir / "survivorship_sensitivity.csv", index=False)
        survivorship_plots.plot_gap(gap, self.figure_dir / "survivorship_gap.png")
        survivorship_plots.plot_vanished(
            gap, vanished, self.figure_dir / "survivorship_vanished.png")

        self.survivorship = {"gap": gap, "vanished": vanished,
                             "sensitivity": sensitivity, "summary": summary}
        self.done.append("survivorship_report")
        self._log(f"survivorship_report: done {summary}")
        return self.survivorship

    def link_companies(self, max_gap_days: int = 10, max_overlap_days: int = 5) -> pd.DataFrame:
        """Follow each company across ISIN changes, so its history is not cut.

        Links every vanished ISIN to a new ISIN with the same symbol that starts next to its last
        trade, and classifies each link by close ratio (same, split or review). Stores the
        classified links in self.company_links and writes company_links.csv to processed_dir.
        Stores in self.company_panel a copy of prices_raw where isin holds the company id and
        raw_isin the original, and in self.company_actions the split events for adjusted_returns.
        Fund and ETF ISINs (INF) are left out of the company panel and are never linked.
        prices_raw itself is not changed. adjust_prices, select_universe and survivorship_report
        all work on the company panel.
        """
        if self.prices_raw is None:
            raise RuntimeError("load_raw_prices() must run before link_companies()")
        equities = preprocessing.drop_funds(self.prices_raw)
        everyone = pd.DataFrame({"isin": equities["isin"].unique()})
        vanished = preprocessing.vanished_names(equities, everyone)
        links = preprocessing.classify_links(preprocessing.link_isin_changes(
            equities, vanished, max_gap_days, max_overlap_days))
        self.company_links = links
        self.company_panel = preprocessing.apply_company_ids(equities, links)
        self.company_actions = preprocessing.link_actions(links)
        links.to_csv(self.processed_dir / "company_links.csv", index=False)
        self.done.append("link_companies")
        self._log(f"link_companies: {links['link_type'].value_counts().to_dict()}, "
                  f"{self.company_panel['isin'].nunique():,} companies from "
                  f"{self.company_panel['raw_isin'].nunique():,} ISINs (funds left out)")
        return self.company_links

    def isin_change_report(self, max_gap_days: int = 10, max_overlap_days: int = 5) -> dict:
        """Split the vanished names into ISIN changes and the rest. Needs survivorship_report().

        A vanished ISIN counts as an ISIN change if a different ISIN with the same symbol starts
        trading within max_overlap_days before to max_gap_days after its last trade (market
        days). Writes isin_links.csv, vanished_classified.csv and vanished_by_year.csv to
        processed_dir. "no_link" names are not all delistings: mergers and moves to other series
        cannot be told apart here. Not part of run() any more: link_companies merges the ISIN
        changes it finds, so what is vanished after survivorship_report is mostly not an ISIN
        change. Kept for looking at what the company panel left unmerged (review links).
        """
        if self.survivorship is None:
            raise RuntimeError("survivorship_report() must run before isin_change_report()")
        vanished = self.survivorship["vanished"]
        links = preprocessing.link_isin_changes(
            self.prices_raw, vanished, max_gap_days, max_overlap_days)
        classified = preprocessing.classify_vanished(vanished, links)
        gone = classified[classified["vanished"]]
        by_year = (gone.groupby([gone["last_date"].dt.year.rename("year"), "exit_type"])
                   .size().unstack(fill_value=0))
        links.to_csv(self.processed_dir / "isin_links.csv", index=False)
        classified.to_csv(self.processed_dir / "vanished_classified.csv", index=False)
        by_year.to_csv(self.processed_dir / "vanished_by_year.csv")
        self.isin_links = {"links": links, "classified": classified, "by_year": by_year}
        self.done.append("isin_change_report")
        self._log(f"isin_change_report: {len(links)} of {len(gone)} vanished names "
                  f"linked to a new ISIN")
        return self.isin_links

    def log_trial(self, signal: str, parameters: dict, result, *,
                  registry_path=trial_registry.DEFAULT_PATH) -> int:
        """Record one signal test in the trial registry and return its id.

        Call once per run, including runs that fail or get abandoned: every idea tried counts
        toward the multiple-testing correction. The data window is always IN_SAMPLE and cannot
        be passed in, so a trial can never be logged against the holdout.
        """
        trial_id = trial_registry.log_trial(
            signal, parameters, IN_SAMPLE, result, path=registry_path)
        self._log(f"log_trial: trial {trial_id} logged for {signal}")
        return trial_id

    def run(self) -> "SignalStudy":
        """Run the whole study in order. Each step reads the previous step's result."""
        # 1. Read the raw NSE files into one tidy table of ordinary shares.
        self.load_raw_prices()
        # 2. Flag bad data: stale prices, duplicate dates, extreme returns.
        self.flag_quality()
        # 3. Follow each company across ISIN changes and leave out funds: the company panel.
        self.link_companies()
        # 4. Adjust company prices for splits and bonus issues, then compute daily returns.
        self.adjust_prices()
        # 5. Pick the investable stocks at each month-end, using only past data.
        self.select_universe()
        # 6. Compare that universe with a survivor-only one: CSVs, figures and headline numbers.
        self.survivorship_report()
        # 7. (week 6) Build the signals, neutralise them, test them.
        return self
