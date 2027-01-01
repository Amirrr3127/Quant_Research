"""India equity signals study: the class that holds config and data and runs each step.

run() is the table of contents: read it to see every step in order. Each step is a method below,
with a docstring that says what it reads, what it produces and where it stores the result.
The small tested tools live in quant_research.common.preprocessing. This class only orchestrates them.
"""
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.common import preprocessing, trial_registry
from quant_research.projects.india_equity_signals import evaluation, inference, neutralise
from quant_research.projects.india_equity_signals import signals as signal_features

ROOT = Path(__file__).resolve().parents[4]
FORMAT_FOLDER = {"old": "old", "udiff": "udiff"}
# The NSE Nifty 500 constituent list (niftyindices.com), the source of sectors.
SECTOR_FILE = ROOT / "data" / "raw" / "nifty500" / "ind_nifty500list.csv"
# Signals are computed up to this month-end (complete months only, see docs/specs/signals.md).
LAST_DECISION = date(2026, 11, 30)
# First and last in-sample decision dates. The last one is 2024-10-31, not 2024-11-29: the forward
# return of a 2024-11-29 decision runs to about 2025-01-02, inside the untouched final period.
# The 2024-11-29 decision is left out of both the in-sample and the holdout (an embargo month).
IN_SAMPLE = (date(2013, 1, 31), date(2024, 10, 31))
HOLDOUT_START = date(2024, 12, 1)  # nothing from here on is used until the final test


@dataclass
class SignalStudy:
    raw_dir: Path = ROOT / "data" / "raw" / "bhavcopy"
    processed_dir: Path = ROOT / "data" / "processed"
    figure_dir: Path = ROOT / "docs" / "figures"
    sector_file: Path = SECTOR_FILE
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
    signals: pd.DataFrame = field(init=False, repr=False, default=None)
    sector_coverage: dict = field(init=False, repr=False, default=None)
    evaluation: dict = field(init=False, repr=False, default=None)
    inference: dict = field(init=False, repr=False, default=None)
    portfolios: dict = field(init=False, repr=False, default=None)
    validation: dict = field(init=False, repr=False, default=None)
    done: list = field(init=False, default_factory=list)

    def __post_init__(self):
        self.raw_dir = Path(self.raw_dir)
        self.processed_dir = Path(self.processed_dir)
        self.figure_dir = Path(self.figure_dir)
        self.sector_file = Path(self.sector_file)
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

    def build_signals(self, **kwargs) -> pd.DataFrame:
        """Compute H1 to H5 for every name in the universe at each month-end, plus the forward return.

        Needs adjust_prices() and select_universe(). Uses the company panel's adjusted returns and
        the universe, and stops at LAST_DECISION. Stores the table in self.signals (month_end,
        isin, avg_traded_value, mom_12_1, rev_1m, vol_60d, beta_60d, ivol_60d, fwd_ret) and in
        data/processed/signals.parquet. Computing signals is not a trial; testing them is, and
        evaluate_signals logs those. kwargs go to signals.build_signal_frame.
        """
        if self.returns is None or self.universe is None:
            raise RuntimeError("adjust_prices() and select_universe() must run before build_signals()")
        self._log("build_signals: computing H1 to H5 and forward returns")
        self.signals = signal_features.build_signal_frame(
            self.returns, self.universe, last_decision=LAST_DECISION, **kwargs)
        self.signals.to_parquet(self._path("signals"), index=False)
        self.done.append("build_signals")
        self._log(f"build_signals: done, {len(self.signals):,} rows over "
                  f"{self.signals['month_end'].nunique()} month-ends")
        return self.signals

    def neutralise_signals(self, sector_file=None) -> pd.DataFrame:
        """Add sectors and neutralised signals (name_n) to self.signals.

        Each month, each signal is regressed on beta, log size (log of average traded value) and
        sector dummies, and the residual is kept; the beta signal skips beta. Sectors come from the
        Nifty 500 list and are a current snapshot, so names outside it (mostly names that later
        vanished) are Unclassified. Writes sector_coverage.csv and sector_coverage_by_year.csv to
        processed_dir.
        """
        if self.signals is None:
            raise RuntimeError("build_signals() must run before neutralise_signals()")
        path = Path(self.sector_file if sector_file is None else sector_file)
        if not path.exists():
            raise FileNotFoundError(f"sector file not found: {path}. Download the Nifty 500 "
                                    "constituent list (see docs/specs/signals.md).")
        company = neutralise.company_sectors(self._need_company_panel(),
                                             neutralise.load_sectors(path))
        coverage = neutralise.sector_coverage(self.universe, company)
        frame = self.signals.drop(columns=["sector"], errors="ignore").merge(
            company, on="isin", how="left")
        frame["sector"] = frame["sector"].fillna(neutralise.UNCLASSIFIED)
        self.signals = neutralise.neutralise_signals(frame)
        self.signals.to_parquet(self._path("signals"), index=False)
        self.sector_coverage = coverage
        pd.DataFrame([{k: v for k, v in coverage.items() if k != "by_year"}]).to_csv(
            self.processed_dir / "sector_coverage.csv", index=False)
        coverage["by_year"].rename("share_classified").rename_axis("year").to_csv(
            self.processed_dir / "sector_coverage_by_year.csv")
        self.done.append("neutralise_signals")
        self._log(f"neutralise_signals: done, {coverage['rows_classified']:.0%} of universe rows "
                  f"and {coverage['names_classified']:.0%} of names have a sector")
        return self.signals

    def evaluate_signals(self, registry_path=trial_registry.DEFAULT_PATH) -> dict:
        """Test every signal on the in-sample decisions and log each test in the trial registry.

        Needs neutralise_signals(). Per signal: the monthly rank IC raw and neutralised. H1's
        long-short decile portfolio gives the crash-month table and, with H6's volatility
        scaling, the Sharpe comparison; both use the raw H1 ranking. Only decision dates from
        IN_SAMPLE are used. Logs 11 trials: five signals raw, five neutralised and H6. Running
        this again logs them again, so run it deliberately, not as part of run(). Writes
        signal_ic_monthly.csv, signal_ic_summary.csv, h1_crash_months.csv and h6_vs_h1.csv.
        """
        if self.signals is None or "mom_12_1_n" not in self.signals.columns:
            raise RuntimeError("neutralise_signals() must run before evaluate_signals()")
        low, high = pd.Timestamp(IN_SAMPLE[0]), pd.Timestamp(IN_SAMPLE[1])
        frame = self.signals[(self.signals["month_end"] >= low)
                             & (self.signals["month_end"] <= high)]

        monthly, rows = [], []
        for name, sign in signal_features.ORIENTATION.items():
            raw = evaluation.monthly_rank_ic(frame, name)
            neutral = evaluation.monthly_rank_ic(frame, f"{name}_n", sign=sign)
            monthly.append(pd.DataFrame({"month_end": raw.index, "signal": name,
                                         "ic_raw": raw.to_numpy(),
                                         "ic_neutral": neutral.to_numpy()}))
            rows.append({
                "signal": name, "n_months": int(neutral.notna().sum()),
                "mean_ic_raw": raw.mean(), "mean_ic_neutral": neutral.mean(),
                "std_ic_neutral": neutral.std(),
                "hit_rate_neutral": float((neutral.dropna() > 0).mean()),
            })
            for kind, series in (("raw", raw), ("neutralised", neutral)):
                params = {"orientation": sign, "neutralised": kind == "neutralised",
                          "decisions": [str(IN_SAMPLE[0]), str(IN_SAMPLE[1])]}
                if kind == "neutralised":
                    params["exposures"] = list(neutralise.EXPOSURES[name]) + ["sector"]
                self.log_trial(name, params, {
                    "mean_rank_ic": float(series.mean()), "n_months": int(series.notna().sum()),
                }, registry_path=registry_path)
        ic_monthly = pd.concat(monthly, ignore_index=True)
        ic_summary = pd.DataFrame(rows)

        ls = evaluation.long_short_returns(frame, "mom_12_1")
        daily = evaluation.daily_long_short(self.returns, frame, "mom_12_1")
        weights = evaluation.vol_scaled_weights(daily, ls.index)
        h6 = (weights * ls).dropna()
        h6_table = pd.DataFrame([
            {"strategy": "H1", **evaluation.sharpe_with_se(ls),
             "mean_monthly": ls.mean(), "worst_month": ls.min()},
            {"strategy": "H6", **evaluation.sharpe_with_se(h6),
             "mean_monthly": h6.mean(), "worst_month": h6.min()},
        ])
        self.log_trial("mom_vs", {"scaling": "portfolio", "window": evaluation.H6_WINDOW,
                                  "target": evaluation.H6_TARGET, "cap": evaluation.H6_CAP},
                       {"sharpe_h1": h6_table.loc[0, "sharpe"],
                        "sharpe_h6": h6_table.loc[1, "sharpe"],
                        "worst_h1": h6_table.loc[0, "worst_month"],
                        "worst_h6": h6_table.loc[1, "worst_month"]},
                       registry_path=registry_path)

        isins = sorted(self.universe["isin"].unique())
        ret = (self.returns[self.returns["isin"].isin(isins)]
               .pivot(index="date", columns="isin", values="ret").sort_index())
        market = signal_features.market_returns(ret, self.universe)
        crash = evaluation.crash_months(
            ls, evaluation.monthly_market_returns(market), in_sample_end=high)

        ic_monthly.to_csv(self.processed_dir / "signal_ic_monthly.csv", index=False)
        ic_summary.to_csv(self.processed_dir / "signal_ic_summary.csv", index=False)
        crash.to_csv(self.processed_dir / "h1_crash_months.csv", index=False)
        h6_table.to_csv(self.processed_dir / "h6_vs_h1.csv", index=False)
        self.evaluation = {"ic_monthly": ic_monthly, "ic_summary": ic_summary,
                           "crash_months": crash, "h6_vs_h1": h6_table}
        self.done.append("evaluate_signals")
        self._log("evaluate_signals: done, 11 trials logged")
        return self.evaluation

    def _portfolio_months(self) -> tuple:
        """The monthly inputs of the portfolio simulation, with no trial logged.

        Returns the in-sample signal frame, and the MonthData lists for the equal-weight and the
        IC-weighted combinations. See build_portfolios for what each month needs.
        """
        if self.signals is None or "mom_12_1_n" not in self.signals.columns:
            raise RuntimeError("neutralise_signals() must run before the portfolio steps")
        from quant_research.projects.india_equity_signals import portfolio

        low, high = pd.Timestamp(IN_SAMPLE[0]), pd.Timestamp(IN_SAMPLE[1])
        frame = self.signals[(self.signals["month_end"] >= low)
                             & (self.signals["month_end"] <= high)].reset_index(drop=True)
        names = list(signal_features.ORIENTATION)
        scores = portfolio.signal_scores(frame)
        ic = pd.DataFrame({name: evaluation.monthly_rank_ic(frame, f"{name}_n", sign=sign)
                           for name, sign in signal_features.ORIENTATION.items()})
        mean_ic = portfolio.expanding_ic_mean(ic)
        equal = pd.Series(1.0 / len(names), index=names)
        frame["equal_score"] = portfolio.combine(scores, equal)
        scale = portfolio.ic_scale(evaluation.monthly_rank_ic(frame, "equal_score", sign=1))

        isins = sorted(self.universe["isin"].unique())
        daily = (self.returns[self.returns["isin"].isin(isins)]
                 .pivot(index="date", columns="isin", values="ret").sort_index())
        self._log("portfolio: building the monthly inputs")
        months_equal, months_ic = [], []
        for d in ic.index:
            if mean_ic.loc[d].isna().any() or pd.isna(scale.get(d)):
                continue
            g = frame[frame["month_end"] == d]
            sc = scores.loc[g.index]
            ok = (sc.notna().all(axis=1)
                  & g[["fwd_ret", "vol_60d", "beta_60d", "avg_traded_value"]].notna().all(axis=1)
                  & (g["vol_60d"] > 0) & g["sector"].notna())
            g, sc = g[ok], sc[ok]
            history = daily.loc[:d].iloc[-252:].reindex(columns=g["isin"])
            enough = (history.notna().sum() >= 200).to_numpy()
            g, sc, history = g[enough], sc[enough], history.loc[:, enough]
            if len(g) < 100:
                continue
            cov_daily, _ = portfolio.ledoit_wolf(history.fillna(0.0).to_numpy())
            sigma_monthly = g["vol_60d"].to_numpy() * np.sqrt(21.0)
            common = {
                "date": d, "names": pd.Index(g["isin"]), "cov": cov_daily * 21.0,
                "beta": g["beta_60d"].to_numpy(), "sector": g["sector"].to_numpy(),
                "sigma": g["vol_60d"].to_numpy(), "adv": g["avg_traded_value"].to_numpy(),
                "fwd": g["fwd_ret"].to_numpy(),
            }
            weights = portfolio.combination_weights(mean_ic.loc[d])
            for months, w in ((months_equal, equal), (months_ic, weights)):
                alpha = scale[d] * sigma_monthly * portfolio.combine(sc, w).to_numpy()
                months.append(portfolio.MonthData(alpha=alpha, **common))
        if not months_ic:
            raise ValueError("no in-sample month has enough data for the portfolio simulation")
        return frame, months_equal, months_ic

    def build_portfolios(self, registry_path=trial_registry.DEFAULT_PATH) -> dict:
        """Three portfolio variants on the neutralised signals, net of costs, three trials.

        A: equal-weight combination with the one-period optimiser (the benchmark).
        B: IC-weighted combination with the one-period optimiser.
        C: IC-weighted combination with the partial-adjustment trading rule.
        Spec: docs/specs/portfolio.md. Needs neutralise_signals() and uses only in-sample
        decisions. The simulation starts at the first decision with 24 months of known IC history.
        Each month needs at least 100 names with every score, a forward return, a volatility,
        a beta, a sector and 200 days of returns in the last 252. Alphas are
        ic_scale * monthly volatility * score. The covariance is Ledoit-Wolf on the last 252 days.
        Logs three trials (the cost grid and the checks are reported, not selected from). Writes
        portfolio_summary.csv, portfolio_cost_grid.csv, portfolio_monthly.csv and
        portfolio_weights.parquet to processed_dir. Needs cvxpy.
        """
        from quant_research.projects.india_equity_signals import portfolio

        _, months_equal, months_ic = self._portfolio_months()
        plans = {"A": ("equal", "optimiser", months_equal), "B": ("ic", "optimiser", months_ic),
                 "C": ("ic", "rule", months_ic)}
        results = {v: portfolio.run_backtest(months, method)
                   for v, (_, method, months) in plans.items()}
        limits = asdict(portfolio.Limits())

        rows, monthly, weights_long = [], [], []
        for variant, (combination, method, months) in plans.items():
            result = results[variant]
            table = result.table
            gross = evaluation.sharpe_with_se(table["gross"])
            net = evaluation.sharpe_with_se(table["net"])
            rows.append({
                "variant": variant, "combination": combination, "method": method,
                "gross_sharpe": gross["sharpe"], "gross_se": gross["se"],
                "net_sharpe": net["sharpe"], "net_se": net["se"],
                "mean_turnover": table["turnover"].mean(),
                "mean_cost_bps": table["cost"].mean() * 1e4, "n_months": len(table),
                "max_violation": table["max_violation"].max(),
                "status_counts": table["status"].value_counts().to_dict(),
            })
            monthly.append(table.reset_index().assign(variant=variant))
            for month, w in zip(months, result.weights):
                weights_long.append(pd.DataFrame({"variant": variant, "month_end": month.date,
                                                  "isin": w.index, "weight": w.to_numpy()}))
            self.log_trial(f"portfolio_{variant}", {
                "combination": combination, "method": method, "limits": limits,
                "spread_bps": portfolio.SPREAD_BPS, "impact": portfolio.IMPACT,
                "capital": portfolio.CAPITAL,
                "decisions": [str(IN_SAMPLE[0]), str(IN_SAMPLE[1])],
            }, {"net_sharpe": net["sharpe"], "gross_sharpe": gross["sharpe"],
                "n_months": len(table)}, registry_path=registry_path)

        summary = pd.DataFrame(rows)
        grid = pd.concat([portfolio.reprice(results[v], plans[v][2]).assign(variant=v)
                          for v in ("B", "C")], ignore_index=True)
        monthly = pd.concat(monthly, ignore_index=True)
        weights_long = pd.concat(weights_long, ignore_index=True)
        summary.to_csv(self.processed_dir / "portfolio_summary.csv", index=False)
        grid.to_csv(self.processed_dir / "portfolio_cost_grid.csv", index=False)
        monthly.to_csv(self.processed_dir / "portfolio_monthly.csv", index=False)
        weights_long.to_parquet(self._path("portfolio_weights"), index=False)
        self.portfolios = {"summary": summary, "cost_grid": grid, "monthly": monthly,
                           "weights": weights_long}
        self.done.append("build_portfolios")
        self._log("build_portfolios: done, 3 trials logged")
        return self.portfolios

    def load_portfolios(self) -> dict:
        """Read the monthly portfolio table that build_portfolios saved, without running it again.

        build_portfolios logs trials every time it runs, so a later session loads its saved
        result. Sets self.portfolios to a dict holding monthly only.
        """
        path = self.processed_dir / "portfolio_monthly.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: build_portfolios() has not been run")
        self.portfolios = {"monthly": pd.read_csv(path, parse_dates=["date"])}
        return self.portfolios

    def run_validation(self, registry_path=trial_registry.DEFAULT_PATH) -> dict:
        """The week 9 checks on the portfolio results (spec: docs/specs/validation.md).

        Needs neutralise_signals() and build_portfolios() or load_portfolios(). Runs two new
        sensitivity cells and logs them as trials before anything else is read: B with a 1%
        position cap and C with a trading rate of 0.25. Then, on the in-sample portfolio months:
        the walk-forward audit and fold report, the deflated Sharpe ratio (trial count from the
        registry), the probability of backtest overfitting over every trial with a return
        series, Sharpe differences, sub-period and regime reports, mean IC in each half of the
        sample, and the sensitivity cells beside their baselines. Nothing is adopted from the
        cells. Writes validation_*.csv to processed_dir. Needs cvxpy.
        """
        if self.portfolios is None or "monthly" not in self.portfolios:
            raise RuntimeError("build_portfolios() or load_portfolios() must run before "
                               "run_validation()")
        from quant_research.projects.india_equity_signals import portfolio, validation

        frame, _, months_ic = self._portfolio_months()
        monthly = self.portfolios["monthly"]
        net = monthly.pivot(index="date", columns="variant", values="net")
        index = net.index
        if not pd.DatetimeIndex([m.date for m in months_ic]).equals(index):
            raise ValueError("the saved portfolio months differ from the months rebuilt now")
        high = pd.Timestamp(IN_SAMPLE[1])

        # 1. the two sensitivity cells: run, then log both before reading anything
        self._log("run_validation: running the two sensitivity cells")
        cells = {
            "B_cap1": ("optimiser", {"limits": portfolio.Limits(cap=0.01)},
                       {"base": "B", "change": "position cap 1% instead of 2%"}),
            "C_rate025": ("rule", {"rate": 0.25},
                          {"base": "C", "change": "trading rate 0.25 instead of 0.5"}),
        }
        cell_results = {}
        for name, (method, kwargs, note) in cells.items():
            result = portfolio.run_backtest(months_ic, method, **kwargs)
            cell_results[name] = result.table
            gross = evaluation.sharpe_with_se(result.table["gross"])
            net_sr = evaluation.sharpe_with_se(result.table["net"])
            self.log_trial(f"portfolio_{name}", {
                **note, "method": method, "limits": asdict(kwargs.get("limits", portfolio.Limits())),
                "rate": kwargs.get("rate"), "decisions": [str(IN_SAMPLE[0]), str(IN_SAMPLE[1])],
            }, {"net_sharpe": net_sr["sharpe"], "gross_sharpe": gross["sharpe"],
                "n_months": len(result.table)}, registry_path=registry_path)

        # 2. monthly return series of every trial that has one
        series = {v: net[v] for v in ("A", "B", "C")}
        series.update({name: table["net"] for name, table in cell_results.items()})
        for name, sign in signal_features.ORIENTATION.items():
            series[f"ls_{name}_raw"] = evaluation.long_short_returns(frame, name)
            series[f"ls_{name}_neutral"] = evaluation.long_short_returns(
                frame, f"{name}_n", sign=sign)
        ls_mom = series["ls_mom_12_1_raw"]
        daily_ls = evaluation.daily_long_short(self.returns, frame, "mom_12_1")
        series["H6"] = evaluation.vol_scaled_weights(daily_ls, ls_mom.index) * ls_mom
        candidates = pd.DataFrame({k: v.reindex(index) for k, v in series.items()})
        candidates = candidates.dropna(axis=1)

        # 3. the audit and the fold report
        isins = sorted(self.universe["isin"].unique())
        daily = (self.returns[self.returns["isin"].isin(isins)]
                 .pivot(index="date", columns="isin", values="ret").sort_index())
        audit = validation.audit_estimation(index, lag=portfolio.IC_LAG, calendar=daily.index)
        validation.assert_embargo(audit)
        folds = validation.fold_report(candidates[["A", "B", "C"]])

        # 4. deflated Sharpe ratio, with the trial count from the registry
        monthly_sharpes = (candidates.mean() / candidates.std()).tolist()
        rows = []
        for name in ("A", "B", "C", "ls_mom_12_1_neutral"):
            null_v = validation.deflated_sharpe_registry(candidates[name], registry_path)
            seen_v = validation.deflated_sharpe_registry(
                candidates[name], registry_path, trial_sharpes=monthly_sharpes)
            annual = evaluation.sharpe_with_se(candidates[name])
            rows.append({"strategy": name, "monthly_sharpe": null_v["sr"],
                         "annual_sharpe": annual["sharpe"], "se": annual["se"],
                         "n_trials": null_v["n_trials"], "sr0": null_v["sr0"],
                         "dsr": null_v["dsr"], "sr0_observed_v": seen_v["sr0"],
                         "dsr_observed_v": seen_v["dsr"], "passes_095": null_v["dsr"] > 0.95})
        dsr = pd.DataFrame(rows)

        # 5. probability of backtest overfitting over all candidates
        overfit = validation.pbo(candidates)
        logits = overfit.pop("logits")
        overfit["n_candidates"] = candidates.shape[1]

        # 6. Sharpe differences, sub-periods, regimes, IC in each half
        differences = pd.DataFrame([
            {"comparison": "A_vs_B", **validation.sharpe_difference(net["A"], net["B"])},
            {"comparison": "B_vs_C", **validation.sharpe_difference(net["B"], net["C"])},
        ])
        reported = candidates[["A", "B", "C", "ls_mom_12_1_raw"]]
        subperiods = validation.subperiod_report(reported)
        market = signal_features.market_returns(daily, self.universe)
        labels = validation.regime_labels(market, evaluation.monthly_market_returns(market),
                                          index, in_sample_end=high)
        regimes = validation.regime_report(reported, labels)
        halves = pd.DataFrame([
            {"signal": name, **validation.ic_halves(
                evaluation.monthly_rank_ic(frame, f"{name}_n", sign=sign))}
            for name, sign in signal_features.ORIENTATION.items()])

        # 7. the sensitivity cells beside their baselines
        sens_rows = []
        for cell, base, table in (("B", "B", monthly[monthly["variant"] == "B"]),
                                  ("B_cap1", "B", cell_results["B_cap1"]),
                                  ("C", "C", monthly[monthly["variant"] == "C"]),
                                  ("C_rate025", "C", cell_results["C_rate025"])):
            gross = evaluation.sharpe_with_se(table["gross"])
            net_sr = evaluation.sharpe_with_se(table["net"])
            sens_rows.append({"cell": cell, "baseline": base, "gross_sharpe": gross["sharpe"],
                              "net_sharpe": net_sr["sharpe"], "net_se": net_sr["se"],
                              "mean_turnover": table["turnover"].mean(),
                              "mean_cost_bps": table["cost"].mean() * 1e4})
        sensitivity = pd.DataFrame(sens_rows)

        self.validation = {
            "audit": audit, "folds": folds, "dsr": dsr, "pbo": overfit, "pbo_logits": logits,
            "sharpe_differences": differences, "subperiods": subperiods, "regimes": regimes,
            "ic_halves": halves, "sensitivity": sensitivity, "candidates": candidates,
        }
        out = self.processed_dir
        audit.to_csv(out / "validation_audit.csv", index=False)
        folds.to_csv(out / "validation_folds.csv", index=False)
        dsr.to_csv(out / "validation_dsr.csv", index=False)
        pd.DataFrame([overfit]).to_csv(out / "validation_pbo.csv", index=False)
        logits.rename("logit").to_csv(out / "validation_pbo_logits.csv", index=False)
        differences.to_csv(out / "validation_sharpe_differences.csv", index=False)
        subperiods.to_csv(out / "validation_subperiods.csv", index=False)
        regimes.to_csv(out / "validation_regimes.csv", index=False)
        halves.to_csv(out / "validation_ic_halves.csv", index=False)
        sensitivity.to_csv(out / "validation_sensitivity.csv", index=False)
        self.done.append("run_validation")
        self._log("run_validation: done, 2 trials logged")
        return self.validation

    def load_evaluation(self) -> dict:
        """Read the monthly IC table that evaluate_signals saved, without testing anything again.

        evaluate_signals logs trials every time it runs, so a later session loads its saved
        result instead. Sets self.evaluation to a dict holding ic_monthly only.
        """
        path = self.processed_dir / "signal_ic_monthly.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: evaluate_signals() has not been run")
        self.evaluation = {"ic_monthly": pd.read_csv(path, parse_dates=["month_end"])}
        return self.evaluation

    def infer_signals(self, registry_path=trial_registry.DEFAULT_PATH, horizons=range(1, 61)
                      ) -> dict:
        """Statistics on the signals tested by evaluate_signals (spec: docs/specs/inference.md).

        Per signal: the Newey-West t-statistic and two-sided p-value of the neutralised mean IC
        (3 lags, with 1 and 6 as a check), Holm and Benjamini-Hochberg adjusted p-values with the
        family size read from the registry, the Fama-MacBeth slope, and whether it passes: the
        right sign and a Holm-adjusted p-value below 0.05. Also the IC decay curve and half-life,
        decile returns and turnover. Only in-sample decisions are used. These are descriptive
        checks on trials already logged, so nothing is logged here. Writes signal_inference.csv,
        ic_decay.csv, ic_half_life.csv, decile_returns.csv and decile_turnover.csv.
        """
        if self.evaluation is None:
            raise RuntimeError("evaluate_signals() must run before infer_signals()")
        low, high = pd.Timestamp(IN_SAMPLE[0]), pd.Timestamp(IN_SAMPLE[1])
        frame = self.signals[(self.signals["month_end"] >= low)
                             & (self.signals["month_end"] <= high)]
        isins = sorted(self.universe["isin"].unique())
        adj = (self.returns[self.returns["isin"].isin(isins)]
               .pivot(index="date", columns="isin", values="adj_close").sort_index())
        ic = self.evaluation["ic_monthly"]

        rows, decay, half_lives, deciles, turnover = [], [], [], [], []
        for name, sign in signal_features.ORIENTATION.items():
            neutral = f"{name}_n"
            series = ic[ic["signal"] == name].set_index("month_end")["ic_neutral"]
            main = inference.nw_t_test(series, lags=3)
            fm = inference.fama_macbeth(frame, neutral, sign=sign)
            rows.append({
                "signal": name, "n_months": main["n"], "mean_ic_neutral": main["mean"],
                "nw_se": main["se"], "t_nw3": main["t"], "p": main["p"],
                "t_nw1": inference.nw_t_test(series, lags=1)["t"],
                "t_nw6": inference.nw_t_test(series, lags=6)["t"],
                "fm_mean": fm["mean"], "fm_t": fm["t"],
            })
            curve = inference.horizon_ics(adj, frame, neutral, horizons, sign=sign)
            decay.append(curve.reset_index().assign(signal=name))
            half_lives.append({"signal": name, **inference.fit_half_life(
                curve.index.to_numpy(), curve["mean_ic"].to_numpy())})
            report = inference.decile_report(frame, neutral, sign=sign)
            deciles.append(pd.DataFrame({"signal": name, "decile": report["decile_means"].index,
                                         "mean_return": report["decile_means"].to_numpy()}))
            turnover.append({"signal": name, **report["summary"],
                             "turnover_long": report["turnover"]["long"],
                             "turnover_short": report["turnover"]["short"]})

        table = pd.DataFrame(rows).set_index("signal")
        adjusted = inference.adjusted_pvalues(table["p"], registry_path=registry_path)
        table = table.join(adjusted[["holm", "bh", "m"]]).reset_index()
        table["passes"] = ((table["mean_ic_neutral"] > 0) & (table["holm"] < 0.05)).astype(bool)
        decay = pd.concat(decay, ignore_index=True)[["signal", "horizon", "mean_ic", "se",
                                                     "n_months"]]
        half_lives = pd.DataFrame(half_lives)
        deciles = pd.concat(deciles, ignore_index=True)
        turnover = pd.DataFrame(turnover)

        for name, df in (("signal_inference", table), ("ic_decay", decay),
                         ("ic_half_life", half_lives), ("decile_returns", deciles),
                         ("decile_turnover", turnover)):
            df.to_csv(self.processed_dir / f"{name}.csv", index=False)
        self.inference = {"inference": table, "ic_decay": decay, "half_life": half_lives,
                          "deciles": deciles, "turnover": turnover}
        self.done.append("infer_signals")
        self._log("infer_signals: done")
        return self.inference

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
        # 1. Read the raw NSE files into one tidy table of ordinary shares (skipped if the
        #    prices were already set, as the reproduction test does with a synthetic panel).
        if self.prices_raw is None:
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
        # 7. Compute the six signals' inputs (H1 to H5) and forward returns at each month-end.
        self.build_signals()
        # 8. Remove beta, size and sector exposure from each signal.
        self.neutralise_signals()
        # Testing the signals is a trial, so evaluate_signals() is not part of run(): call it
        # deliberately (signal_study_main.py --evaluate).
        return self
