"""Run the India equity signals study. No logic here: build the object, run it, report.

python signal_study_main.py              data layer, survivorship, signals and neutralisation
python signal_study_main.py --evaluate   also test the signals on the in-sample window. This logs
                                         11 trials in trial_registry/trials.csv, so run it on purpose.
python signal_study_main.py --infer      Newey-West, Holm, Fama-MacBeth, decay and deciles on the
                                         saved evaluation. Logs nothing.
python signal_study_main.py --portfolio  three portfolio variants net of costs. Needs cvxpy (the
                                         QR_FY27 environment). Logs 3 trials, so run it on purpose.
python signal_study_main.py --validate   week 9 checks on the saved portfolios: audit, deflated
                                         Sharpe, PBO, stability. Needs cvxpy. Logs 2 trials (the
                                         sensitivity cells), so run it on purpose.
"""
import sys

from quant_research.projects.india_equity_signals.signal_study import SignalStudy


def main() -> None:
    study = SignalStudy()
    study.run()
    panel = study.prices_raw
    print(f"steps done: {study.done}")
    print(f"rows: {len(panel):,}  isins: {panel['isin'].nunique():,}")
    print(f"dates: {panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"quality flags: { {k: len(v) for k, v in study.quality.items()} }")
    print(f"split/bonus events applied: {len(study.actions)}")
    print(f"universe rows: {len(study.universe):,} over {study.universe['month_end'].nunique()} month-ends")
    print("survivorship summary:")
    for key, value in study.survivorship["summary"].items():
        print(f"  {key}: {value:,.2f}")
    print("survivorship sensitivity to the definition of alive:")
    print(study.survivorship["sensitivity"].round(2).to_string(index=False))
    links = study.company_links
    print(f"company links by type: {links['link_type'].value_counts().to_dict()}")
    print(f"companies: {study.company_panel['isin'].nunique():,} "
          f"from {study.company_panel['raw_isin'].nunique():,} ISINs (funds left out)")
    vanished = study.survivorship["vanished"]
    print(f"names still vanished after linking: {int(vanished['vanished'].sum())} "
          f"of {len(vanished)} ever in the universe")
    print(f"signals: {len(study.signals):,} rows over {study.signals['month_end'].nunique()} month-ends")
    cov = study.sector_coverage
    print(f"sector coverage: {cov['rows_classified']:.1%} of universe rows, "
          f"{cov['names_classified']:.1%} of names")
    if "--validate" in sys.argv:
        study.load_portfolios()
        out = study.run_validation()
        n_leaks = int(out["audit"]["leaks"].sum())
        print(f"walk-forward audit: {len(out['audit'])} decisions, {n_leaks} leaks")
        print("deflated Sharpe ratio (annualised Sharpe with standard error; n_trials from the "
              "registry):")
        cols = ["strategy", "annual_sharpe", "se", "n_trials", "sr0", "dsr", "dsr_observed_v",
                "passes_095"]
        print(out["dsr"][cols].round(4).to_string(index=False))
        pbo = out["pbo"]
        print(f"probability of backtest overfitting: {pbo['pbo']:.3f} over {pbo['n_candidates']} "
              f"candidates, {pbo['n_splits']} splits, median logit {pbo['median_logit']:.3f}, "
              f"out-of-sample slope {pbo['oos_slope']:.3f}")
        print("Sharpe differences (annualised):")
        print(out["sharpe_differences"].round(4).to_string(index=False))
        print("folds (annualised net Sharpe with standard error):")
        folds = out["folds"].assign(**{c: out["folds"][c].round(3) for c in ("mean", "sharpe", "se")})
        print(folds.to_string(index=False))
        print("sensitivity cells next to their baselines:")
        print(out["sensitivity"].round(4).to_string(index=False))
        print("mean IC in the first and second half of the in-sample months:")
        print(out["ic_halves"].round(4).to_string(index=False))
    if "--portfolio" in sys.argv:
        out = study.build_portfolios()
        print("portfolio variants (A equal weight + optimiser, B IC weighted + optimiser, "
              "C IC weighted + trading rule), baseline costs:")
        cols = ["variant", "gross_sharpe", "gross_se", "net_sharpe", "net_se", "mean_turnover",
                "mean_cost_bps", "n_months", "max_violation"]
        print(out["summary"][cols].round(4).to_string(index=False))
        print("solver status counts:")
        print(out["summary"][["variant", "status_counts"]].to_string(index=False))
        print("net Sharpe of the fixed weights under other cost assumptions:")
        print(out["cost_grid"].round(3).to_string(index=False))
    if "--infer" in sys.argv:
        study.load_evaluation()
        out = study.infer_signals()
        print("inference on the neutralised mean IC (Newey-West, 3 lags; family size from the registry):")
        cols = ["signal", "mean_ic_neutral", "t_nw3", "p", "holm", "bh", "m", "passes"]
        print(out["inference"][cols].round(4).to_string(index=False))
        print("robustness: t with 1 and 6 lags, Fama-MacBeth slope and t:")
        cols = ["signal", "t_nw1", "t_nw6", "fm_mean", "fm_t"]
        print(out["inference"][cols].round(4).to_string(index=False))
        print("IC decay half-life (market days):")
        print(out["half_life"].round(3).to_string(index=False))
        print("decile spread and turnover:")
        print(out["turnover"].round(4).to_string(index=False))
    if "--evaluate" in sys.argv:
        out = study.evaluate_signals()
        print("in-sample rank IC (oriented, so positive means it works as hypothesised):")
        print(out["ic_summary"].round(4).to_string(index=False))
        print("H1 against H6 (Sharpe ratios are annualised, with standard errors):")
        print(out["h6_vs_h1"].round(4).to_string(index=False))
        print("worst H1 months:")
        print(out["crash_months"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
