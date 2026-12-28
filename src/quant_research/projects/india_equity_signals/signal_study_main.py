"""Run the India equity signals study. No logic here: build the object, run it, report."""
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


if __name__ == "__main__":
    main()
