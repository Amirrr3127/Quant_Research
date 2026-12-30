"""Sectors and neutralisation: remove beta, size and sector exposure from a signal each month.

Spec: docs/specs/signals.md. Sectors come from the NSE Nifty 500 constituent list, a current
snapshot (not point-in-time) that covers only current constituents. Everything else is the
"Unclassified" sector.
"""
import numpy as np
import pandas as pd

UNCLASSIFIED = "Unclassified"
MIN_NAMES = 100

# Exposures each signal is neutralised against, besides sector. The beta signal is not
# neutralised against beta itself.
EXPOSURES = {
    "mom_12_1": ("beta_60d", "log_size"),
    "rev_1m": ("beta_60d", "log_size"),
    "vol_60d": ("beta_60d", "log_size"),
    "beta_60d": ("log_size",),
    "ivol_60d": ("beta_60d", "log_size"),
}


def load_sectors(path) -> pd.DataFrame:
    """ISIN and industry from the NSE constituent file."""
    raw = pd.read_csv(path)
    return pd.DataFrame({"isin": raw["ISIN Code"].astype(str), "sector": raw["Industry"]})


def company_sectors(company_panel: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """One sector per company id: the sector of any of its ISINs, else Unclassified.

    company_panel has isin (the company id) and raw_isin (every ISIN the company has used).
    """
    pairs = company_panel[["isin", "raw_isin"]].drop_duplicates()
    merged = pairs.merge(sectors, left_on="raw_isin", right_on="isin", how="left",
                         suffixes=("", "_listed"))
    chosen = merged.groupby("isin")["sector"].agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else UNCLASSIFIED)
    return chosen.rename_axis("isin").reset_index()


def sector_coverage(universe: pd.DataFrame, company_sector: pd.DataFrame) -> dict:
    """Share of universe rows and of names that have a real sector, and the share by year."""
    merged = universe[["month_end", "isin"]].merge(company_sector, on="isin", how="left")
    classified = merged["sector"].notna() & (merged["sector"] != UNCLASSIFIED)
    by_year = classified.groupby(merged["month_end"].dt.year).mean()
    names = universe["isin"].drop_duplicates()
    per_name = company_sector.set_index("isin")["sector"].reindex(names)
    return {
        "rows_classified": float(classified.mean()),
        "names_classified": float((per_name.notna() & (per_name != UNCLASSIFIED)).mean()),
        "by_year": by_year,
    }


def neutralise(frame: pd.DataFrame, signal: str, exposures, use_sector: bool = True,
               min_names: int = MIN_NAMES) -> pd.Series:
    """Residual of the signal after a cross-sectional regression each month on the exposures
    (and sector dummies), with an intercept. Rows with a missing signal or exposure, and months
    with fewer than min_names valid rows, have no residual. Same index as frame."""
    columns = [signal, *exposures] + (["sector"] if use_sector else [])
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for index in frame.groupby("month_end").groups.values():
        g = frame.loc[index, columns].dropna()
        if len(g) < min_names:
            continue
        parts = [np.ones((len(g), 1))] + [g[[c]].to_numpy(dtype=float) for c in exposures]
        if use_sector:
            parts.append(pd.get_dummies(g["sector"]).to_numpy(dtype=float))
        x = np.hstack(parts)
        y = g[signal].to_numpy(dtype=float)
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        out.loc[g.index] = y - x @ coef
    return out


def neutralise_signals(frame: pd.DataFrame, use_sector: bool = True,
                       min_names: int = MIN_NAMES) -> pd.DataFrame:
    """Add log_size and a neutralised column name_n for every signal in EXPOSURES.

    frame needs avg_traded_value, sector, beta_60d and the signal columns."""
    out = frame.copy()
    out["log_size"] = np.log(out["avg_traded_value"])
    for name, exposures in EXPOSURES.items():
        out[f"{name}_n"] = neutralise(out, name, exposures, use_sector, min_names)
    return out
