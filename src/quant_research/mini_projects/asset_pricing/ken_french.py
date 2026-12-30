"""Read the Ken French data library files: 25 size and book-to-market portfolios, and the
three Fama-French factors. Spec: docs/specs/asset_pricing.md.

The portfolio file holds eight tables one after another, each with a title line, a column header
line (starting with a comma) and rows, and the tables are separated by blank lines. A block is
read from its header to the next blank line, so nothing from the other tables leaks in.
"""
from pathlib import Path

import pandas as pd

VALUE_WEIGHTED_MONTHLY = "Average Value Weighted Returns -- Monthly"
MISSING = (-99.99, -999.0)


def parse_ff_block(text: str, title: str | None = None) -> pd.DataFrame:
    """One table of monthly returns as decimals, indexed by month.

    With a title, the block that follows the line equal to that title. Without one, the first
    block in the text. Percent becomes a decimal and the missing codes -99.99 and -999 become NaN.
    Annual blocks (four-digit years) are never returned.
    """
    lines = text.splitlines()
    start = 0
    if title is not None:
        titles = [i for i, line in enumerate(lines) if line.strip() == title.strip()]
        if not titles:
            raise ValueError(f"block not found: {title!r}")
        start = titles[0] + 1
    header = next((i for i in range(start, len(lines)) if lines[i].strip().startswith(",")), None)
    if header is None:
        raise ValueError("no column header found")
    columns = [c.strip() for c in lines[header].split(",")[1:]]
    codes, rows = [], []
    for line in lines[header + 1:]:
        if not line.strip():
            break
        parts = [p.strip() for p in line.split(",")]
        codes.append(parts[0])
        rows.append([float(v) for v in parts[1:]])
    frame = pd.DataFrame(rows, columns=columns)
    frame = frame.mask(frame.isin(MISSING)) / 100.0
    frame.index = pd.PeriodIndex(pd.to_datetime(codes, format="%Y%m"), freq="M")
    return frame


def load_excess_returns(portfolio_text: str, factor_text: str, start: str = "1963-07",
                        end: str = "2025-12", title: str = VALUE_WEIGHTED_MONTHLY):
    """Portfolio excess returns (return minus RF) and the factors Mkt-RF, SMB, HML.

    Both cover the months from start to end inclusive that appear in both files. A month with
    any missing value in either table is dropped from both, so the two stay aligned.
    """
    portfolios = parse_ff_block(portfolio_text, title)
    factors = parse_ff_block(factor_text)
    months = portfolios.index.intersection(factors.index)
    months = months[(months >= pd.Period(start, freq="M")) & (months <= pd.Period(end, freq="M"))]
    portfolios, factors = portfolios.loc[months], factors.loc[months]
    excess = portfolios.sub(factors["RF"], axis=0)
    factors = factors.drop(columns="RF")
    complete = excess.notna().all(axis=1) & factors.notna().all(axis=1)
    return excess[complete], factors[complete]


def load_ken_french(root, start: str = "1963-07", end: str = "2025-12"):
    """Read the downloaded files from root (data/raw/ken_french) and return excess returns of
    the 25 portfolios and the three factors for the sample window."""
    root = Path(root)
    portfolios = (root / "portfolios_25" / "csv" / "25_Portfolios_5x5.csv").read_text(
        encoding="latin-1")
    factors = (root / "factors_3" / "csv" / "F-F_Research_Data_Factors.csv").read_text(
        encoding="latin-1")
    return load_excess_returns(portfolios, factors, start, end)
