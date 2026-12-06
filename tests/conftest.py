import numpy as np
import pandas as pd
import pytest

PANEL_COLUMNS = [
    "date", "isin", "symbol", "series", "open", "high", "low", "close",
    "prev_close", "volume", "traded_value",
]


def build_panel(isins=("AAA", "BBB", "CCC"), n_days=300, start="2020-01-01", seed=0,
                spans=None, base_prices=None, volume_scale=None):
    """Clean synthetic daily panel. Small smooth moves, no stale runs, no jumps.

    spans maps an isin to (first_day_index, last_day_index) in trading days, either end may
    be None. Day indices count from the first date of the full calendar.
    """
    spans = spans or {}
    base_prices = base_prices or {}
    volume_scale = volume_scale or {}
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    frames = []
    for k, isin in enumerate(isins):
        first, last = spans.get(isin, (None, None))
        first = 0 if first is None else first
        last = n_days - 1 if last is None else last
        n = last - first + 1
        rets = np.clip(rng.normal(0.0, 0.01, n), -0.04, 0.04)
        rets[rets == 0.0] = 1e-4
        close = base_prices.get(isin, 100.0 * (k + 1)) * np.cumprod(1.0 + rets)
        volume = volume_scale.get(isin, 1e5 * (k + 1)) * rng.lognormal(0.0, 0.2, n)
        df = pd.DataFrame({
            "date": dates[first:last + 1],
            "isin": isin,
            "symbol": f"SYM{isin}",
            "series": "EQ",
            "close": close,
            "volume": volume,
        })
        df["open"] = df["close"]
        df["high"] = df["close"]
        df["low"] = df["close"]
        df["prev_close"] = df["close"].shift(1).fillna(df["close"])
        df["traded_value"] = df["close"] * df["volume"]
        frames.append(df[PANEL_COLUMNS])
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def panel_factory():
    return build_panel
