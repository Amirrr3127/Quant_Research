from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    day: int
    new_per_old: float

    def __post_init__(self):
        if self.new_per_old <= 0:
            raise ValueError("new_per_old must be positive")


@dataclass(frozen=True)
class Bonus:
    day: int
    bonus: float
    held: float

    def __post_init__(self):
        if self.bonus <= 0 or self.held <= 0:
            raise ValueError("bonus and held must be positive")


@dataclass(frozen=True)
class Dividend:
    day: int
    amount: float

    def __post_init__(self):
        if self.amount < 0:
            raise ValueError("amount must not be negative")


def split_factor(new_per_old):
    if new_per_old <= 0:
        raise ValueError("new_per_old must be positive")
    return 1.0 / new_per_old


def bonus_factor(bonus, held):
    if bonus <= 0 or held <= 0:
        raise ValueError("bonus and held must be positive")
    return held / (held + bonus)


def dividend_factor(prev_close, amount):
    if prev_close <= 0 or not 0 <= amount < prev_close:
        raise ValueError("need prev_close > 0 and 0 <= amount < prev_close")
    return (prev_close - amount) / prev_close


def _events_by_day(events, n_returns):
    by_day = {}
    for event in events:
        if not 1 <= event.day <= n_returns:
            raise ValueError(f"event day {event.day} outside 1..{n_returns}")
        if event.day in by_day:
            raise ValueError(f"more than one event on day {event.day}")
        by_day[event.day] = event
    return by_day


def simulate_prices(true_returns, events, start_price):
    """Raw prices that earn the given total returns, dropping at each event's ex-date."""
    true = np.asarray(true_returns, dtype=float)
    if start_price <= 0 or (1.0 + true <= 0).any():
        raise ValueError("start_price and 1 + return must be positive")
    by_day = _events_by_day(events, len(true))
    prices = np.empty(len(true) + 1)
    prices[0] = start_price
    for t in range(1, len(true) + 1):
        price = prices[t - 1] * (1.0 + true[t - 1])
        event = by_day.get(t)
        if isinstance(event, Split):
            price *= split_factor(event.new_per_old)
        elif isinstance(event, Bonus):
            price *= bonus_factor(event.bonus, event.held)
        elif isinstance(event, Dividend):
            price -= event.amount
            if price <= 0:
                raise ValueError(f"dividend on day {t} leaves a non-positive price")
        prices[t] = price
    return prices


def _returns(prices, events, include_dividends):
    prices = np.asarray(prices, dtype=float)
    by_day = _events_by_day(events, len(prices) - 1)
    out = np.empty(len(prices) - 1)
    for t in range(1, len(prices)):
        price, prev = prices[t], prices[t - 1]
        event = by_day.get(t)
        if isinstance(event, Split):
            price /= split_factor(event.new_per_old)
        elif isinstance(event, Bonus):
            price /= bonus_factor(event.bonus, event.held)
        elif isinstance(event, Dividend) and include_dividends:
            price += event.amount
        out[t - 1] = price / prev - 1.0
    return out


def adjusted_total_returns(prices, events):
    return _returns(prices, events, include_dividends=True)


def price_only_returns(prices, events):
    return _returns(prices, events, include_dividends=False)
