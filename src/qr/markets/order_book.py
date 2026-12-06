from collections import deque
from dataclasses import dataclass

SIDES = ("buy", "sell")


@dataclass(frozen=True)
class Trade:
    price: float
    qty: int
    buy_id: object
    sell_id: object


class OrderBook:
    """Price-time priority limit order book. Prices are stored as whole ticks."""

    def __init__(self, tick_size):
        if tick_size <= 0:
            raise ValueError("tick_size must be positive")
        self.tick_size = tick_size
        self._books = {"buy": {}, "sell": {}}
        self._resting = {}
        self._used_ids = set()

    def _ticks(self, price):
        ticks = round(price / self.tick_size)
        if ticks <= 0 or abs(ticks * self.tick_size - price) > 1e-9 * max(1.0, abs(price)):
            raise ValueError(f"price {price} is not a positive multiple of the tick size")
        return ticks

    def _price(self, ticks):
        return round(ticks * self.tick_size, 10)

    def _check(self, order_id, side, qty):
        if side not in SIDES:
            raise ValueError("side must be 'buy' or 'sell'")
        if not isinstance(qty, int) or qty <= 0:
            raise ValueError("qty must be a positive whole number")
        if order_id in self._used_ids:
            raise ValueError(f"order id {order_id!r} already used")

    def _best_ticks(self, side):
        book = self._books[side]
        if not book:
            return None
        return max(book) if side == "buy" else min(book)

    def _match(self, order_id, side, qty, limit_ticks):
        opposite_side = "sell" if side == "buy" else "buy"
        opposite = self._books[opposite_side]
        trades = []
        while qty > 0 and opposite:
            best = self._best_ticks(opposite_side)
            if limit_ticks is not None:
                crosses = best <= limit_ticks if side == "buy" else best >= limit_ticks
                if not crosses:
                    break
            queue = opposite[best]
            while qty > 0 and queue:
                resting = queue[0]
                fill = min(qty, resting[1])
                buyer, seller = (order_id, resting[0]) if side == "buy" else (resting[0], order_id)
                trades.append(Trade(self._price(best), fill, buyer, seller))
                resting[1] -= fill
                qty -= fill
                if resting[1] == 0:
                    queue.popleft()
                    del self._resting[resting[0]]
            if not queue:
                del opposite[best]
        return trades, qty

    def submit_limit(self, order_id, side, price, qty):
        self._check(order_id, side, qty)
        ticks = self._ticks(price)
        self._used_ids.add(order_id)
        trades, remainder = self._match(order_id, side, qty, ticks)
        if remainder > 0:
            self._books[side].setdefault(ticks, deque()).append([order_id, remainder])
            self._resting[order_id] = (side, ticks)
        return trades, remainder

    def submit_market(self, order_id, side, qty):
        self._check(order_id, side, qty)
        self._used_ids.add(order_id)
        return self._match(order_id, side, qty, None)

    def cancel(self, order_id):
        if order_id not in self._resting:
            return False
        side, ticks = self._resting.pop(order_id)
        queue = self._books[side][ticks]
        for entry in queue:
            if entry[0] == order_id:
                queue.remove(entry)
                break
        if not queue:
            del self._books[side][ticks]
        return True

    @property
    def best_bid(self):
        ticks = self._best_ticks("buy")
        return None if ticks is None else self._price(ticks)

    @property
    def best_ask(self):
        ticks = self._best_ticks("sell")
        return None if ticks is None else self._price(ticks)

    @property
    def spread(self):
        bid, ask = self._best_ticks("buy"), self._best_ticks("sell")
        return None if bid is None or ask is None else self._price(ask - bid)

    @property
    def mid(self):
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else (bid + ask) / 2

    def levels_of(self, side):
        book = self._books[side]
        ordered = sorted(book, reverse=(side == "buy"))
        return [(self._price(t), sum(entry[1] for entry in book[t])) for t in ordered]

    def depth(self, side, levels=None):
        shown = self.levels_of(side)
        if levels is not None:
            shown = shown[:levels]
        return sum(qty for _, qty in shown)

    def total_resting(self):
        return sum(self.depth(side) for side in SIDES)
