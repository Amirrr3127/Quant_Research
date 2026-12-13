import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_research.mini_projects.limit_order_book.order_book import OrderBook


def example_book():
    book = OrderBook(tick_size=0.01)
    book.submit_limit("b1", "buy", 100.0, 10)
    book.submit_limit("b2", "buy", 99.0, 5)
    book.submit_limit("a1", "sell", 101.0, 7)
    book.submit_limit("a2", "sell", 102.0, 8)
    return book


def test_empty_book_has_no_prices_and_zero_depth():
    book = OrderBook(tick_size=0.01)
    assert book.best_bid is None
    assert book.best_ask is None
    assert book.spread is None
    assert book.mid is None
    assert book.depth("buy") == 0
    assert book.depth("sell", levels=3) == 0


def test_spread_mid_and_depth_on_the_example_book():
    book = example_book()
    assert book.best_bid == pytest.approx(100.0)
    assert book.best_ask == pytest.approx(101.0)
    assert book.spread == pytest.approx(1.0)
    assert book.mid == pytest.approx(100.5)
    assert book.depth("buy", levels=1) == 10
    assert book.depth("sell", levels=1) == 7
    assert book.depth("buy", levels=2) == 15
    assert book.depth("sell", levels=2) == 15
    assert book.depth("buy") == 15


def test_levels_are_listed_best_price_first():
    book = example_book()
    assert book.levels_of("buy") == [(pytest.approx(100.0), 10), (pytest.approx(99.0), 5)]
    assert book.levels_of("sell") == [(pytest.approx(101.0), 7), (pytest.approx(102.0), 8)]


def test_one_sided_book_has_no_spread():
    book = OrderBook(tick_size=0.01)
    book.submit_limit("b1", "buy", 100.0, 10)
    assert book.best_bid == pytest.approx(100.0)
    assert book.best_ask is None
    assert book.spread is None


def test_market_buy_walks_the_book_and_averages_the_price():
    book = example_book()
    trades, unfilled = book.submit_market("m1", "buy", 10)
    assert [(t.price, t.qty) for t in trades] == [
        (pytest.approx(101.0), 7), (pytest.approx(102.0), 3)]
    assert unfilled == 0
    average = sum(t.price * t.qty for t in trades) / sum(t.qty for t in trades)
    assert average == pytest.approx(101.3)
    assert book.levels_of("sell") == [(pytest.approx(102.0), 5)]


def test_crossing_limit_order_trades_at_the_resting_price():
    book = example_book()
    trades, resting = book.submit_limit("l1", "buy", 102.0, 5)
    assert [(t.price, t.qty) for t in trades] == [(pytest.approx(101.0), 5)]
    assert resting == 0
    assert book.levels_of("sell") == [(pytest.approx(101.0), 2), (pytest.approx(102.0), 8)]
    assert book.best_bid == pytest.approx(100.0)


def test_partly_crossing_limit_order_rests_its_remainder():
    book = example_book()
    trades, resting = book.submit_limit("l1", "buy", 101.0, 10)
    assert [(t.price, t.qty) for t in trades] == [(pytest.approx(101.0), 7)]
    assert resting == 3
    assert book.best_bid == pytest.approx(101.0)
    assert book.best_ask == pytest.approx(102.0)


def test_non_crossing_limit_order_rests_and_narrows_the_spread():
    book = example_book()
    trades, resting = book.submit_limit("l1", "buy", 100.5, 5)
    assert trades == []
    assert resting == 5
    assert book.spread == pytest.approx(0.5)


def test_earlier_order_at_the_same_price_fills_first():
    book = OrderBook(tick_size=0.01)
    book.submit_limit("first", "buy", 100.0, 4)
    book.submit_limit("second", "buy", 100.0, 6)
    trades, _ = book.submit_market("m1", "sell", 5)
    assert [(t.buy_id, t.qty) for t in trades] == [("first", 4), ("second", 1)]
    assert book.levels_of("buy") == [(pytest.approx(100.0), 5)]


def test_market_order_larger_than_depth_drops_the_remainder():
    book = example_book()
    trades, unfilled = book.submit_market("m1", "buy", 100)
    assert sum(t.qty for t in trades) == 15
    assert unfilled == 85
    assert book.best_ask is None


def test_market_order_against_an_empty_side_trades_nothing():
    book = OrderBook(tick_size=0.01)
    trades, unfilled = book.submit_market("m1", "buy", 5)
    assert trades == []
    assert unfilled == 5


def test_cancel_removes_a_resting_order():
    book = example_book()
    assert book.cancel("b1") is True
    assert book.best_bid == pytest.approx(99.0)


def test_cancel_of_unknown_or_filled_order_returns_false():
    book = example_book()
    assert book.cancel("nope") is False
    book.submit_market("m1", "buy", 7)
    assert book.cancel("a1") is False


@pytest.mark.parametrize("kwargs", [
    {"qty": 0},
    {"qty": -3},
    {"price": 0.0},
    {"price": -1.0},
    {"price": 100.005},
    {"side": "hold"},
])
def test_invalid_limit_orders_are_rejected(kwargs):
    book = OrderBook(tick_size=0.01)
    args = {"order_id": "x", "side": "buy", "price": 100.0, "qty": 5}
    args.update(kwargs)
    with pytest.raises(ValueError):
        book.submit_limit(**args)
    assert book.best_bid is None


def test_invalid_market_quantity_is_rejected():
    book = OrderBook(tick_size=0.01)
    with pytest.raises(ValueError):
        book.submit_market("m1", "buy", 0)


def test_order_ids_are_never_reused_even_after_a_fill():
    book = example_book()
    book.submit_market("m1", "buy", 7)
    with pytest.raises(ValueError):
        book.submit_limit("a1", "sell", 103.0, 1)
    with pytest.raises(ValueError):
        book.submit_limit("b1", "buy", 98.0, 1)


operation = st.one_of(
    st.tuples(st.just("limit"), st.sampled_from(["buy", "sell"]),
              st.integers(90, 110), st.integers(1, 20)),
    st.tuples(st.just("market"), st.sampled_from(["buy", "sell"]), st.integers(1, 40)),
    st.tuples(st.just("cancel"), st.integers(0, 1000)),
)


@settings(max_examples=150, deadline=None)
@given(st.lists(operation, max_size=80))
def test_invariants_hold_after_every_operation_of_a_random_stream(operations):
    book = OrderBook(tick_size=1.0)
    issued = 0
    for op in operations:
        before = book.total_resting()
        if op[0] == "limit":
            _, side, price, qty = op
            trades, resting = book.submit_limit(f"o{issued}", side, float(price), qty)
            issued += 1
            traded = sum(t.qty for t in trades)
            assert book.total_resting() == before + resting - traded
            assert traded + resting == qty
        elif op[0] == "market":
            _, side, qty = op
            trades, unfilled = book.submit_market(f"o{issued}", side, qty)
            issued += 1
            traded = sum(t.qty for t in trades)
            assert book.total_resting() == before - traded
            assert traded + unfilled == qty
        elif issued:
            removed = book.cancel(f"o{op[1] % issued}")
            after = book.total_resting()
            assert after <= before
            assert removed == (after < before)
        if book.best_bid is not None and book.best_ask is not None:
            assert book.best_bid < book.best_ask
        for side in ("buy", "sell"):
            assert all(qty > 0 for _, qty in book.levels_of(side))
