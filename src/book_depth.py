from dataclasses import dataclass

from top_of_book import TopOfBook


Level = tuple[int, int]


@dataclass(frozen=True)
class BookDepth:
    """Stores (distance from best price in cents, shares) for each deeper level"""
    bid_offsets: tuple[Level, ...]
    ask_offsets: tuple[Level, ...]


def extract_depth(
    bids: tuple[Level, ...],
    asks: tuple[Level, ...],
) -> BookDepth:
    """Turns deeper prices into distances from the best price on each side"""
    # The first level on each side is the best quote. We only need its price here
    best_bid, _ = bids[0]
    best_ask, _ = asks[0]

    # Starts at the second level. A bid of 9998 is 2 cents below a best bid of 10000
    return BookDepth(
        bid_offsets=tuple((best_bid - price, shares) for price, shares in bids[1:]),
        ask_offsets=tuple((price - best_ask, shares) for price, shares in asks[1:]),
    )


def build_book(top: TopOfBook, depth: BookDepth) -> dict[str, list[Level]]:
    """Rebuilds the price levels around a supplied best bid and ask"""
    # Starts each side with the best price and quantity from TopOfBook
    bids = [(top.bid_cents, top.bid_shares)]
    asks = [(top.ask_cents, top.ask_shares)]

    # Bids get cheaper as we go deeper. Asks get more expensive.
    bids.extend(
        (top.bid_cents - offset, shares) for offset, shares in depth.bid_offsets
    )
    asks.extend(
        (top.ask_cents + offset, shares) for offset, shares in depth.ask_offsets
    )

    return {"bids": bids, "asks": asks}


def main() -> None:
    """Checks that a depth pattern can be rebuilt at the old and new prices"""
    bids = ((10000, 120), (9998, 80), (9995, 50))
    asks = ((10002, 90), (10003, 150), (10006, 60))
    depth = extract_depth(bids, asks)

    # Rebuilding around the original best quotes should give back every price and quantity
    original_top = TopOfBook(
        bid_cents=10000, ask_cents=10002, bid_shares=120, ask_shares=90
    )
    assert build_book(original_top, depth) == {"bids": list(bids), "asks": list(asks)}

    # Moves the best bid to $101.00. The 2 cent offset puts the next bid at $100.98
    new_top = TopOfBook(
        bid_cents=10100, ask_cents=10103, bid_shares=100, ask_shares=60
    )
    book = build_book(new_top, depth)
    assert book == {
        "bids": [(10100, 100), (10098, 80), (10095, 50)],
        "asks": [(10103, 60), (10104, 150), (10107, 60)],
    }

    print(f"Depth: {depth}")
    print(f"Rebuilt book: {book}")


if __name__ == "__main__":
    main()
