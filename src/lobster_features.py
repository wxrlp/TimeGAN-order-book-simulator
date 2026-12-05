"""Converts sampled Level 10 books into fixed-width rows before scaling."""

from itertools import pairwise

from book_validation_example import Book, Level, book_problems
from lobster_reader import LEVELS


GAPS_PER_SIDE = LEVELS - 1
FEATURE_COUNT = 4 + 2 * GAPS_PER_SIDE + 2 * LEVELS


def encode_book(book: Book, *, anchor_price: int) -> tuple[int, ...]:
    """Keeps the spread, price gaps, share quantities and occupied level counts."""
    problems = book_problems(book)
    if problems:
        raise ValueError(" ".join(problems))

    bids, asks = book["bids"], book["asks"]
    if max(len(bids), len(asks)) > LEVELS:
        raise ValueError(f"Expected up to {LEVELS} levels per side")
    if any(price <= 0 for price, _ in bids + asks):
        raise ValueError("Occupied levels need positive prices")

    best_bid, best_ask = bids[0][0], asks[0][0]

    # A bid of 999700 after 1000000 gives a gap of 300 raw units, or 3 cents
    bid_gaps = [left[0] - right[0] for left, right in pairwise(bids)]
    ask_gaps = [right[0] - left[0] for left, right in pairwise(asks)]

    # The counts tell us where each side ends. The remaining slots are padded with zeros.
    return (
        best_bid - anchor_price,
        best_ask - best_bid,
        len(bids),
        len(asks),
        *bid_gaps,
        *([0] * (LEVELS - len(bids))),
        *ask_gaps,
        *([0] * (LEVELS - len(asks))),
        *(shares for _, shares in bids),
        *([0] * (LEVELS - len(bids))),
        *(shares for _, shares in asks),
        *([0] * (LEVELS - len(asks))),
    )


def decode_side(
    best_price: int,
    gaps: tuple[int, ...],
    quantities: tuple[int, ...],
    *,
    direction: int,
) -> list[Level]:
    """Walks away from the best quote one occupied level at a time."""
    price = best_price
    levels = [(price, quantities[0])]
    for gap, shares in zip(gaps, quantities[1:], strict=True):
        price += direction * gap
        levels.append((price, shares))
    return levels


def decode_book(features: tuple[int, ...], *, anchor_price: int) -> Book:
    """Rebuilds a book from its integer features before model scaling."""
    if len(features) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} features")
    bid_offset, spread, bid_count, ask_count = features[:4]
    if not (1 <= bid_count <= LEVELS and 1 <= ask_count <= LEVELS):
        raise ValueError(f"Expected 1 to {LEVELS} occupied levels per side")

    bid_gap_start = 4
    ask_gap_start = bid_gap_start + GAPS_PER_SIDE
    bid_size_start = ask_gap_start + GAPS_PER_SIDE
    ask_size_start = bid_size_start + LEVELS
    best_bid = anchor_price + bid_offset

    # For two occupied bid levels, we read one gap and two quantities
    return {
        "bids": decode_side(
            best_bid,
            features[bid_gap_start : bid_gap_start + bid_count - 1],
            features[bid_size_start : bid_size_start + bid_count],
            direction=-1,
        ),
        "asks": decode_side(
            best_bid + spread,
            features[ask_gap_start : ask_gap_start + ask_count - 1],
            features[ask_size_start : ask_size_start + ask_count],
            direction=1,
        ),
    }


def main() -> None:
    """Checks that a book with different numbers of bids and asks survives the round trip."""
    book: Book = {
        "bids": [(1000000, 120), (999700, 80)],
        "asks": [(1000200, 90)],
    }
    features = encode_book(book, anchor_price=1000100)

    assert len(features) == 42
    assert features[:5] == (-100, 200, 2, 1, 300)
    assert decode_book(features, anchor_price=1000100) == book

    print(f"Features per snapshot: {len(features)}")
    print(f"Bid offset, spread, bid count, ask count: {features[:4]}")
    print("Round-trip check passed.")


if __name__ == "__main__":
    main()
