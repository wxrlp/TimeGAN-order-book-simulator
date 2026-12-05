from collections.abc import Iterable, Iterator
from csv import reader
from decimal import Decimal
from typing import TextIO

from book_validation_example import Book


LEVELS = 10
# A level 10 row has ten groups of 4 columns
NANOSECONDS_PER_SECOND = 1_000_000_000


def read_side(fields: Iterable[str]) -> list[tuple[int, int]]:
    """Reads the price and quantity pairs for one side of the book"""
    values = iter(fields)
    levels = []

    for raw_price, raw_shares in zip(values, values, strict=True):
        price = int(raw_price)
        shares = int(raw_shares)

        # LOBSTER fills empty slots with a dummy price and zero shares
        if shares == 0:
            continue # Skip 0 share slots
        if price <= 0 or shares < 0:
            raise ValueError("Occupied levels need positive prices and quantities")

        levels.append((price, shares))

    return levels


def read_snapshots(
    messages: TextIO, orderbook: TextIO
) -> Iterator[tuple[int, Book]]:
    """Pairs each message time with the book that followed that event"""
    previous_time_ns = -1

    for row_number, (message, row) in enumerate(
        zip(reader(messages), reader(orderbook), strict=True),
        start=1,
    ):
        if len(message) != 6 or len(row) != 4 * LEVELS:
            raise ValueError(f"Unexpected column count on row {row_number}")

        # 34200.700000123 is 09:30:00 plus 700000123 nanoseconds
        time_ns = int(Decimal(message[0]) * NANOSECONDS_PER_SECOND)
        if time_ns < previous_time_ns:
            raise ValueError(f"Timestamp went backwards on row {row_number}")
        previous_time_ns = time_ns

        # Each group of four is ask price, ask shares, bid price, bid shares
        asks = read_side(value for i, value in enumerate(row) if i % 4 < 2)
        bids = read_side(value for i, value in enumerate(row) if i % 4 >= 2)
        yield time_ns, {"bids": bids, "asks": asks}


def main() -> None:
    """Checks one synthetic row with two occupied levels on each side"""
    from io import StringIO

    messages = StringIO("34200.700000123,1,42,120,1000000,1\n")
    occupied = "1000200,90,1000000,120,1000300,150,999900,80"
    empty_level = ",9999999999,0,-9999999999,0"
    orderbook = StringIO(occupied + empty_level * 8 + "\n")

    snapshots = list(read_snapshots(messages, orderbook))
    assert snapshots == [
        (
            34_200_700_000_123,
            {
                "bids": [(1000000, 120), (999900, 80)],
                "asks": [(1000200, 90), (1000300, 150)],
            },
        )
    ]

    time_ns, book = snapshots[0]
    print(f"Timestamp: {time_ns} ns since midnight")
    print(f"Book in LOBSTER price units: {book}")


if __name__ == "__main__":
    main()