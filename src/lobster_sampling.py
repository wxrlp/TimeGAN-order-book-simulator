from collections.abc import Iterable, Iterator

from book_validation_example import Book
from lobster_reader import NANOSECONDS_PER_SECOND


"""
Takes irregular order book updates and returns one full snapshot each second, using
the latest update available at or before that second. 
"""


Snapshot = tuple[int, Book]


def sample_session(
    updates: Iterable[Snapshot],
    *,
    start_second: int,
    stop_second: int,
) -> Iterator[Snapshot]:
    """Samples chronological updates in nanoseconds and yields whole-second timestamps"""
    pending = iter(updates)
    upcoming = next(pending, None)
    start_ns = start_second * NANOSECONDS_PER_SECOND
    latest = None

    # Starts with a fresh book at the split, even if an earlier book was available
    while upcoming is not None and upcoming[0] < start_ns:
        upcoming = next(pending, None)

    for second in range(start_second, stop_second):
        sample_time_ns = second * NANOSECONDS_PER_SECOND

        # Includes updates right on the second. The last update at that time wins.
        while upcoming is not None and upcoming[0] <= sample_time_ns:
            _, latest = upcoming
            upcoming = next(pending, None)

        if latest is not None:
            yield second, latest


def main() -> None:
    """Checks carry-forward and the first sample after a split"""
    early_book: Book = {"bids": [(1000000, 120)], "asks": [(1000200, 90)]}
    boundary_book: Book = {"bids": [(1000000, 70)], "asks": [(1000200, 90)]}
    later_book: Book = {"bids": [(1000100, 80)], "asks": [(1000400, 60)]}

    # The fixture starts at midnight so we can check the seconds by hand
    updates = [
        (700_000_000, early_book),
        (3_500_000_000, boundary_book),
        (4_000_000_000, later_book),
    ]

    training = list(sample_session(updates, start_second=0, stop_second=3))
    validation = list(sample_session(updates, start_second=3, stop_second=6))

    assert training == [(1, early_book), (2, early_book)]
    assert validation == [(4, later_book), (5, later_book)]

    for label, samples in [("Training", training), ("Validation", validation)]:
        for second, book in samples:
            bid_price, bid_shares = book["bids"][0]
            print(f"{label} {second}s: best bid {bid_price}, {bid_shares} shares")


if __name__ == "__main__":
    main()
