from random import Random

from top_of_book import TopOfBook, Transition, fit_transitions, sample_next_book


def generate_book_path(
    model: dict[int, list[Transition]],
    starting_book: TopOfBook,
    *,
    steps: int,
    seed: int,
) -> list[TopOfBook]:
    """Starts with one book and generates a new book for each step"""
    rng = Random(seed)
    path = [starting_book]

    for _ in range(steps):
        # The last book on the path is the current book for the next draw
        next_book = sample_next_book(model, path[-1], rng)
        path.append(next_book)

    return path


def main() -> None:
    """Checks a short path we can calculate by hand"""
    training = [
        TopOfBook(bid_cents=10000, ask_cents=10002, bid_shares=120, ask_shares=90),
        TopOfBook(bid_cents=10001, ask_cents=10004, bid_shares=100, ask_shares=60),
        TopOfBook(bid_cents=10000, ask_cents=10002, bid_shares=110, ask_shares=80),
    ]
    model = fit_transitions(training)

    starting_book = TopOfBook(
        bid_cents=10100, ask_cents=10102, bid_shares=90, ask_shares=75
    )
    path = generate_book_path(model, starting_book, steps=3, seed=42)

    assert path == [
        starting_book,
        TopOfBook(bid_cents=10101, ask_cents=10104, bid_shares=100, ask_shares=60),
        TopOfBook(bid_cents=10100, ask_cents=10102, bid_shares=110, ask_shares=80),
        TopOfBook(bid_cents=10101, ask_cents=10104, bid_shares=100, ask_shares=60),
    ]

    for second, book in enumerate(path):
        print(f"{second}s: bid {book.bid_cents}¢ x {book.bid_shares}, "
              f"ask {book.ask_cents}¢ x {book.ask_shares}")


if __name__ == "__main__":
    main()