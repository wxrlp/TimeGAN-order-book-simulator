from dataclasses import dataclass
from random import Random

from book_depth import BookDepth, build_book, extract_depth
from book_validation_example import Book, book_problems
from top_of_book import TopOfBook


@dataclass(frozen=True)
class BookTransition:
    """Stores a bid move and the top and depth from the same next book"""
    bid_change_cents: int
    next_top: TopOfBook
    next_depth: BookDepth


def read_top(book: Book) -> TopOfBook:
    """Takes the first price and quantity from each side"""
    bid_cents, bid_shares = book["bids"][0]
    ask_cents, ask_shares = book["asks"][0]
    return TopOfBook(bid_cents, ask_cents, bid_shares, ask_shares)


def fit_book_transitions(training: list[Book]) -> dict[int, list[BookTransition]]:
    """Groups full-book transitions by the spread they started from"""
    if len(training) < 2:
        raise ValueError("At least two training books are needed")

    model: dict[int, list[BookTransition]] = {}

    # Three training books give us two pairs. Each pair shows what happened between snapshots
    for current, following in zip(training, training[1:]):
        current_top = read_top(current)
        following_top = read_top(following)

        # Keeps the deeper levels that went with these best quotes in training
        transition = BookTransition(
            bid_change_cents=following_top.bid_cents - current_top.bid_cents,
            next_top=following_top,
            next_depth=extract_depth(tuple(following["bids"]), tuple(following["asks"])),
        )
        # Stores the transition under the spread before the move. Here the first pair goes under 2 cents
        model.setdefault(current_top.spread_cents, []).append(transition)

    return model


def generate_book_path(
    model: dict[int, list[BookTransition]],
    starting_book: Book,
    *,
    steps: int,
    seed: int,
) -> list[Book]:
    """Generates one full snapshot per step after the starting book"""
    rng = Random(seed)
    # Keeps all observed transitions in one list for when we see a spread with no group of its own
    all_transitions = [transition for group in model.values() for transition in group]
    path = [starting_book]

    for _ in range(steps):
        # Uses the last book we generated as the starting point for this move
        current_top = read_top(path[-1])
        candidates = model.get(current_top.spread_cents, all_transitions)
        transition = rng.choice(candidates)

        # Applies the learned bid move at the current price
        next_bid = current_top.bid_cents + transition.bid_change_cents
        next_top = TopOfBook(
            bid_cents=next_bid,
            ask_cents=next_bid + transition.next_top.spread_cents,
            bid_shares=transition.next_top.bid_shares,
            ask_shares=transition.next_top.ask_shares,
        )
        # A 3 cent bid offset puts the second bid at $100.98 when the new best bid is $101.01
        next_book = build_book(next_top, transition.next_depth)

        problems = book_problems(next_book)
        # Shifting prices down could take a deeper bid to zero even if the ladder is still ordered
        if any(price <= 0 for levels in next_book.values() for price, _ in levels):
            problems.append("Every price must be positive.")
        if problems:
            raise ValueError(" ".join(problems))

        path.append(next_book)

    return path


def main() -> None:
    """Checks two full books generated from known transitions"""
    training: list[Book] = [
        {"bids": [(10000, 120), (9998, 80)], "asks": [(10002, 90), (10003, 150)]},
        {"bids": [(10001, 100), (9998, 70)], "asks": [(10004, 60), (10006, 110)]},
        {"bids": [(10000, 110), (9999, 85)], "asks": [(10002, 80), (10005, 140)]},
    ]
    starting_book: Book = {
        "bids": [(10100, 90), (10099, 80)],
        "asks": [(10102, 75), (10104, 95)],
    }

    model = fit_book_transitions(training)
    path = generate_book_path(model, starting_book, steps=2, seed=42)

    # Skips the supplied book at second zero and checks both generated snapshots
    assert path[1:] == [
        {"bids": [(10101, 100), (10098, 70)], "asks": [(10104, 60), (10106, 110)]},
        {"bids": [(10100, 110), (10099, 85)], "asks": [(10102, 80), (10105, 140)]},
    ]

    for second, book in enumerate(path):
        print(f"{second}s: {book}")


if __name__ == "__main__":
    main()
