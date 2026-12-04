Level = tuple[int, int]
Book = dict[str, list[Level]]

# Level is a pair like (10000, 120) meaning 120 shares at $100.00
# Book maps "bids" and "asks" to lists of those pairs. 


def book_problems(book: Book) -> list[str]:
    bids = book["bids"]
    asks = book["asks"]
    problems = []
    # Pull out the two sides and start with an empty list of problems.

    if not bids or not asks:
        problems.append("Both sides need at least one level.")
        # Edge case 1
    elif bids[0][0] >= asks[0][0]:
        problems.append("Best bid must be below best ask.")
        # In order books, highest bid can't be above lowest ask

    bid_prices = [price for price, _ in bids]
    ask_prices = [price for price, _ in asks]
    # Pulls out just the prices and ignores the quantities

    if any(left <= right for left, right in zip(bid_prices, bid_prices[1:])):
        problems.append("Bid prices must strictly decrease.")
        # Zip pairs each price with the one after it.
        # Flags when the condition is broken

    if any(left >= right for left, right in zip(ask_prices, ask_prices[1:])):
        problems.append("Ask prices must strictly increase.")
        # Same as above

    if any(shares <= 0 for _, shares in bids + asks):
        problems.append("Occupied levels must have positive share quantities.")
        # Can't have 0 or negative shares
    return problems
    # Return every problem that we found


def main() -> None:
    valid_book = {
        "bids": [(10000, 120), (9999, 80)],
        "asks": [(10002, 90), (10003, 150)],
    }
    invalid_book = {
        "bids": [(10002, 120), (10003, 0)],
        "asks": [(10001, 90), (10000, 150)],
    }

    assert book_problems(valid_book) == []
    assert book_problems({"bids": [], "asks": valid_book["asks"]}) == [
        "Both sides need at least one level."
    ]
    problems = book_problems(invalid_book)
    assert problems == [
        "Best bid must be below best ask.",
        "Bid prices must strictly decrease.",
        "Ask prices must strictly increase.",
        "Occupied levels must have positive share quantities.",
    ]

    print("Valid book passed.")
    for problem in problems:
        print(problem)


if __name__ == "__main__":
    main()