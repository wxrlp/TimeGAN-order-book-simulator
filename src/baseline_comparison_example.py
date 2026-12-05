from statistics import mean

from block_baseline_example import sample_paths
from chronological_split_example import make_windows


Quote = tuple[int, int]


def measure_paths(quotes: list[Quote], paths: list[list[int]]) -> tuple[float, float]:
    """Get's a list of quotes and paths such as [[0, 1], [1, 2]]."""
    spreads = []
    absolute_moves = []

    for path in paths:
        # For each snapshot, we look up its prices
        # If the pair is (10000, 10002), the spread is 2 cents and the midpoint is 10001 cents
        mid_prices = []

        for index in path:
            bid, ask = quotes[index]
            spreads.append(ask - bid)
            mid_prices.append((bid + ask) / 2)
            # Start a fresh mid_prices list for each path, so the last quote of one
            # path doesn't get paired with the first quote of another

        for previous, current in zip(mid_prices, mid_prices[1:]):
            absolute_moves.append(abs(current - previous))

    return mean(spreads), mean(absolute_moves)
    # Absolute value measures the size of the change, so a one-cent drop is the same as 
    # a one-cent increase. The function then averages all sampled spreads and moves


def main() -> None:
    # Each quote is (best bid in cents, best ask in cents).
    training = [(10000, 10002), (10000, 10002), (10000, 10004)]
    validation = [(10000, 10004), (10002, 10006), (10004, 10008)]
    window_size = 2

    baseline_paths = sample_paths(
        list(range(len(training))), window_size=window_size, num_paths=3, seed=42
    )
    validation_paths = make_windows(list(range(len(validation))), size=window_size)
    # Gives some example paths that we can verify

    baseline_spread, baseline_move = measure_paths(training, baseline_paths)
    validation_spread, validation_move = measure_paths(validation, validation_paths)

    assert (baseline_spread, baseline_move) == (14 / 6, 1 / 3)
    assert (validation_spread, validation_move) == (4, 2)

    print(f"Baseline   | spread: {baseline_spread:.2f}¢ | absolute move: {baseline_move:.2f}¢")
    print(f"Validation | spread: {validation_spread:.2f}¢ | absolute move: {validation_move:.2f}¢")


if __name__ == "__main__":
    main()