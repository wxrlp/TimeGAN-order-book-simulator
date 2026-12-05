from collections import Counter
from random import Random

from spread_model_example import History, fit_spread_model, sample_next_spread


def generate_spread_path(training_spreads: list[int], starting_history: History, *, steps: int, seed: int) -> tuple[list[int], int]:
    """Fits the spread model, generates one value per step, and returns the full path"""
    
    model = fit_spread_model(training_spreads)
    fallback_counts = Counter(training_spreads[2:])
    # Fitted model groups the outcomes by their previous two spreads

    fallback_values = list(fallback_counts)
    fallback_weights = list(fallback_counts.values())

    rng = Random(seed)
    path = list(starting_history)
    fallback_steps = 0

    for _ in range(steps):
        history = (path[-2], path[-1])

        if history in model:
            next_spread = sample_next_spread(model, history, rng)
        else:
            next_spread = rng.choices(
                fallback_values, weights=fallback_weights, k=1
            )[0]
            fallback_steps += 1

        path.append(next_spread)

    return path, fallback_steps


def main() -> None:
    training_spreads = [2, 2, 4, 2, 2, 6]
    path, fallback_steps = generate_spread_path(
        training_spreads, (2, 2), steps=4, seed=42
    )

    assert path == [2, 2, 6, 4, 2, 2]
    assert fallback_steps == 2

    print(f"Spread path in cents: {path}")
    print(f"Fallback used on {fallback_steps} of 4 generated steps")


if __name__ == "__main__":
    main()