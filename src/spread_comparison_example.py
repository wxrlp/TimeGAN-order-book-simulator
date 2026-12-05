from statistics import mean

from block_baseline_example import sample_paths
from spread_rollout_example import generate_spread_path


def measure_spreads(spreads: list[int]) -> tuple[float, float]:
    changes = [
        abs(current - previous)
        for previous, current in zip(spreads, spreads[1:])
    ]
    return mean(spreads), mean(changes)


def main() -> None:
    training = [2, 2, 4, 2, 2, 6]
    validation = [2, 2, 4, 2, 4, 6]

    starting_history = (validation[0], validation[1])
    held_out = validation[2:]
    steps = len(held_out)

    [baseline] = sample_paths(training, window_size=steps, num_paths=1, seed=42)
    rollout, fallback_steps = generate_spread_path(
        training, starting_history, steps=steps, seed=42
    )
    generated = rollout[2:]

    assert len(baseline) == len(generated) == len(held_out) == 4

    for label, spreads in [
        ("Held-out", held_out),
        ("Block baseline", baseline),
        ("Spread model", generated),
    ]:
        mean_spread, mean_change = measure_spreads(spreads)
        print(
            f"{label}: {spreads} | mean spread {mean_spread:.2f}¢"
            f" | mean absolute change {mean_change:.2f}¢"
        )

    print(f"Spread model fallback: {fallback_steps}/{steps} steps")


if __name__ == "__main__":
    main()