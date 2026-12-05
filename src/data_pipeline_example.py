from csv import reader

from chronological_split_example import make_windows
from resampling_example import sample_seconds


def main() -> None:
    csv_rows = [
        "0,A",
        "700,B",
        "1700,C",
        "3500,D",
        "4500,E",
    ]
    updates = [(int(time_ms), book) for time_ms, book in reader(csv_rows)]

    cutoff_ms = 3000
    training_updates = [update for update in updates if update[0] < cutoff_ms]
    validation_updates = [update for update in updates if update[0] >= cutoff_ms]

    training_samples = list(
        sample_seconds(training_updates, range(0, cutoff_ms, 1000))
    )
    validation_samples = list(
        sample_seconds(validation_updates, range(cutoff_ms, 6000, 1000))
    )

    assert training_samples == [(0, "A"), (1000, "B"), (2000, "C")]
    assert validation_samples == [(3000, None), (4000, "D"), (5000, "E")]

    training_times = [time_ms for time_ms, book in training_samples if book is not None]
    validation_times = [
        time_ms for time_ms, book in validation_samples if book is not None
    ]

    training_windows = make_windows(training_times, size=2)
    validation_windows = make_windows(validation_times, size=2)

    assert training_windows == [[0, 1000], [1000, 2000]]
    assert validation_windows == [[4000, 5000]]

    print(f"Training samples:   {training_samples}")
    print(f"Validation samples: {validation_samples}")
    print(f"Training windows:   {training_windows}")
    print(f"Validation windows: {validation_windows}")


if __name__ == "__main__":
    main()