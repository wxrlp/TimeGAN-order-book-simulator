from random import Random

from chronological_split_example import make_windows


def sample_paths(training_snapshots: list[int], *, window_size: int, num_paths: int, seed: int) -> list[list[int]]:
    """Chooses a random generated window """
    training_windows = make_windows(training_snapshots, size=window_size)
    rng = Random(seed)
    return [rng.choice(training_windows) for _ in range(num_paths)]



def main() -> None:
    training = [0, 1, 2]
    paths = sample_paths(training, window_size=2, num_paths=3, seed=42)
    repeated = sample_paths(training, window_size=2, num_paths=3, seed=42)

    assert paths == repeated
    assert len(paths) == 3
    assert all(path in ([0, 1], [1, 2]) for path in paths)

    print(f"Sampled paths: {paths}")


if __name__ == "__main__":
    main()