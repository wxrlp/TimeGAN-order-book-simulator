from block_baseline_example import sample_paths
from book_validation_example import Book, book_problems


def main() -> None:
    books: list[Book] = [
        {"bids": [(10000, 120), (9999, 80)], "asks": [(10002, 90), (10003, 150)]},
        {"bids": [(10000, 70), (9999, 80)], "asks": [(10002, 90), (10003, 150)]},
        {"bids": [(10000, 70), (9999, 80)], "asks": [(10003, 150), (10004, 60)]},
    ]

    indices = list(range(len(books)))
    paths = sample_paths(indices, window_size=2, num_paths=3, seed=42)

    total_snapshots = 0
    invalid_snapshots = 0

    for path_number, path in enumerate(paths, start=1):
        print(f"Path {path_number}: {path}")

        for index in path:
            total_snapshots += 1
            problems = book_problems(books[index])

            if problems:
                invalid_snapshots += 1
                for problem in problems:
                    print(f"  Snapshot {index}: {problem}")

    invalid_rate = invalid_snapshots / total_snapshots
    assert (invalid_snapshots, total_snapshots) == (0, 6)

    print(f"Invalid snapshots: {invalid_snapshots}/{total_snapshots} ({invalid_rate:.1%})")


if __name__ == "__main__":
    main()