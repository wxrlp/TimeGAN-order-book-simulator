"""Summarises a local pair of LOBSTER CSVs before choosing pilot intervals."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path

from book_validation_example import book_problems
from lobster_reader import NANOSECONDS_PER_SECOND, read_snapshots


def audit_files(message_path: Path, book_path: Path) -> None:
    """Checks the full pair and reports time coverage, depth and invalid books."""
    depth_counts: Counter[tuple[int, int]] = Counter()
    problems: Counter[str] = Counter()
    first_time = last_time = None
    total = invalid = 0

    with message_path.open(newline="") as messages, book_path.open(newline="") as books:
        for time_ns, book in read_snapshots(messages, books):
            if first_time is None:
                first_time = time_ns
            last_time = time_ns
            total += 1
            depth_counts[len(book["bids"]), len(book["asks"])] += 1

            # An invalid book can break more than one rule, but only counts once here.
            issues = book_problems(book)
            if issues:
                invalid += 1
                problems.update(issues)

    if first_time is None or last_time is None:
        raise ValueError("The files contain no snapshots")

    print(f"Paired rows: {total:,}")
    print(f"First timestamp (ns since midnight): {first_time}")
    print(f"Last timestamp (ns since midnight): {last_time}")
    print(f"Whole seconds containing first and last events: "
          f"{first_time // NANOSECONDS_PER_SECOND} to {last_time // NANOSECONDS_PER_SECOND}")
    print(f"Invalid snapshots: {invalid:,}/{total:,}")
    for issue, count in problems.items():
        print(f"  {issue}: {count:,}")
    print("Occupied levels (bids, asks):")
    for depth, count in sorted(depth_counts.items()):
        print(f"  {depth}: {count:,}")

    for path in (message_path, book_path):
        with path.open("rb") as source:
            checksum = file_digest(source, "sha256").hexdigest()
        print(f"SHA-256 {path.name}: {checksum}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", type=Path)
    parser.add_argument("orderbook", type=Path)
    args = parser.parse_args()
    try:
        audit_files(args.messages, args.orderbook)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
