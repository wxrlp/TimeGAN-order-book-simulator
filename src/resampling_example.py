from collections import deque
from collections.abc import Iterable, Iterator


def sample_seconds(
    updates: Iterable[tuple[int, str]], sample_times_ms: Iterable[int]
) -> Iterator[tuple[int, str | None]]:
    """Sample one session using updates and sample times in chronological order."""
    pending = deque(updates)
    # Each update is a pair, like (700, "A"). It means book A becomes visible
    # 700 milliseconds after the start
    latest = None

    for sample_time in sample_times_ms:
        while pending and pending[0][0] <= sample_time:
            # Pending holds the updates we still have yet to process
            # Pending[0][0] gets the timestamp of the first pending update
            # While loop consumes every update whose timestamp is 
            # At or before the current sample time. 

            _, latest = pending.popleft()
            # Removes that update and saves its book label, ex) A, B, C, etc
        yield sample_time, latest
        # Produces one result at a point in time, pauses the function so we can resume later


def main() -> None:
    # Times are milliseconds after 09:30:00. Testing example
    updates = [(700, "A"), (1200, "B"), (3000, "C"), (3200, "D")]
    samples = list(sample_seconds(updates, range(0, 4000, 1000)))

    assert samples == [(0, None), (1000, "A"), (2000, "B"), (3000, "C")]
    for sample_time, book in samples:
        print(f"{sample_time / 1000:.0f}s: {book or 'no snapshot yet'}")


if __name__ == "__main__":
    main()
