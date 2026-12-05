"""Compares replayed and generated book windows using the same measurements."""

from dataclasses import dataclass
from itertools import pairwise
from random import Random
from statistics import mean

from torch import Tensor

from book_validation_example import Book
from lobster_timegan import check_feature_row


RAW_UNITS_PER_CENT = 100


@dataclass(frozen=True)
class WindowSummary:
    valid_windows: int
    total_windows: int
    spread_cents: float | None
    mid_move_cents: float | None
    depth_shares: float | None


def sample_training_blocks(training_windows: Tensor, *, count: int, seed: int) -> Tensor:
    """Replays whole training windows, with replacement."""
    indices = Random(seed).choices(range(len(training_windows)), k=count)
    return training_windows[indices]


def summarize_windows(windows: Tensor, *, anchor_price: int) -> WindowSummary:
    """Measures spread, midpoint movement and total visible depth on valid windows."""
    spreads = []
    moves = []
    depths = []
    valid_windows = 0

    for window in windows:
        books: list[Book] = []
        for row in window:
            book, problems = check_feature_row(row, anchor_price=anchor_price)
            if book is None or problems:
                break
            books.append(book)

        # If the middle book is invalid, skipping just that row would turn two seconds into one.
        if len(books) != len(window):
            continue

        valid_windows += 1
        midpoints = []
        for book in books:
            bid = book["bids"][0][0]
            ask = book["asks"][0][0]
            spreads.append((ask - bid) / RAW_UNITS_PER_CENT)
            midpoints.append((bid + ask) / (2 * RAW_UNITS_PER_CENT))
            depths.append(sum(shares for side in book.values() for _, shares in side))

        moves.extend(abs(current - previous) for previous, current in pairwise(midpoints))

    return WindowSummary(
        valid_windows,
        len(windows),
        mean(spreads) if spreads else None,
        mean(moves) if moves else None,
        mean(depths) if depths else None,
    )


def print_comparison(
    training: Tensor, validation: Tensor, generated: Tensor, *, anchor_price: int, seed: int
) -> None:
    """Prints one row per source using the validation window count and horizon."""
    if generated.shape != validation.shape or training.shape[1:] != validation.shape[1:]:
        raise ValueError("Comparison needs the same window length and feature count")

    baseline = sample_training_blocks(training, count=len(validation), seed=seed)
    print("Source | Valid windows | Mean spread | Mean absolute mid move | Mean total depth")
    for label, windows in [
        ("Validation", validation),
        ("Block baseline", baseline),
        ("TimeGAN", generated),
    ]:
        summary = summarize_windows(windows, anchor_price=anchor_price)
        coverage = f"{summary.valid_windows}/{summary.total_windows}"
        if summary.spread_cents is None or summary.mid_move_cents is None or summary.depth_shares is None:
            print(f"{label} | {coverage} | unavailable")
        else:
            print(
                f"{label} | {coverage} | {summary.spread_cents:.2f}¢"
                f" | {summary.mid_move_cents:.2f}¢ | {summary.depth_shares:.1f} shares"
            )
