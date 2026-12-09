"""Compares replayed and generated book windows using the same measurements."""

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import log
from random import Random
from statistics import correlation, mean, pstdev, quantiles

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
    path_dispersion_cents: float | None


def sample_training_blocks(training_windows: Tensor, *, count: int, seed: int) -> Tensor:
    """Replays whole training windows, with replacement."""
    indices = Random(seed).choices(range(len(training_windows)), k=count)
    return training_windows[indices]


def valid_book_windows(windows: Tensor, *, anchor_price: int) -> Iterator[list[Book]]:
    """Keeps a window only when every snapshot passes the book checks."""
    for window in windows:
        books: list[Book] = []
        for row in window:
            book, problems = check_feature_row(row, anchor_price=anchor_price)
            if book is None or problems:
                break
            books.append(book)

        # If the middle book is invalid, skipping just that row would turn two seconds into one.
        if len(books) == len(window):
            yield books


def summarize_windows(windows: Tensor, *, anchor_price: int) -> WindowSummary:
    """Measures spread, midpoint movement and total visible depth on valid windows."""
    spreads = []
    moves = []
    depths = []
    relative_paths = []
    valid_windows = 0

    for books in valid_book_windows(windows, anchor_price=anchor_price):
        valid_windows += 1
        midpoints = []
        for book in books:
            bid = book["bids"][0][0]
            ask = book["asks"][0][0]
            spreads.append((ask - bid) / RAW_UNITS_PER_CENT)
            midpoints.append((bid + ask) / (2 * RAW_UNITS_PER_CENT))
            depths.append(sum(shares for side in book.values() for _, shares in side))

        moves.extend(abs(current - previous) for previous, current in pairwise(midpoints))
        # Starts each path at zero so a different starting price doesn't count as a different move.
        relative_paths.append([midpoint - midpoints[0] for midpoint in midpoints[1:]])

    dispersion = None
    if len(relative_paths) >= 2 and relative_paths[0]:
        dispersion = mean(pstdev(at_second) for at_second in zip(*relative_paths, strict=True))

    return WindowSummary(
        valid_windows,
        len(windows),
        mean(spreads) if spreads else None,
        mean(moves) if moves else None,
        mean(depths) if depths else None,
        dispersion,
    )


def window_distributions(
    windows: Tensor, *, anchor_price: int
) -> tuple[list[int], list[list[float]]]:
    """Collects raw spreads and keeps one-second log returns grouped by window."""
    spreads = []
    returns = []
    for books in valid_book_windows(windows, anchor_price=anchor_price):
        midpoints = []
        for book in books:
            bid, ask = book["bids"][0][0], book["asks"][0][0]
            spreads.append(ask - bid)
            midpoints.append((bid + ask) / 2)
        returns.append([log(right / left) for left, right in pairwise(midpoints)])
    return spreads, returns


def histogram_edges(training: list[float]) -> list[float]:
    """Uses training deciles as shared cut points, with open-ended tails."""
    return sorted(set(quantiles(training, n=10, method="inclusive"))) if len(training) > 1 else []


def histogram_kl(reference: list[float], candidate: list[float], edges: list[float]) -> float | None:
    """Measures KL(reference || candidate) in nats using shared smoothed bins."""
    if not reference or not candidate:
        return None
    probabilities = []
    for values in (reference, candidate):
        # Half an observation per bin keeps an empty candidate bin from making KL infinite.
        counts = [0.5] * (len(edges) + 1)
        for value in values:
            counts[bisect_right(edges, value)] += 1
        total = sum(counts)
        probabilities.append([count / total for count in counts])
    reference_probs, candidate_probs = probabilities
    return sum(p * log(p / q) for p, q in zip(reference_probs, candidate_probs, strict=True))


def absolute_return_correlation(windows: list[list[float]], *, lag: int) -> float | None:
    """Measures persistence of return magnitude using pairs within the same window."""
    left = []
    right = []
    for returns in windows:
        magnitudes = [abs(value) for value in returns]
        left.extend(magnitudes[:-lag])
        right.extend(magnitudes[lag:])
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    return correlation(left, right)


def print_distribution_comparison(
    training: Tensor, sources: list[tuple[str, Tensor]], *, anchor_price: int
) -> None:
    """Uses training-only bins and compares each source with the first source."""
    training_spreads, training_returns = window_distributions(training, anchor_price=anchor_price)
    spread_edges = histogram_edges(training_spreads)
    return_edges = histogram_edges([value for window in training_returns for value in window])

    print("Source | Spread KL | Log return KL | Absolute return correlation (lag 1 / 2)")
    for index, (label, windows) in enumerate(sources):
        spreads, return_windows = window_distributions(windows, anchor_price=anchor_price)
        returns = [value for window in return_windows for value in window]
        if index == 0:
            reference_spreads, reference_returns = spreads, returns
        measures = [
            histogram_kl(reference_spreads, spreads, spread_edges),
            histogram_kl(reference_returns, returns, return_edges),
            absolute_return_correlation(return_windows, lag=1),
            absolute_return_correlation(return_windows, lag=2),
        ]
        spread_kl, return_kl, lag_one, lag_two = [
            f"{value:.4f}" if value is not None else "unavailable" for value in measures
        ]
        print(f"{label} | {spread_kl} | {return_kl} | {lag_one} / {lag_two}")


def print_comparison(
    training: Tensor, validation: Tensor, generated: Tensor, *, anchor_price: int, seed: int,
    reference_label: str = "Validation",
) -> None:
    """Prints one row per source using the validation window count and horizon."""
    if generated.shape != validation.shape or training.shape[1:] != validation.shape[1:]:
        raise ValueError("Comparison needs the same window length and feature count")

    baseline = sample_training_blocks(training, count=len(validation), seed=seed)
    sources = [
        (reference_label, validation),
        ("Block baseline", baseline),
        ("TimeGAN", generated),
    ]
    print("Source | Valid windows | Mean spread | Mean absolute mid move | Mean total depth | Path dispersion")
    for label, windows in sources:
        summary = summarize_windows(windows, anchor_price=anchor_price)
        coverage = f"{summary.valid_windows}/{summary.total_windows}"
        if summary.spread_cents is None or summary.mid_move_cents is None or summary.depth_shares is None:
            print(f"{label} | {coverage} | unavailable")
        else:
            dispersion = summary.path_dispersion_cents
            dispersion_text = f"{dispersion:.3f}¢" if dispersion is not None else "unavailable"
            print(
                f"{label} | {coverage} | {summary.spread_cents:.2f}¢"
                f" | {summary.mid_move_cents:.2f}¢ | {summary.depth_shares:.1f} shares"
                f" | {dispersion_text}"
            )
    print_distribution_comparison(training, sources, anchor_price=anchor_price)
