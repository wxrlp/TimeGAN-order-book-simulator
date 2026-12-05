"""Builds fixed-length TimeGAN windows and scales them using training data."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from lobster_features import FEATURE_COUNT, encode_book
from lobster_sampling import Snapshot


def make_book_windows(
    samples: Iterable[Snapshot],
    *,
    length: int,
    anchor_price: int,
) -> Tensor:
    """Makes overlapping windows from one session and one split at a time."""
    if length < 2:
        raise ValueError("A window needs at least two snapshots")

    recent: deque[tuple[int, ...]] = deque(maxlen=length)
    windows = []
    previous_second = None

    for second, book in samples:
        if previous_second is not None:
            if second <= previous_second:
                raise ValueError("Expected strictly increasing sample times")
            if second != previous_second + 1:
                # Seconds 2 and 4 aren't neighbours. Start a new window at 4.
                recent.clear()

        recent.append(encode_book(book, anchor_price=anchor_price))
        previous_second = second
        if len(recent) == length:
            windows.append(tuple(recent))

    return torch.tensor(windows, dtype=torch.float32).reshape(
        len(windows), length, FEATURE_COUNT
    )


@dataclass(frozen=True)
class FeatureScaler:
    """Stores the training minimum and range for each feature."""

    minimum: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, training_windows: Tensor) -> "FeatureScaler":
        """Learns scaling from training snapshots across windows and seconds."""
        if (
            training_windows.ndim != 3
            or training_windows.shape[-1] != FEATURE_COUNT
            or training_windows.numel() == 0
        ):
            raise ValueError("Expected nonempty training windows with 42 features")
        if not torch.isfinite(training_windows).all():
            raise ValueError("Training features must be finite")

        minimum = training_windows.amin(dim=(0, 1))
        span = training_windows.amax(dim=(0, 1)) - minimum
        # A channel that's always zero in training still needs a nonzero divisor.
        scale = torch.where(span == 0, torch.ones_like(span), span)
        return cls(minimum, scale)

    def transform(self, windows: Tensor) -> Tensor:
        """Uses the stored training scale on any split."""
        return (windows - self.minimum) / self.scale

    def inverse_transform(self, windows: Tensor) -> Tensor:
        """Converts scaled features back to their original units."""
        return windows * self.scale + self.minimum
