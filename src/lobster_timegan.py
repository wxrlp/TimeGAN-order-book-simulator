"""Connects Level 10 window features to the TimeGAN training smoke test."""

from collections import Counter
from collections.abc import Callable

import torch
from torch import Tensor

from book_validation_example import Book, book_problems
from lobster_features import FEATURE_COUNT, decode_book
from lobster_sampling import Snapshot
from lobster_windows import FeatureScaler, make_book_windows
from timegan_smoke_test import TimeGAN, train_smoke


def make_mid_move_loss(
    training: Tensor, scaler: FeatureScaler, *, weight: float
) -> Callable[[Tensor, Tensor], Tensor]:
    """Compares the distribution of signed one-second midpoint changes."""
    def sorted_moves(windows: Tensor) -> Tensor:
        # The training minima cancel when taking differences between adjacent seconds.
        bid_change = windows[..., 0].diff(dim=1) * scaler.scale[0]
        spread_change = windows[..., 1].diff(dim=1) * scaler.scale[1]
        return (bid_change + spread_change / 2).flatten().sort().values

    scale = sorted_moves(training).detach().square().mean().sqrt().clamp_min(1)

    def loss(generated: Tensor, batch: Tensor) -> Tensor:
        # Sorting compares like-sized moves without pairing unrelated training and generated paths.
        reference = sorted_moves(batch).detach()
        return weight * (sorted_moves(generated) - reference).abs().mean() / scale

    return loss


def generate_features(
    model: TimeGAN,
    scaler: FeatureScaler,
    *,
    windows: int,
    length: int,
    seed: int | None = None,
) -> Tensor:
    """Samples TimeGAN and converts the output back to LOBSTER feature units."""
    model.eval()
    with torch.no_grad():
        device = scaler.minimum.device
        rng = None if seed is None else torch.Generator(device=device).manual_seed(seed)
        noise = torch.rand(windows, length, FEATURE_COUNT, device=device, generator=rng)
        return scaler.inverse_transform(model.generate(noise))


def check_feature_row(row: Tensor, *, anchor_price: int) -> tuple[Book | None, list[str]]:
    """Decodes a row and reports any book rules it breaks."""
    if not torch.isfinite(row).all():
        return None, ["Nonfinite features"]

    # A level count like 2.4 becomes 2. Keep the decoded prices as they are for the audit.
    integers = tuple(round(value) for value in row.tolist())
    try:
        book = decode_book(integers, anchor_price=anchor_price)
    except ValueError as error:
        return None, [str(error)]

    problems = book_problems(book)
    if any(price <= 0 for side in book.values() for price, _ in side):
        problems.append("Every price must be positive")
    return book, problems


def audit_generated(features: Tensor, *, anchor_price: int) -> Counter[str]:
    """Counts invalid rows and the rules they break after rounding to integers."""
    counts: Counter[str] = Counter()

    for row in features.reshape(-1, FEATURE_COUNT):
        counts["total"] += 1
        _, problems = check_feature_row(row, anchor_price=anchor_price)
        if problems:
            counts["invalid"] += 1
            counts.update(problems)

    return counts


def main() -> None:
    """Checks the 42-feature path using a sequence with changing occupied depth."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    anchor_price = 1_000_000
    samples: list[Snapshot] = []

    for second in range(13):
        bid = anchor_price + 100 * second
        ask = bid + 100 * (2 + second % 3)
        bids = [(bid, 80 + second), (bid - 100, 40)]
        if second % 2:
            bids.append((bid - 300, 60))
        samples.append((second, {"bids": bids, "asks": [(ask, 90), (ask + 200, 50)]}))

    training = make_book_windows(samples, length=6, anchor_price=anchor_price)
    assert training.shape == (8, 6, FEATURE_COUNT)
    scaler = FeatureScaler.fit(training)
    model = TimeGAN(feature_count=FEATURE_COUNT)
    train_smoke(model, scaler.transform(training))

    generated = generate_features(model, scaler, windows=8, length=6)
    assert generated.shape == training.shape
    assert torch.isfinite(generated).all()

    audit = audit_generated(generated, anchor_price=anchor_price)
    assert audit["total"] == 48
    assert audit["invalid"] < audit["total"]

    print(f"Generated feature shape: {tuple(generated.shape)}")
    print(f"Valid snapshots: {audit['total'] - audit['invalid']}/{audit['total']}")
    for problem, count in audit.items():
        if problem not in {"total", "invalid"}:
            print(f"{problem}: {count}")


if __name__ == "__main__":
    main()
