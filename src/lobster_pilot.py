"""Runs a short CPU TimeGAN pilot on a local pair of LOBSTER CSVs."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from lobster_evaluation import print_comparison
from lobster_features import FEATURE_COUNT
from lobster_reader import read_snapshots
from lobster_sampling import Snapshot, sample_session
from lobster_timegan import audit_generated, generate_features
from lobster_windows import FeatureScaler, make_book_windows
from timegan_smoke_test import TimeGAN, train_smoke


def load_interval(
    message_path: Path, book_path: Path, start: int, stop: int
) -> list[Snapshot]:
    """Reads one interval with its own sampling state."""
    with message_path.open(newline="") as messages, book_path.open(newline="") as books:
        return list(
            sample_session(
                read_snapshots(messages, books), start_second=start, stop_second=stop
            )
        )


def run_pilot(args: argparse.Namespace) -> None:
    """Fits on the earlier interval and checks a later interval and fresh draws."""
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    training = load_interval(args.messages, args.orderbook, args.start, args.cutoff)
    validation = load_interval(args.messages, args.orderbook, args.cutoff, args.stop)
    if not training or not validation:
        raise ValueError("Both intervals must contain sampled books")

    # Uses the first training bid as the price reference for both splits
    anchor = training[0][1]["bids"][0][0]
    options = {"length": args.length, "anchor_price": anchor}
    training_windows = make_book_windows(training, **options)
    validation_windows = make_book_windows(validation, **options)
    if len(training_windows) < 2 or len(validation_windows) == 0:
        raise ValueError("Need at least two training windows and one validation window")

    scaler = FeatureScaler.fit(training_windows)
    training_scaled = scaler.transform(training_windows)
    validation_scaled = scaler.transform(validation_windows)
    print(f"Training windows: {len(training_scaled)}")
    print(f"Validation windows: {len(validation_scaled)}")

    model = TimeGAN(feature_count=FEATURE_COUNT)
    started = perf_counter()
    train_smoke(model, training_scaled)
    print(f"Training time on CPU: {perf_counter() - started:.3f}s")

    model.eval()
    with torch.no_grad():
        reconstructed = model.recovery(model.encoder(validation_scaled))
        error = F.mse_loss(reconstructed, validation_scaled).item()
    print(f"Validation reconstruction MSE: {error:.6f}")

    # Generates the same number of windows as the validation interval contains
    generated = generate_features(
        model, scaler, windows=len(validation_scaled), length=args.length
    )
    audit = audit_generated(generated, anchor_price=anchor)
    total = audit.pop("total")
    invalid = audit.pop("invalid", 0)
    print(f"Valid generated snapshots: {total - invalid}/{total}")
    for reason, count in audit.items():
        print(f"  {reason}: {count}")

    print_comparison(training_windows, validation_windows, generated, anchor_price=anchor, seed=args.seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", type=Path)
    parser.add_argument("orderbook", type=Path)
    parser.add_argument("--start", type=int, required=True, help="Training start, seconds since midnight")
    parser.add_argument("--cutoff", type=int, required=True, help="Validation start, seconds since midnight")
    parser.add_argument("--stop", type=int, required=True, help="Exclusive end, seconds since midnight")
    parser.add_argument("--length", type=int, default=6, help="Snapshots per window")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 <= args.start < args.cutoff < args.stop <= 86_400:
        parser.error("Expected 0 <= start < cutoff < stop <= 86400")
    if args.length < 2:
        parser.error("Window length must be at least two")
    try:
        run_pilot(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
