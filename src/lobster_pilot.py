"""Runs a short CPU TimeGAN pilot on a local pair of LOBSTER CSVs."""

import argparse
import platform
import resource
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from lobster_checkpoint import load_checkpoint, save_checkpoint
from lobster_depth_evaluation import evaluate_depth
from lobster_evaluation import print_comparison, sample_training_blocks
from lobster_features import FEATURE_COUNT
from lobster_noise_trace import print_noise_trace
from lobster_reader import read_snapshots
from lobster_sampling import Snapshot, sample_session
from lobster_timegan import audit_generated, generate_features, make_mid_move_loss
from lobster_windows import FeatureScaler, make_book_windows
from timegan_smoke_test import TimeGAN, train_timegan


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
    eval_start = args.evaluation_start if args.evaluation_start is not None else args.cutoff
    validation = load_interval(args.messages, args.orderbook, eval_start, args.stop)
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
    print(f"{args.reference_label} windows: {len(validation_scaled)}")
    batch_size = min(args.batch_size or len(training_scaled), len(training_scaled))
    print(f"Windows per training update: {batch_size}")
    print(f"Joint learning rate: {args.joint_learning_rate:g}")

    model = TimeGAN(feature_count=FEATURE_COUNT)
    print(
        f"Training updates: {args.reconstruction_steps} reconstruction, "
        f"{args.supervisor_steps} supervisor, {args.joint_steps} joint rounds"
    )
    if args.freeze_autoencoder:
        print("Encoder and recovery frozen during joint training")
    if args.mid_move_weight:
        print(f"Mid-price move loss weight: {args.mid_move_weight:g}")
    mid_move_loss = (
        make_mid_move_loss(training_scaled, scaler, weight=args.mid_move_weight)
        if args.mid_move_weight else None
    )

    def trace_checkpoint(phase: str, step: int) -> None:
        # Reuses the same noise at every checkpoint so we're comparing the weights.
        print(f"Training checkpoint: {phase} {step}")
        print_noise_trace(model, validation_scaled, scaler, seed=args.seed)

    started = perf_counter()
    train_timegan(
        model,
        training_scaled,
        reconstruction_steps=args.reconstruction_steps,
        supervisor_steps=args.supervisor_steps,
        joint_steps=args.joint_steps,
        joint_learning_rate=args.joint_learning_rate,
        batch_size=args.batch_size,
        batch_seed=args.seed,
        freeze_autoencoder=args.freeze_autoencoder,
        generator_penalty=mid_move_loss,
        on_checkpoint=trace_checkpoint if args.trace_training else None,
    )
    timing_label = "Training and tracing time" if args.trace_training else "Training time"
    training_seconds = perf_counter() - started
    print(f"{timing_label} on CPU: {training_seconds:.3f}s")
    # macOS reports bytes. Linux reports KiB for the same process-wide high-water mark.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak_rss / (1024**2 if platform.system() == "Darwin" else 1024)
    print(f"Peak process RSS through training: {peak_mib:.1f} MiB")
    print(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    model.eval()
    with torch.no_grad():
        reconstructed = model.recovery(model.encoder(validation_scaled))
        error = F.mse_loss(reconstructed, validation_scaled).item()
    print(f"{args.reference_label} reconstruction MSE: {error:.6f}")

    noise_seeds = args.noise_seeds or [args.seed]
    restored = None
    if args.checkpoint is not None:
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        settings.update(
            noise_seeds=noise_seeds, evaluation_start=eval_start,
            python=platform.python_version(), pytorch=str(torch.__version__),
            platform=platform.platform(), training_seconds=training_seconds, peak_process_mib=peak_mib,
        )
        save_checkpoint(args.checkpoint, model, scaler, anchor_price=anchor, settings=settings)
        restored = load_checkpoint(args.checkpoint)

    for noise_seed in noise_seeds:
        # Changes the noise without retraining or drawing a different block baseline.
        print(f"Training seed: {args.seed} | Noise seed: {noise_seed}")
        generation_started = perf_counter()
        generated = generate_features(
            model, scaler, windows=len(validation_scaled), length=args.length, seed=noise_seed
        )
        generation_seconds = perf_counter() - generation_started
        snapshots_per_second = generated.shape[0] * generated.shape[1] / generation_seconds
        print(f"Feature generation: {generation_seconds:.4f}s ({snapshots_per_second:,.0f} snapshots/s)")
        if restored is not None:
            replay = generate_features(
                restored.model, restored.scaler, windows=len(validation_scaled),
                length=restored.settings["length"], seed=noise_seed,
            )
            if restored.anchor_price != anchor or not torch.equal(generated, replay):
                raise ValueError("Reloaded checkpoint did not reproduce generated features")
            print(f"Checkpoint reload reproduced generated features exactly: {args.checkpoint}")
        audit = audit_generated(generated, anchor_price=anchor)
        total = audit.pop("total")
        invalid = audit.pop("invalid", 0)
        print(f"Valid generated snapshots: {total - invalid}/{total}")
        for reason, count in audit.items():
            print(f"  {reason}: {count}")

        print_comparison(
            training_windows, validation_windows, generated, anchor_price=anchor,
            seed=noise_seeds[0], reference_label=args.reference_label,
        )
        if args.depth_ssim or args.depth_dir is not None:
            baseline = sample_training_blocks(training_windows, count=len(validation_windows), seed=noise_seeds[0])
            depth_dir = args.depth_dir / f"noise_{noise_seed}" if args.depth_dir is not None else None
            evaluate_depth(
                training_windows, validation_windows, baseline, generated, anchor_price=anchor,
                output_dir=depth_dir, reference_label=args.reference_label,
            )
        if args.trace_noise:
            print_noise_trace(model, validation_scaled, scaler, seed=noise_seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", type=Path)
    parser.add_argument("orderbook", type=Path)
    parser.add_argument("--start", type=int, required=True, help="Training start, seconds since midnight")
    parser.add_argument("--cutoff", type=int, required=True, help="Exclusive training end, seconds since midnight")
    parser.add_argument("--evaluation-start", type=int, help="Evaluation start (defaults to the cutoff)")
    parser.add_argument("--reference-label", default="Validation")
    parser.add_argument("--stop", type=int, required=True, help="Exclusive end, seconds since midnight")
    parser.add_argument("--length", type=int, default=6, help="Snapshots per window")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-seeds", type=int, nargs="+", help="Evaluate several noise draws per fit")
    parser.add_argument("--trace-noise", action="store_true", help="Report variation after each generator stage")
    parser.add_argument("--trace-training", action="store_true", help="Measure variation at training checkpoints")
    parser.add_argument("--reconstruction-steps", type=int, default=8)
    parser.add_argument("--supervisor-steps", type=int, default=4)
    parser.add_argument("--joint-steps", type=int, default=4)
    parser.add_argument("--joint-learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, help="Random training windows per update")
    parser.add_argument("--checkpoint", type=Path, help="Save a new checkpoint and verify it reloads")
    parser.add_argument("--depth-dir", type=Path, help="Save depth heatmaps and report SSIM")
    parser.add_argument("--depth-ssim", action="store_true", help="Report depth SSIM")
    parser.add_argument("--mid-move-weight", type=float, default=0, help="Weight of the midpoint-change loss")
    parser.add_argument(
        "--freeze-autoencoder", action="store_true",
        help="Keep pretrained encoder and recovery weights fixed during joint training",
    )
    args = parser.parse_args()

    eval_start = args.evaluation_start if args.evaluation_start is not None else args.cutoff
    if not 0 <= args.start < args.cutoff <= eval_start < args.stop <= 86_400:
        parser.error("Expected 0 <= start < cutoff <= evaluation start < stop <= 86400")
    if args.length < 2:
        parser.error("Window length must be at least two")
    if (args.depth_ssim or args.depth_dir is not None) and args.length < 3:
        parser.error("Depth SSIM needs at least three snapshots per window")
    if args.batch_size is not None and args.batch_size < 2:
        parser.error("A minibatch needs at least two windows")
    if not isfinite(args.joint_learning_rate) or args.joint_learning_rate <= 0:
        parser.error("Joint learning rate must be finite and positive")
    if not isfinite(args.mid_move_weight) or args.mid_move_weight < 0:
        parser.error("Mid-price move weight must be finite and nonnegative")
    if min(args.reconstruction_steps, args.supervisor_steps, args.joint_steps) < 1:
        parser.error("Each training stage needs at least one update")
    try:
        run_pilot(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
