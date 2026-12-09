"""Measures how much different noise windows vary between TimeGAN stages."""

import torch
from torch import Tensor

from lobster_evaluation import RAW_UNITS_PER_CENT
from lobster_windows import FeatureScaler
from timegan_smoke_test import TimeGAN


def mean_window_std(windows: Tensor) -> float:
    """Compares different windows at the same second and feature."""
    return windows.double().std(dim=0, unbiased=False).mean().item()


@torch.no_grad()
def print_noise_trace(
    model: TimeGAN, validation: Tensor, scaler: FeatureScaler, *, seed: int
) -> None:
    """Traces noise through generation and uses validation as a reference."""
    rng = torch.Generator(device=validation.device).manual_seed(seed)
    noise = torch.rand(
        validation.shape, dtype=validation.dtype, device=validation.device, generator=rng
    )
    generated = model.generator(noise)
    supervised = model.supervisor(generated)
    recovered = model.recovery(supervised)

    real_latent = model.encoder(validation)
    real_supervised = model.supervisor(real_latent)
    reconstructed = model.recovery(real_latent)
    print("Noise trace | Mean across-window standard deviation")
    for label, values in [
        ("Noise", noise),
        ("Generator output", generated),
        ("Supervisor output on generated states", supervised),
        ("Recovery output on generated states", recovered),
        ("Encoder output on validation", real_latent),
        ("Supervisor output on validation states", real_supervised),
        ("Recovery output on encoded validation", reconstructed),
        ("Validation features", validation),
    ]:
        print(f"  {label}: {mean_window_std(values):.8g}")

    print("Mid-price path dispersion before integer rounding:")
    for label, scaled in [("Generated", recovered), ("Validation", validation)]:
        # The midpoint relative to the price anchor is the bid offset plus half the spread.
        raw = scaler.inverse_transform(scaled.double())
        midpoints = (raw[..., 0] + raw[..., 1] / 2) / RAW_UNITS_PER_CENT
        relative = midpoints[:, 1:] - midpoints[:, :1]
        print(f"  {label}: {mean_window_std(relative):.8g} cents")
