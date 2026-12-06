"""Saves the model and the preprocessing needed to reproduce its output."""

from dataclasses import dataclass
from pathlib import Path

import torch

from lobster_windows import FeatureScaler
from timegan_smoke_test import TimeGAN


@dataclass
class LoadedCheckpoint:
    model: TimeGAN
    scaler: FeatureScaler
    anchor_price: int
    settings: dict


def save_checkpoint(
    path: Path,
    model: TimeGAN,
    scaler: FeatureScaler,
    *,
    anchor_price: int,
    settings: dict,
) -> None:
    """Stores a trained model and its input scale in a new checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as destination:
        torch.save(
            {
                "version": 1,
                "model": model.state_dict(),
                "minimum": scaler.minimum,
                "scale": scaler.scale,
                "anchor_price": anchor_price,
                "settings": settings,
            },
            destination,
        )


def load_checkpoint(path: Path) -> LoadedCheckpoint:
    """Restores the weights and scaler on CPU for generation."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    model = TimeGAN(feature_count=checkpoint["minimum"].numel())
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return LoadedCheckpoint(
        model,
        FeatureScaler(checkpoint["minimum"], checkpoint["scale"]),
        checkpoint["anchor_price"],
        checkpoint["settings"],
    )
