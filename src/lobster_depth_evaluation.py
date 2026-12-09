"""Compares depth surfaces by occupied price rank and elapsed second.

Local SSIM follows Wang et al. (2004) with uniform 3 by 3 patches for these
short windows. https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf
"""

from math import log1p
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from lobster_features import LEVELS
from lobster_timegan import check_feature_row


def depth_surfaces(windows: Tensor, *, anchor_price: int) -> tuple[Tensor, Tensor]:
    """Makes (window, side, rank, second) surfaces and a mask of valid windows."""
    depth = torch.zeros((len(windows), 2, LEVELS, windows.shape[1]), dtype=torch.float64)
    valid = torch.ones(len(windows), dtype=torch.bool)
    for index, window in enumerate(windows):
        for second, row in enumerate(window):
            book, problems = check_feature_row(row, anchor_price=anchor_price)
            if book is None or problems:
                valid[index] = False
                break
            for side, name in enumerate(("bids", "asks")):
                shares = [quantity for _, quantity in book[name]]
                depth[index, side, :len(shares), second] = torch.tensor(shares)
    return depth, valid


def depth_ssim(reference: Tensor, candidate: Tensor) -> Tensor:
    """Computes mean local SSIM per window on surfaces scaled to [0, 1]."""
    # A 3 by 3 patch fits the six-second pilot. Each side is scored separately.
    def local_mean(surface: Tensor) -> Tensor:
        return F.avg_pool2d(surface, kernel_size=3, stride=1)

    ref_mean, candidate_mean = local_mean(reference), local_mean(candidate)
    ref_var = (local_mean(reference.square()) - ref_mean.square()).clamp_min(0)
    candidate_var = (local_mean(candidate.square()) - candidate_mean.square()).clamp_min(0)
    covariance = local_mean(reference * candidate) - ref_mean * candidate_mean
    c1, c2 = 0.01**2, 0.03**2
    local_scores = (
        (2 * ref_mean * candidate_mean + c1) * (2 * covariance + c2)
        / ((ref_mean.square() + candidate_mean.square() + c1) * (ref_var + candidate_var + c2))
    )
    return local_scores.mean(dim=(1, 2, 3))


def evaluate_depth(
    training: Tensor,
    reference: Tensor,
    baseline: Tensor,
    generated: Tensor,
    *,
    anchor_price: int,
    output_dir: Path | None,
    reference_label: str,
) -> None:
    """Scores valid pairs and saves four evenly spaced reference-window comparisons."""
    train_depth, train_valid = depth_surfaces(training, anchor_price=anchor_price)
    ceiling = max(1, int(train_depth[train_valid].max().item()))
    depth_sets = [
        depth_surfaces(windows, anchor_price=anchor_price)
        for windows in (reference, baseline, generated)
    ]
    scaled = [depth.clamp_max(ceiling).log1p() / log1p(ceiling) for depth, _ in depth_sets]
    ref_valid = depth_sets[0][1]
    for label, features, (_, valid) in zip(
        ("Block baseline", "TimeGAN"), scaled[1:], depth_sets[1:], strict=True
    ):
        paired = ref_valid & valid
        count = int(paired.sum().item())
        score = f"{depth_ssim(scaled[0][paired], features[paired]).mean().item():.4f}" if count else "unavailable"
        print(f"{label} depth SSIM: {score} ({count}/{len(reference)} valid pairs)")

    if output_dir is None:
        return

    # The colour scale comes from training. Dark empty slots represent zero shares.
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Depth scale: log(1 + shares), clipped at training maximum {ceiling} shares")
    indices = sorted({round(i * (len(reference) - 1) / 3) for i in range(4)})
    for index in indices:
        figure, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained", sharey=True)
        for column, label in enumerate((reference_label, "Block baseline", "TimeGAN")):
            valid = depth_sets[column][1][index]
            axes[0, column].set_title(label)
            for side, side_name in enumerate(("Bid rank", "Ask rank")):
                axis = axes[side, column]
                if valid:
                    axis.imshow(
                        scaled[column][index, side].tolist(), cmap="viridis",
                        vmin=0, vmax=1, interpolation="nearest", aspect="auto",
                        extent=(-0.5, reference.shape[1] - 0.5, LEVELS + 0.5, 0.5),
                    )
                else:
                    axis.text(0.5, 0.5, "Invalid window", ha="center", transform=axis.transAxes)
                if column == 0:
                    axis.set_ylabel(side_name)
                if side == 1:
                    axis.set_xlabel("Elapsed second")
        scale = ScalarMappable(norm=Normalize(0, 1), cmap="viridis")
        figure.colorbar(scale, ax=axes, label="Normalised log share depth")
        figure.suptitle(f"Depth comparison · window {index + 1}")
        figure.savefig(output_dir / f"depth_window_{index + 1:04d}.png", dpi=150)
        plt.close(figure)
    print(f"Saved {len(indices)} depth comparisons to {output_dir}")
