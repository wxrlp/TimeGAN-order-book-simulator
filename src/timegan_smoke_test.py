"""Runs a small CPU check of the TimeGAN training and generation stages.

Based on Yoon, Jarrett and van der Schaar (2019), Time-series Generative
Adversarial Networks. Uses fixed-length synthetic windows for the smoke test.
"""

from itertools import chain

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from book_validation_example import Book, book_problems


LEVELS = 10
ANCHOR_CENTS = 10000
FEATURES = 4 * LEVELS


class SequenceNetwork(nn.Module):
    """Runs a GRU over the sequence and produces an output at each step"""

    def __init__(self, inputs: int, outputs: int, *, bounded: bool = True):
        super().__init__()
        self.gru = nn.GRU(inputs, 12, batch_first=True)
        self.output = nn.Linear(12, outputs)
        self.activation = nn.Sigmoid() if bounded else nn.Identity()

    def forward(self, sequence: Tensor) -> Tensor:
        states, _ = self.gru(sequence)
        return self.activation(self.output(states))


class TimeGAN(nn.Module):
    """Holds the five networks used during training and sampling"""

    def __init__(self, feature_count: int = FEATURES):
        super().__init__()
        self.encoder = SequenceNetwork(feature_count, 8) # Compresses 42 book features into 8 latent values
        self.recovery = SequenceNetwork(8, feature_count) # Reconstructs those values back into 42 features
        self.generator = SequenceNetwork(feature_count, 8) # Turns random noise into a sequence of candidate latent states
        self.supervisor = SequenceNetwork(8, 8) # Learns how the latent representation at one second predicts the next
        self.discriminator = SequenceNetwork(8, 1, bounded=False) # Scores whether a latent state looks real or generated, based on what it's already seen

    def generate(self, noise: Tensor) -> Tensor:
        return self.recovery(self.supervisor(self.generator(noise)))
    # Generator takes a squence of random numbers and turns them into latent states.
    # For a one six-second window, the generator takes 42 random numbers per second and outputs 8 latent values per second
    # The supervisor takes that generated sequence, and transforms it into another sequence of 8 latent values per second
    # Its output at one second is compared with the REAL latent state at the NEXT second
    # The recovery takes the supervisor's sequence and turns it back into 42 book features per second


def synthetic_windows() -> Tensor:
    """Makes eight six-second windows with ten levels on each side"""
    windows = []
    for window in range(8):
        rows = []
        for second in range(6):
            # A value of 0.5 puts the bid 10 cents above the anchor
            bid_offset = (window + second) / 20
            spread = (1 + (window + second) % 3) / 10
            gaps = [0.1 + 0.1 * ((level + second) % 2) for level in range(18)]
            shares = [(40 + (window + level + 3 * second) % 40) / 200 for level in range(20)]
            rows.append([bid_offset, spread, *gaps, *shares])
        windows.append(rows)
    return torch.tensor(windows, dtype=torch.float32)


def decode_book(row: Tensor) -> Book:
    """Turns one row of model features into prices and quantities"""
    bid_offset, spread, *depth = row.tolist()
    gaps = depth[: 2 * (LEVELS - 1)]
    quantities = iter(depth[2 * (LEVELS - 1) :])
    bid = ANCHOR_CENTS + round(20 * bid_offset)
    ask = bid + 1 + round(10 * spread)

    bids = [(bid, 1 + round(200 * next(quantities)))]
    asks = [(ask, 1 + round(200 * next(quantities)))]

    # Adding 1 to each gap keeps adjacent price levels at least 1 cent apart
    for bid_gap, ask_gap in zip(gaps[: LEVELS - 1], gaps[LEVELS - 1 :]):
        bid -= 1 + round(10 * bid_gap)
        ask += 1 + round(10 * ask_gap)
        bids.append((bid, 1 + round(200 * next(quantities))))
        asks.append((ask, 1 + round(200 * next(quantities))))
    return {"bids": bids, "asks": asks}


def update(loss: Tensor, optimizer: torch.optim.Optimizer) -> float:
    """Checks the loss before running one optimizer update"""
    if not torch.isfinite(loss):
        raise RuntimeError("Training produced a nonfinite loss")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def temporal_loss(model: TimeGAN, latent: Tensor) -> Tensor:
    """Compares the prediction at each second with the latent state one second later"""
    return F.mse_loss(model.supervisor(latent)[:, :-1], latent[:, 1:])


def adversarial_loss(logits: Tensor, *, real: bool) -> Tensor:
    labels = torch.ones_like(logits) if real else torch.zeros_like(logits)
    return F.binary_cross_entropy_with_logits(logits, labels)


def train_smoke(model: TimeGAN, windows: Tensor) -> None:
    """Runs a few updates in each training stage so we can check the handoffs"""
    embed = torch.optim.Adam(chain(model.encoder.parameters(), model.recovery.parameters()), lr=0.01)
    supervise = torch.optim.Adam(model.supervisor.parameters(), lr=0.01)
    generate = torch.optim.Adam(
        chain(model.generator.parameters(), model.supervisor.parameters()), lr=0.01
    )
    discriminate = torch.optim.Adam(model.discriminator.parameters(), lr=0.01)

    with torch.no_grad():
        before = F.mse_loss(model.recovery(model.encoder(windows)), windows).item()
    for _ in range(8):
        update(F.mse_loss(model.recovery(model.encoder(windows)), windows), embed)
    with torch.no_grad():
        after = F.mse_loss(model.recovery(model.encoder(windows)), windows).item()
    assert after < before, (before, after)

    # The encoder supplies the targets while we teach the supervisor what comes next
    with torch.no_grad():
        latent = model.encoder(windows)
    for _ in range(4):
        supervised = update(temporal_loss(model, latent), supervise)

    for _ in range(4):
        with torch.no_grad():
            latent = model.encoder(windows)
            raw_fake = model.generator(torch.rand_like(windows))
            fake = model.supervisor(raw_fake)
        discriminator_loss = (
            adversarial_loss(model.discriminator(latent), real=True)
            + adversarial_loss(model.discriminator(fake), real=False)
            + adversarial_loss(model.discriminator(raw_fake), real=False)
        )
        d_loss = update(discriminator_loss, discriminate)

        # Gradients pass through the judge and decoder to the generator in this step
        model.discriminator.requires_grad_(False)
        model.recovery.requires_grad_(False)
        raw_fake = model.generator(torch.rand_like(windows))
        fake = model.supervisor(raw_fake)
        recovered = model.recovery(fake)
        mean_gap = (windows.mean(dim=0) - recovered.mean(dim=0)).abs().mean()
        std_gap = (windows.std(dim=0) - recovered.std(dim=0)).abs().mean()
        generator_loss = (
            adversarial_loss(model.discriminator(fake), real=True)
            + adversarial_loss(model.discriminator(raw_fake), real=True)
            + 10 * temporal_loss(model, latent)
            + 10 * (mean_gap + std_gap)
        )
        g_loss = update(generator_loss, generate)
        model.discriminator.requires_grad_(True)
        model.recovery.requires_grad_(True)

        # The encoder and recovery still get updates during joint training
        model.supervisor.requires_grad_(False)
        latent = model.encoder(windows)
        reconstruction = F.mse_loss(model.recovery(latent), windows)
        update(reconstruction + 0.1 * temporal_loss(model, latent), embed)
        model.supervisor.requires_grad_(True)

    print(f"Reconstruction MSE: {before:.6f} -> {after:.6f}")
    print(f"Supervisor loss: {supervised:.6f}")
    print(f"Joint losses: generator {g_loss:.6f}, discriminator {d_loss:.6f}")


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    windows = synthetic_windows()
    model = TimeGAN()
    train_smoke(model, windows)

    model.eval()
    with torch.no_grad():
        generated = model.generate(torch.rand_like(windows))
    assert generated.shape == (8, 6, FEATURES)
    assert torch.isfinite(generated).all()

    checked = 0
    for sequence in generated:
        for row in sequence:
            book = decode_book(row)
            assert all(len(levels) == LEVELS for levels in book.values())
            assert all(price > 0 for levels in book.values() for price, _ in levels)
            problems = book_problems(book)
            assert not problems, problems
            checked += 1

    print(f"Generated shape: {tuple(generated.shape)}")
    print(f"Valid decoded snapshots: {checked}/{8 * 6}")
    print("TimeGAN smoke test passed.")


if __name__ == "__main__":
    main()
