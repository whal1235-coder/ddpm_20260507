"""Train/validation split helpers."""

from __future__ import annotations

import numpy as np


def make_train_validation_split_indices(
    n_rows: int,
    train_ratio: float,
    validation_ratio: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Shuffle row indices and split them into train/validation sets."""
    if n_rows < 0:
        raise ValueError("n_rows must not be negative.")
    if train_ratio <= 0 or validation_ratio <= 0:
        raise ValueError("Split ratios must be positive.")
    if not np.isclose(train_ratio + validation_ratio, 1.0):
        raise ValueError(
            f"train_ratio + validation_ratio must be 1.0: "
            f"{train_ratio + validation_ratio}"
        )

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_rows)
    train_size = int(n_rows * train_ratio)
    return {
        "train": shuffled[:train_size],
        "validation": shuffled[train_size:],
    }
