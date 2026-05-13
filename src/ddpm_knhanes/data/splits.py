"""Train/validation split helpers."""

from __future__ import annotations

import numpy as np


def make_train_validation_split_indices(
    n_rows: int,
    train_ratio: float,
    validation_ratio: float,
    seed: int,
    test_ratio: float = 0.0,
) -> dict[str, np.ndarray]:
    """Shuffle row indices and split them into train/validation/test sets."""
    if n_rows < 0:
        raise ValueError("n_rows must not be negative.")
    if train_ratio <= 0 or validation_ratio <= 0 or test_ratio < 0:
        raise ValueError("Train/validation ratios must be positive and test_ratio non-negative.")
    total = train_ratio + validation_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(
            "train_ratio + validation_ratio + test_ratio must be 1.0: "
            f"{total}"
        )

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_rows)
    train_size = int(n_rows * train_ratio)
    validation_size = int(n_rows * validation_ratio)
    splits = {
        "train": shuffled[:train_size],
        "validation": shuffled[train_size : train_size + validation_size],
    }
    if test_ratio > 0:
        splits["test"] = shuffled[train_size + validation_size :]
    return splits
