"""Find highly correlated numerical target feature pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank numerical target feature pairs by pairwise Pearson correlation."
    )
    parser.add_argument(
        "--processed-dir",
        default="datasets/gaussian_quantile_transformed/default",
        help="Directory containing processed target arrays and info.json.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "valid", "both"),
        default="train",
        help="Data split to analyze.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Number of pairs to print.")
    parser.add_argument(
        "--min-valid",
        type=int,
        default=30,
        help="Minimum number of rows where both features are valid.",
    )
    return parser.parse_args()


def load_target_num(processed_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split == "both":
        train_num, train_mask = load_target_num(processed_dir, "train")
        valid_num, valid_mask = load_target_num(processed_dir, "valid")
        return (
            np.concatenate([train_num, valid_num], axis=0),
            np.concatenate([train_mask, valid_mask], axis=0),
        )

    num = np.load(processed_dir / f"target_num_{split}.npy")
    mask = np.load(processed_dir / f"target_num_mask_{split}.npy")
    if num.shape != mask.shape:
        raise ValueError(f"num/mask shape mismatch: {num.shape} != {mask.shape}")
    return num.astype(np.float64, copy=False), mask.astype(bool, copy=False)


def load_target_num_names(processed_dir: Path) -> list[str]:
    with (processed_dir / "info.json").open("r", encoding="utf-8") as f:
        info = json.load(f)

    target_features = info["roles"]["target"]["features"]
    names = [
        name
        for name, metadata in target_features.items()
        if metadata.get("type") == "numerical"
    ]
    return names


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
    if denom == 0:
        return np.nan
    return float(np.dot(x_centered, y_centered) / denom)


def rank_correlations(
    values: np.ndarray,
    mask: np.ndarray,
    names: list[str],
    min_valid: int,
) -> list[tuple[float, float, str, str, int]]:
    if values.shape[1] != len(names):
        raise ValueError(
            f"Expected {values.shape[1]} numerical names, got {len(names)}."
        )

    rows: list[tuple[float, float, str, str, int]] = []
    n_features = values.shape[1]
    for i in range(n_features):
        for j in range(i + 1, n_features):
            valid = mask[:, i] & mask[:, j]
            valid &= np.isfinite(values[:, i]) & np.isfinite(values[:, j])
            n_valid = int(valid.sum())
            if n_valid < min_valid:
                continue

            corr = pearson(values[valid, i], values[valid, j])
            if np.isnan(corr):
                continue
            rows.append((abs(corr), corr, names[i], names[j], n_valid))

    rows.sort(key=lambda row: row[0], reverse=True)
    return rows


def main() -> None:
    args = parse_args()
    processed_dir = Path(args.processed_dir)
    names = load_target_num_names(processed_dir)
    values, mask = load_target_num(processed_dir, args.split)
    rows = rank_correlations(values, mask, names, args.min_valid)

    print(
        f"split={args.split} rows={values.shape[0]} "
        f"num_features={values.shape[1]} pairs={len(rows)}"
    )
    print("rank\tabs_corr\tcorr\tn_valid\tfeature_a\tfeature_b")
    for rank, (abs_corr, corr, name_a, name_b, n_valid) in enumerate(
        rows[: args.top_k],
        start=1,
    ):
        print(
            f"{rank}\t{abs_corr:.6f}\t{corr:.6f}\t{n_valid}\t{name_a}\t{name_b}"
        )


if __name__ == "__main__":
    main()
