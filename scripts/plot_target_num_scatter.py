"""Plot a scatter chart for two processed numerical target features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_X = "blood_test__HE_HB"
DEFAULT_Y = "blood_test__HE_HCT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot processed target numerical features with pairwise valid masks."
    )
    parser.add_argument(
        "--processed-dir",
        default="datasets/processed",
        help="Directory containing processed arrays and info.json.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "valid", "both"),
        default="train",
        help="Data split to plot.",
    )
    parser.add_argument("--x", default=DEFAULT_X, help="X-axis target numerical feature.")
    parser.add_argument("--y", default=DEFAULT_Y, help="Y-axis target numerical feature.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=60000,
        help="Maximum number of valid points to draw. Use 0 to draw all.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when subsampling points.",
    )
    parser.add_argument(
        "--output",
        default="outputs/analysis/target_num_scatter_HE_HB_HE_HCT_train.png",
        help="Output PNG path.",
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
    return [
        name
        for name, metadata in target_features.items()
        if metadata.get("type") == "numerical"
    ]


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
    if denom == 0:
        return np.nan
    return float(np.dot(x_centered, y_centered) / denom)


def maybe_subsample(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(x) <= max_points:
        return x, y
    rng = np.random.default_rng(seed)
    index = rng.choice(len(x), size=max_points, replace=False)
    return x[index], y[index]


def main() -> None:
    args = parse_args()
    processed_dir = Path(args.processed_dir)
    output_path = Path(args.output)

    names = load_target_num_names(processed_dir)
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    if args.x not in name_to_idx:
        raise ValueError(f"Unknown x feature: {args.x}")
    if args.y not in name_to_idx:
        raise ValueError(f"Unknown y feature: {args.y}")

    values, mask = load_target_num(processed_dir, args.split)
    x_idx = name_to_idx[args.x]
    y_idx = name_to_idx[args.y]

    valid = mask[:, x_idx] & mask[:, y_idx]
    valid &= np.isfinite(values[:, x_idx]) & np.isfinite(values[:, y_idx])
    x_all = values[valid, x_idx]
    y_all = values[valid, y_idx]
    corr = correlation(x_all, y_all)

    x_plot, y_plot = maybe_subsample(x_all, y_all, args.max_points, args.seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=160)
    ax.scatter(
        x_plot,
        y_plot,
        s=4,
        alpha=0.18,
        linewidths=0,
        color="#2563eb",
    )
    ax.set_title(
        f"{args.x} vs {args.y}\n"
        f"split={args.split}, n_valid={len(x_all):,}, corr={corr:.4f}",
        fontsize=10,
    )
    ax.set_xlabel(args.x)
    ax.set_ylabel(args.y)
    ax.grid(True, color="#d1d5db", linewidth=0.5, alpha=0.75)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    print(f"saved={output_path}")
    print(f"split={args.split} n_valid={len(x_all)} plotted={len(x_plot)} corr={corr:.6f}")


if __name__ == "__main__":
    main()
