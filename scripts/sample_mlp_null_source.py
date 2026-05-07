"""Sample target distribution from an MLP DDPM with a fully missing source."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddpm_knhanes.config import load_config
from scripts.train_mlp import _build_model_stack


DEFAULT_X = "blood_test__HE_HB"
DEFAULT_Y = "blood_test__HE_HCT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate target samples from a trained conditional MLP DDPM while "
            "setting every source feature and source mask to missing/zero."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/mlp_ddpm/checkpoint_best.pt",
        help="Checkpoint path saved by scripts/train_mlp.py.",
    )
    parser.add_argument(
        "--config",
        default="configs/train_mlp.yaml",
        help="Fallback config path. The checkpoint config is used when present.",
    )
    parser.add_argument(
        "--state",
        choices=("ema", "model"),
        default="ema",
        help="Which checkpoint weights to sample with.",
    )
    parser.add_argument("--device", default="cuda", help="Sampling device.")
    parser.add_argument("--num-samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="outputs/analysis/mlp_null_source_samples.npz",
        help="Output NPZ containing generated target arrays and all-one masks.",
    )
    parser.add_argument(
        "--scatter-output",
        default="outputs/analysis/model_scatter_HE_HB_HE_HCT_null_source.png",
        help="Output scatter PNG path.",
    )
    parser.add_argument("--x", default=DEFAULT_X, help="Numerical target feature for x.")
    parser.add_argument("--y", default=DEFAULT_Y, help="Numerical target feature for y.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=60000,
        help="Maximum generated points to plot. Use 0 to draw all.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=5.0,
        help="Scatter marker size passed to matplotlib.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    set_seed(args.seed)
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    validate_checkpoint_state(checkpoint_path, args.state)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config")
    if config is None:
        config = load_config(Path(args.config))

    info = load_info(config)
    source_encoder, diffusion = _build_model_stack(config, info)
    state_key = "ema_model_state_dict" if args.state == "ema" else "model_state_dict"
    if state_key not in checkpoint:
        raise KeyError(f"Checkpoint does not contain {state_key}.")
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    diffusion.to(device).eval()
    if source_encoder is not None:
        source_encoder.to(device).eval()

    target_num_names = info["roles"][str(config["data"]["target"]["role"])]["numerical_features"]
    target_cat_names = info["roles"][str(config["data"]["target"]["role"])]["categorical_features"]

    generated_num: list[np.ndarray] = []
    generated_cat: list[np.ndarray] = []
    total = 0
    while total < args.num_samples:
        current = min(args.batch_size, args.num_samples - total)
        condition = make_null_source_condition(
            source_encoder=source_encoder,
            config=config,
            info=info,
            batch_size=current,
            device=device,
        )
        with torch.no_grad():
            sample = diffusion.sample(batch_size=current, condition=condition)
        if "num" in sample:
            generated_num.append(sample["num"].detach().cpu().numpy())
        if "cat" in sample:
            generated_cat.append(sample["cat"].detach().cpu().numpy())
        total += current
        print(f"sampled={total}/{args.num_samples}")

    num = concatenate_or_empty(generated_num, (args.num_samples, 0), np.float32)
    cat = concatenate_or_empty(generated_cat, (args.num_samples, 0), np.int64)
    num_mask = np.ones_like(num, dtype=np.float32)
    cat_mask = np.ones(cat.shape, dtype=np.float32)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        target_num=num,
        target_cat=cat,
        target_num_mask=num_mask,
        target_cat_mask=cat_mask,
        target_num_feature_names=np.asarray(target_num_names),
        target_cat_feature_names=np.asarray(target_cat_names),
        checkpoint=str(checkpoint_path),
        state=args.state,
        source_condition=(
            "none" if source_encoder is None else "all_missing_zero_imputed"
        ),
    )

    source_condition = "none" if source_encoder is None else "all_missing_zero_imputed"
    plot_scatter(
        num=num,
        names=target_num_names,
        x_name=args.x,
        y_name=args.y,
        output_path=Path(args.scatter_output),
        max_points=args.max_points,
        seed=args.seed,
        point_size=args.point_size,
        title_prefix=f"MLP DDPM {source_condition} samples ({args.state})",
    )
    print(f"saved_samples={output_path}")
    print(f"saved_scatter={args.scatter_output}")


def load_info(config: dict[str, Any]) -> dict[str, Any]:
    info_path = Path(str(config["data"]["info_path"]))
    return json.loads(info_path.read_text(encoding="utf-8"))


def validate_checkpoint_state(checkpoint_path: Path, state: str) -> None:
    checkpoint_name = checkpoint_path.name
    expected_by_checkpoint = {
        "checkpoint_best.pt": "model",
        "checkpoint_latest.pt": "ema",
    }
    expected = expected_by_checkpoint.get(checkpoint_name)
    if expected is None:
        return
    if state != expected:
        raise ValueError(
            f"{checkpoint_name} must be evaluated with --state {expected}, "
            f"got --state {state}."
        )


def make_null_source_condition(
    *,
    source_encoder: torch.nn.Module | None,
    config: dict[str, Any],
    info: dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    if source_encoder is None:
        return None

    condition_role = str(config["data"]["condition"]["role"])
    source_info = info["roles"][condition_role]
    n_num = len(source_info["numerical_features"])
    n_cat = len(source_info["category_sizes"])

    source_num = torch.zeros((batch_size, n_num), device=device, dtype=torch.float32)
    source_cat = torch.full((batch_size, n_cat), -1, device=device, dtype=torch.long)
    source_num_mask = torch.zeros((batch_size, n_num), device=device, dtype=torch.float32)
    source_cat_mask = torch.zeros((batch_size, n_cat), device=device, dtype=torch.float32)
    condition = source_encoder(source_num, source_cat, source_num_mask, source_cat_mask)
    if not torch.allclose(condition, torch.zeros_like(condition)):
        raise RuntimeError("Null source condition is expected to encode to all zeros.")
    return condition


def plot_scatter(
    *,
    num: np.ndarray,
    names: list[str],
    x_name: str,
    y_name: str,
    output_path: Path,
    max_points: int,
    seed: int,
    point_size: float,
    title_prefix: str,
) -> None:
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    if x_name not in name_to_idx:
        raise ValueError(f"Unknown x feature: {x_name}")
    if y_name not in name_to_idx:
        raise ValueError(f"Unknown y feature: {y_name}")

    x_all = num[:, name_to_idx[x_name]]
    y_all = num[:, name_to_idx[y_name]]
    valid = np.isfinite(x_all) & np.isfinite(y_all)
    x_all = x_all[valid]
    y_all = y_all[valid]
    corr = correlation(x_all, y_all)
    x_plot, y_plot = maybe_subsample(x_all, y_all, max_points, seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=160)
    ax.scatter(
        x_plot,
        y_plot,
        s=point_size,
        alpha=0.22,
        linewidths=0,
        color="#dc2626",
    )
    ax.set_title(
        f"{title_prefix}\n{x_name} vs {y_name}, n={len(x_all):,}, corr={corr:.4f}",
        fontsize=10,
    )
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.grid(True, color="#d1d5db", linewidth=0.5, alpha=0.75)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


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


def concatenate_or_empty(
    arrays: list[np.ndarray],
    shape: tuple[int, int],
    dtype: np.dtype | type,
) -> np.ndarray:
    if not arrays:
        return np.empty(shape, dtype=dtype)
    return np.concatenate(arrays, axis=0)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
