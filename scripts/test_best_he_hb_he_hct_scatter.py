"""Compare HE_HB/HE_HCT scatter from valid data and best DDPM samples."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import joblib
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


DEFAULT_X = "HE_HB"
DEFAULT_Y = "HE_HCT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample the best HE_HB/HE_HCT DDPM checkpoint and compare scatter."
    )
    parser.add_argument(
        "--config",
        default="configs/train_transformer.yaml",
        help="Training config used to build the model.",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/transformer_ddpm/checkpoint_best.pt",
        help="Best checkpoint saved by scripts/train_mlp.py.",
    )
    parser.add_argument(
        "--state",
        choices=("model", "ema"),
        default="model",
        help="Weights to evaluate. checkpoint_best.pt is selected by raw model validation loss.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--x", default=DEFAULT_X)
    parser.add_argument("--y", default=DEFAULT_Y)
    parser.add_argument(
        "--source-mode",
        choices=("valid", "null"),
        default="valid",
        help="Use sampled valid source rows for conditioning, or all-missing null source.",
    )
    parser.add_argument(
        "--scale",
        choices=("original", "processed"),
        default="original",
        help="Plot original units via inverse quantile transform, or processed normal scale.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=60000,
        help="Maximum points per panel. Use 0 to draw all.",
    )
    parser.add_argument(
        "--samples-output",
        default="outputs/analysis/he_hb_he_hct_transformer_best_samples.npz",
        help="Output NPZ for generated target arrays.",
    )
    parser.add_argument(
        "--scatter-output",
        default="outputs/analysis/he_hb_he_hct_transformer_best_scatter_compare.png",
        help="Output side-by-side scatter PNG.",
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
    config = load_config(args.config)
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is not None:
        config = checkpoint_config

    info = load_info(config)
    target_role = str(config["data"]["target"]["role"])
    target_info = info["roles"][target_role]
    target_num_names = target_info["numerical_features"]

    source_encoder, diffusion = _build_model_stack(config, info)
    state_key = "ema_model_state_dict" if args.state == "ema" else "model_state_dict"
    if state_key not in checkpoint:
        raise KeyError(f"Checkpoint does not contain {state_key}.")
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    diffusion.to(device).eval()
    if source_encoder is not None:
        source_encoder.to(device).eval()

    generated_num = sample_num(
        diffusion=diffusion,
        source_encoder=source_encoder,
        config=config,
        info=info,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        source_mode=args.source_mode,
        device=device,
    )
    valid_num, valid_mask = load_valid_num(config)

    scale_label = args.scale
    if args.scale == "original":
        generated_num = inverse_transform_num(config, target_num_names, generated_num)
        valid_num = inverse_transform_num(config, target_num_names, valid_num, valid_mask)

    save_samples(
        path=Path(args.samples_output),
        num=generated_num,
        names=target_num_names,
        checkpoint_path=checkpoint_path,
        state=args.state,
        scale=scale_label,
    )
    plot_compare(
        valid_num=valid_num,
        valid_mask=valid_mask,
        generated_num=generated_num,
        names=target_num_names,
        x_name=args.x,
        y_name=args.y,
        output_path=Path(args.scatter_output),
        max_points=args.max_points,
        seed=args.seed,
        title_suffix=f"checkpoint={checkpoint_path.name}, state={args.state}, scale={scale_label}",
    )


def sample_num(
    *,
    diffusion: torch.nn.Module,
    source_encoder: torch.nn.Module | None,
    config: dict[str, Any],
    info: dict[str, Any],
    num_samples: int,
    batch_size: int,
    source_mode: str,
    device: torch.device,
) -> np.ndarray:
    generated: list[np.ndarray] = []
    source_batches = make_source_batches(
        config=config,
        num_samples=num_samples,
        batch_size=batch_size,
        seed=0,
        device=device,
    ) if source_mode == "valid" else []
    total = 0
    batch_index = 0
    while total < num_samples:
        current = min(batch_size, num_samples - total)
        condition = make_null_source_condition(
            source_encoder=source_encoder,
            config=config,
            info=info,
            batch_size=current,
            device=device,
        )
        model_kwargs = source_batches[batch_index] if source_mode == "valid" else {}
        if source_encoder is not None and model_kwargs:
            condition = encode_source_condition(source_encoder, model_kwargs)
            model_kwargs = {}
        with torch.no_grad():
            sample = diffusion.sample(
                batch_size=current,
                condition=condition,
                model_kwargs=model_kwargs,
            )
        generated.append(sample["num"].detach().cpu().numpy())
        total += current
        batch_index += 1
        print(f"sampled={total}/{num_samples}")
    return np.concatenate(generated, axis=0)


def make_source_batches(
    *,
    config: dict[str, Any],
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    condition = config["data"].get("condition")
    if condition is None:
        return [{} for _ in range((num_samples + batch_size - 1) // batch_size)]

    processed_dir = Path(str(config["data"]["processed_dir"]))
    arrays = {
        "source_num": np.load(processed_dir / condition["num_valid"]),
        "source_cat": np.load(processed_dir / condition["cat_valid"]),
        "source_num_mask": np.load(processed_dir / condition["num_mask_valid"]),
        "source_cat_mask": np.load(processed_dir / condition["cat_mask_valid"]),
    }
    n_rows = len(next(iter(arrays.values())))
    rng = np.random.default_rng(seed)
    indices = rng.choice(n_rows, size=num_samples, replace=num_samples > n_rows)

    batches = []
    for start in range(0, num_samples, batch_size):
        batch_indices = indices[start : start + batch_size]
        batches.append(
            {
                "source_num": torch.as_tensor(
                    arrays["source_num"][batch_indices],
                    device=device,
                    dtype=torch.float32,
                ),
                "source_cat": torch.as_tensor(
                    arrays["source_cat"][batch_indices],
                    device=device,
                    dtype=torch.long,
                ),
                "source_num_mask": torch.as_tensor(
                    arrays["source_num_mask"][batch_indices],
                    device=device,
                    dtype=torch.float32,
                ),
                "source_cat_mask": torch.as_tensor(
                    arrays["source_cat_mask"][batch_indices],
                    device=device,
                    dtype=torch.float32,
                ),
            }
        )
    return batches


def encode_source_condition(
    source_encoder: torch.nn.Module,
    source_batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    return source_encoder(
        source_batch["source_num"],
        source_batch["source_cat"],
        source_batch["source_num_mask"],
        source_batch["source_cat_mask"],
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
    return source_encoder(source_num, source_cat, source_num_mask, source_cat_mask)


def load_valid_num(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    data_config = config["data"]
    processed_dir = Path(str(data_config["processed_dir"]))
    target = data_config["target"]
    num = np.load(processed_dir / target["num_valid"]).astype(np.float64, copy=False)
    mask = np.load(processed_dir / target["num_mask_valid"]).astype(bool, copy=False)
    if num.shape != mask.shape:
        raise ValueError(f"num/mask shape mismatch: {num.shape} != {mask.shape}")
    return num, mask


def inverse_transform_num(
    config: dict[str, Any],
    names: list[str],
    values: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    processed_dir = Path(str(config["data"]["processed_dir"]))
    target_role = str(config["data"]["target"]["role"])
    transformer_path = processed_dir / f"{target_role}_gaussian_quantile_transformers.joblib"
    if not transformer_path.exists():
        raise FileNotFoundError(f"Transformer file not found: {transformer_path}")

    transformers = joblib.load(transformer_path)
    restored = values.astype(np.float64, copy=True)
    for index, name in enumerate(names):
        transformer = transformers.get(name)
        if transformer is None:
            continue
        rows = np.ones(values.shape[0], dtype=bool) if mask is None else mask[:, index]
        if rows.any():
            restored[rows, index] = transformer.inverse_transform(
                values[rows, index].reshape(-1, 1)
            ).reshape(-1)
    return restored


def plot_compare(
    *,
    valid_num: np.ndarray,
    valid_mask: np.ndarray,
    generated_num: np.ndarray,
    names: list[str],
    x_name: str,
    y_name: str,
    output_path: Path,
    max_points: int,
    seed: int,
    title_suffix: str,
) -> None:
    x_name = resolve_feature_name(x_name, names)
    y_name = resolve_feature_name(y_name, names)
    name_to_idx = {name: idx for idx, name in enumerate(names)}

    x_idx = name_to_idx[x_name]
    y_idx = name_to_idx[y_name]
    valid_rows = valid_mask[:, x_idx] & valid_mask[:, y_idx]
    valid_rows &= np.isfinite(valid_num[:, x_idx]) & np.isfinite(valid_num[:, y_idx])
    real_x = valid_num[valid_rows, x_idx]
    real_y = valid_num[valid_rows, y_idx]

    generated_rows = (
        np.isfinite(generated_num[:, x_idx])
        & np.isfinite(generated_num[:, y_idx])
    )
    gen_x = generated_num[generated_rows, x_idx]
    gen_y = generated_num[generated_rows, y_idx]

    real_x_plot, real_y_plot = maybe_subsample(real_x, real_y, max_points, seed)
    gen_x_plot, gen_y_plot = maybe_subsample(gen_x, gen_y, max_points, seed + 1)
    real_corr = correlation(real_x, real_y)
    gen_corr = correlation(gen_x, gen_y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), dpi=160, sharex=True, sharey=True)
    panels = [
        (axes[0], real_x_plot, real_y_plot, "#2563eb", "valid data", len(real_x), real_corr),
        (axes[1], gen_x_plot, gen_y_plot, "#dc2626", "model samples", len(gen_x), gen_corr),
    ]
    for ax, x_plot, y_plot, color, title, n_total, corr in panels:
        ax.scatter(x_plot, y_plot, s=5, alpha=0.2, linewidths=0, color=color)
        ax.set_title(f"{title}\nn={n_total:,}, corr={corr:.4f}", fontsize=10)
        ax.set_xlabel(x_name)
        ax.grid(True, color="#d1d5db", linewidth=0.5, alpha=0.75)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(y_name)
    fig.suptitle(f"{x_name} vs {y_name}\n{title_suffix}", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    print(f"saved_scatter={output_path}")
    print(f"valid_n={len(real_x)} valid_corr={real_corr:.6f}")
    print(f"sample_n={len(gen_x)} sample_corr={gen_corr:.6f}")


def resolve_feature_name(requested: str, names: list[str]) -> str:
    if requested in names:
        return requested
    suffix_matches = [name for name in names if name.split("__")[-1] == requested]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if not suffix_matches and "__" not in requested:
        suffix_matches = [name for name in names if name.endswith(f"__{requested}")]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
    raise ValueError(f"Unknown feature: {requested}. Available: {names}")


def save_samples(
    *,
    path: Path,
    num: np.ndarray,
    names: list[str],
    checkpoint_path: Path,
    state: str,
    scale: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        target_num=num,
        target_num_feature_names=np.asarray(names),
        checkpoint=str(checkpoint_path),
        state=state,
        scale=scale,
    )
    print(f"saved_samples={path}")


def load_info(config: dict[str, Any]) -> dict[str, Any]:
    info_path = Path(str(config["data"]["info_path"]))
    return json.loads(info_path.read_text(encoding="utf-8"))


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


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0:
        return np.nan
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
    if denom == 0:
        return np.nan
    return float(np.dot(x_centered, y_centered) / denom)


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
