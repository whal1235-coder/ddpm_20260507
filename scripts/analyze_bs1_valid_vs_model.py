"""Compare valid and generated HE_HB/HE_HCT distributions by BS1_1."""

from __future__ import annotations

import argparse
import json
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_mlp_he_hb_he_hct.yaml")
    parser.add_argument(
        "--checkpoint",
        default="outputs/mlp_ddpm_he_hb_he_hct/checkpoint_best.pt",
    )
    parser.add_argument("--state", choices=("model", "ema"), default="model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--feature", default="questionnaire__BS1_1")
    parser.add_argument(
        "--scatter-output",
        default="outputs/analysis/valid_vs_model_he_hb_he_hct_by_questionnaire_BS1_1.png",
    )
    parser.add_argument(
        "--summary-output",
        default="outputs/analysis/valid_vs_model_he_hb_he_hct_by_questionnaire_BS1_1_summary.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is not None:
        config = checkpoint_config

    processed_dir = Path(str(config["data"]["processed_dir"]))
    info = json.load(open(config["data"]["info_path"], encoding="utf-8"))
    source_role = str(config["data"]["condition"]["role"])
    target_role = str(config["data"]["target"]["role"])
    source_info = info["roles"][source_role]
    target_info = info["roles"][target_role]

    if args.feature not in source_info["categorical_features"]:
        raise ValueError(f"{args.feature} is not a source categorical feature.")
    bs1_idx = source_info["categorical_features"].index(args.feature)
    target_names = target_info["numerical_features"]
    hb_idx = _resolve_suffix(target_names, "__HE_HB")
    hct_idx = _resolve_suffix(target_names, "__HE_HCT")

    arrays = _load_valid_arrays(config)
    rows = (
        arrays["source_cat_mask"][:, bs1_idx].astype(bool)
        & (arrays["source_cat"][:, bs1_idx] >= 0)
        & arrays["target_num_mask"][:, hb_idx].astype(bool)
        & arrays["target_num_mask"][:, hct_idx].astype(bool)
        & np.isfinite(arrays["target_num"][:, hb_idx])
        & np.isfinite(arrays["target_num"][:, hct_idx])
    )
    indices = np.flatnonzero(rows)
    if len(indices) == 0:
        raise ValueError("No valid rows found.")

    source_encoder, diffusion = _build_model_stack(config, info)
    state_key = "ema_model_state_dict" if args.state == "ema" else "model_state_dict"
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    diffusion.to(device).eval()
    if source_encoder is not None:
        source_encoder.to(device).eval()

    generated = _generate_for_indices(
        diffusion=diffusion,
        source_encoder=source_encoder,
        arrays=arrays,
        indices=indices,
        batch_size=args.batch_size,
        device=device,
    )
    valid = arrays["target_num"][indices].astype(np.float64, copy=True)
    valid_mask = arrays["target_num_mask"][indices].astype(bool, copy=False)
    valid = _inverse_target(config, target_names, valid, valid_mask)
    generated = _inverse_target(config, target_names, generated)

    bs1 = arrays["source_cat"][indices, bs1_idx]
    classes, counts = np.unique(bs1, return_counts=True)
    summary = _summarize(
        valid=valid,
        generated=generated,
        bs1=bs1,
        classes=classes,
        hb_idx=hb_idx,
        hct_idx=hct_idx,
    )
    _write_summary(Path(args.summary_output), summary)
    _plot(
        valid=valid,
        generated=generated,
        bs1=bs1,
        classes=classes,
        counts=counts,
        hb_idx=hb_idx,
        hct_idx=hct_idx,
        feature=args.feature,
        output=Path(args.scatter_output),
    )
    print(f"saved_scatter={args.scatter_output}")
    print(f"saved_summary={args.summary_output}")
    for row in summary:
        print(
            f"{row['split']} {row['group']} n={row['n']} "
            f"HE_HB mean={row['he_hb_mean']:.4f} std={row['he_hb_std']:.4f} "
            f"HE_HCT mean={row['he_hct_mean']:.4f} std={row['he_hct_std']:.4f} "
            f"corr={row['corr']:.6f}"
        )


def _load_valid_arrays(config: dict[str, Any]) -> dict[str, np.ndarray]:
    processed_dir = Path(str(config["data"]["processed_dir"]))
    condition = config["data"]["condition"]
    target = config["data"]["target"]
    return {
        "source_num": np.load(processed_dir / condition["num_valid"]),
        "source_cat": np.load(processed_dir / condition["cat_valid"]),
        "source_num_mask": np.load(processed_dir / condition["num_mask_valid"]),
        "source_cat_mask": np.load(processed_dir / condition["cat_mask_valid"]),
        "target_num": np.load(processed_dir / target["num_valid"]),
        "target_num_mask": np.load(processed_dir / target["num_mask_valid"]),
    }


def _generate_for_indices(
    *,
    diffusion: torch.nn.Module,
    source_encoder: torch.nn.Module | None,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if source_encoder is None:
        raise ValueError("This analysis expects a source-conditioned model.")
    generated: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        source_num = torch.as_tensor(
            arrays["source_num"][batch_indices],
            device=device,
            dtype=torch.float32,
        )
        source_cat = torch.as_tensor(
            arrays["source_cat"][batch_indices],
            device=device,
            dtype=torch.long,
        )
        source_num_mask = torch.as_tensor(
            arrays["source_num_mask"][batch_indices],
            device=device,
            dtype=torch.float32,
        )
        source_cat_mask = torch.as_tensor(
            arrays["source_cat_mask"][batch_indices],
            device=device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            condition = source_encoder(
                source_num,
                source_cat,
                source_num_mask,
                source_cat_mask,
            )
            sample = diffusion.sample(batch_size=len(batch_indices), condition=condition)
        generated.append(sample["num"].detach().cpu().numpy())
        print(f"generated={min(start + batch_size, len(indices))}/{len(indices)}")
    return np.concatenate(generated, axis=0)


def _inverse_target(
    config: dict[str, Any],
    names: list[str],
    values: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    processed_dir = Path(str(config["data"]["processed_dir"]))
    target_role = str(config["data"]["target"]["role"])
    path = processed_dir / f"{target_role}_gaussian_quantile_transformers.joblib"
    transformers = joblib.load(path)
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


def _summarize(
    *,
    valid: np.ndarray,
    generated: np.ndarray,
    bs1: np.ndarray,
    classes: np.ndarray,
    hb_idx: int,
    hct_idx: int,
) -> list[dict[str, float | int | str]]:
    rows = []
    for split, values in [("valid", valid), ("model", generated)]:
        rows.append(_summary_row(split, "all", values, hb_idx, hct_idx))
        for cls in classes:
            rows.append(
                _summary_row(
                    split,
                    f"BS1_1={int(cls)}",
                    values[bs1 == cls],
                    hb_idx,
                    hct_idx,
                )
            )
    return rows


def _summary_row(
    split: str,
    group: str,
    values: np.ndarray,
    hb_idx: int,
    hct_idx: int,
) -> dict[str, float | int | str]:
    hb = values[:, hb_idx]
    hct = values[:, hct_idx]
    return {
        "split": split,
        "group": group,
        "n": int(len(values)),
        "he_hb_mean": float(hb.mean()),
        "he_hb_std": float(hb.std()),
        "he_hct_mean": float(hct.mean()),
        "he_hct_std": float(hct.std()),
        "corr": float(np.corrcoef(hb, hct)[0, 1]) if len(values) >= 2 else np.nan,
    }


def _write_summary(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "split",
        "group",
        "n",
        "he_hb_mean",
        "he_hb_std",
        "he_hct_mean",
        "he_hct_std",
        "corr",
    ]
    with path.open("w", encoding="utf-8") as file:
        file.write(",".join(columns) + "\n")
        for row in rows:
            file.write(",".join(str(row[column]) for column in columns) + "\n")


def _plot(
    *,
    valid: np.ndarray,
    generated: np.ndarray,
    bs1: np.ndarray,
    classes: np.ndarray,
    counts: np.ndarray,
    hb_idx: int,
    hct_idx: int,
    feature: str,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=180, sharex=True, sharey=True)
    colors = plt.get_cmap("tab10")
    for ax, title, values in [
        (axes[0], "Valid dataset", valid),
        (axes[1], "Model generation", generated),
    ]:
        for pos, cls in enumerate(classes):
            mask = bs1 == cls
            ax.scatter(
                values[mask, hb_idx],
                values[mask, hct_idx],
                s=2,
                alpha=0.30,
                color=colors(pos % 10),
                linewidths=0,
                rasterized=True,
                label=f"{feature}={int(cls)} (n={int(counts[pos])})",
            )
        ax.set_title(title)
        ax.set_xlabel("HE_HB")
        ax.grid(True, alpha=0.18)
    axes[0].set_ylabel("HE_HCT")
    axes[1].legend(markerscale=5, fontsize=8, frameon=True)
    fig.suptitle("HE_HB vs HE_HCT by questionnaire__BS1_1")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _resolve_suffix(names: list[str], suffix: str) -> int:
    for index, name in enumerate(names):
        if name.endswith(suffix):
            return index
    raise ValueError(f"No target feature ends with {suffix}.")


if __name__ == "__main__":
    main()
