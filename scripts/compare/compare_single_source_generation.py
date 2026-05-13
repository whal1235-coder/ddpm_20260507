"""Compare DDPM and Conditional VAE generations for one fixed source row."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddpm_knhanes.data.splits import make_train_validation_split_indices  # noqa: E402
from ddpm_knhanes.preprocessing.variables import load_metadata  # noqa: E402
from ddpm_knhanes.training.dataset import load_conditional_tabular_dataset  # noqa: E402
from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import (  # noqa: E402
    _label_prediction,
    _load_helper,
    _resolve_device,
    _restore_target_values,
)
from scripts.eval_vae.generate_conditional_vae_test_scores import (  # noqa: E402
    _build_model as _build_vae_model,
    _load_checkpoint_config as _load_vae_checkpoint_config,
    _load_schema as _load_vae_schema,
    _sample_categorical,
)
from scripts.train_ddpm.train_mlp import _build_model_stack, _load_info  # noqa: E402


DISEASES = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    generated_dir = output_dir / "generated"
    plots_dir = output_dir / "plots"
    generated_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.metadata_path)
    helper = _load_helper(args)
    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    device = _resolve_device(args.device)

    selected_rows = _select_common_rows(
        ddpm_root=Path(args.ddpm_root),
        split=args.split,
        row_id=args.row_id,
        sample_index=args.sample_index,
        num_source_rows=args.num_source_rows,
    )
    print(
        f"selected source rows: split={args.split} "
        f"row_ids={','.join(str(row['row_id']) for row in selected_rows)}",
        flush=True,
    )

    summary_rows: list[dict[str, Any]] = []
    generated_frames: dict[tuple[str, str], pd.DataFrame] = {}
    for disease in DISEASES:
        ddpm_frame = pd.concat(
            [
                _generate_ddpm(
                    disease=disease,
                    model_root=Path(args.ddpm_root),
                    row_id=int(row["row_id"]),
                    split=args.split,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    seed=args.seed + int(row["common_index"]) * 100_000,
                    device=device,
                    state=args.ddpm_state,
                    metadata=metadata,
                ).assign(row_id=int(row["row_id"]))
                for row in selected_rows
            ],
            ignore_index=True,
        )
        vae_frame = pd.concat(
            [
                _generate_vae(
                    disease=disease,
                    model_root=Path(args.vae_root),
                    row_id=int(row["row_id"]),
                    split=args.split,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    seed=args.seed + int(row["common_index"]) * 100_000,
                    device=device,
                    categorical_mode=args.categorical_mode,
                    metadata=metadata,
                ).assign(row_id=int(row["row_id"]))
                for row in selected_rows
            ],
            ignore_index=True,
        )
        for model_name, frame in (("ddpm", ddpm_frame), ("vae", vae_frame)):
            helper_rows = helper.iloc[frame["row_id"].to_numpy()].reset_index(drop=True)
            indicators = _label_prediction(
                disease=disease,
                target=frame.drop(columns=["row_id"]),
                helper=helper_rows,
            ).astype("int64")
            frame = frame.copy()
            frame.insert(0, "model", model_name)
            frame.insert(1, "disease", disease)
            if "row_id" in frame.columns:
                row_id_values = frame.pop("row_id")
                frame.insert(2, "row_id", row_id_values)
            frame.insert(3, "sample_id", frame.groupby("row_id").cumcount() + 1)
            frame["generated_indicator"] = indicators.to_numpy()
            frame.to_csv(generated_dir / f"{model_name}_{disease}.csv", index=False)
            generated_frames[(model_name, disease)] = frame
            for row_id, row_frame in frame.groupby("row_id", sort=True):
                row_indicators = row_frame["generated_indicator"].astype("int64")
                summary_rows.append(
                    {
                        "model": model_name,
                        "disease": disease,
                        "row_id": int(row_id),
                        "n_samples": int(len(row_frame)),
                        "generated_positive": int(row_indicators.sum()),
                        "generated_negative": int(len(row_indicators) - row_indicators.sum()),
                        "generated_positive_rate": float(row_indicators.mean()),
                        "true_label": _true_label(labels, int(row_id), disease),
                    }
                )
        _plot_disease(
            disease=disease,
            ddpm=generated_frames[("ddpm", disease)],
            vae=generated_frames[("vae", disease)],
            metadata=metadata,
            output_dir=plots_dir,
        )

    summary = pd.DataFrame(summary_rows).sort_values(["disease", "model"])
    summary_path = output_dir / "indicator_distribution_summary.csv"
    summary.to_csv(summary_path, index=False)
    _plot_indicator_rates(summary, plots_dir / "indicator_positive_rate_comparison.png")
    _plot_indicator_rate_heatmap(summary, plots_dir / "indicator_positive_rate_by_row.png")
    _write_run_info(
        output_dir / "run_info.json",
        args=args,
        selected_rows=selected_rows,
        helper=helper,
        labels=labels,
    )
    print(f"saved summary: {summary_path}", flush=True)
    print(f"saved generated samples: {generated_dir}", flush=True)
    print(f"saved plots: {plots_dir}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddpm-root", default="outputs/mlp_ddpm_disease_parallel_step2000")
    parser.add_argument("--vae-root", default="outputs/conditional_vae_disease_parallel_step2000")
    parser.add_argument("--output-dir", default="outputs/generative_single_source_compare")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--row-id", type=int)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--num-source-rows", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ddpm-state", choices=["model", "ema"], default="model")
    parser.add_argument("--categorical-mode", choices=["sample", "argmax"], default="sample")
    return parser.parse_args()


def _select_common_rows(
    *,
    ddpm_root: Path,
    split: str,
    row_id: int | None,
    sample_index: int,
    num_source_rows: int,
) -> list[dict[str, int]]:
    if num_source_rows <= 0:
        raise ValueError("--num-source-rows must be positive.")
    common: set[int] | None = None
    for disease in DISEASES:
        config = _load_ddpm_config(ddpm_root / disease)
        row_ids = set(int(value) for value in _row_ids_for_loaded_dataset(config, split=split))
        common = row_ids if common is None else common.intersection(row_ids)
    common_ids = sorted(common or [])
    if not common_ids:
        raise ValueError(f"No common complete {split} row exists across all disease targets.")
    if row_id is not None:
        if row_id not in common_ids:
            raise ValueError(f"row_id={row_id} is not complete across all disease targets.")
        start = common_ids.index(row_id)
    else:
        start = sample_index
    if start < 0 or start >= len(common_ids):
        raise ValueError(f"sample_index must be in [0, {len(common_ids) - 1}].")
    end = min(start + num_source_rows, len(common_ids))
    if end - start < num_source_rows:
        raise ValueError(
            f"Requested {num_source_rows} rows from index {start}, "
            f"but only {end - start} common rows are available."
        )
    return [
        {"row_id": int(common_ids[index]), "common_index": int(index)}
        for index in range(start, end)
    ]


def _generate_ddpm(
    *,
    disease: str,
    model_root: Path,
    row_id: int,
    split: str,
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    state: str,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    model_dir = model_root / disease
    checkpoint = torch.load(model_dir / "checkpoint_best.pt", map_location="cpu")
    config = dict(checkpoint.get("config") or _load_ddpm_config(model_dir))
    info = _load_info(config)
    target_info = info["roles"][str(config["data"]["target"]["role"])]
    source_encoder, diffusion = _build_model_stack(config, info)
    diffusion.denoise_fn.load_state_dict(
        checkpoint["ema_model_state_dict" if state == "ema" else "model_state_dict"]
    )
    if checkpoint.get("source_encoder_state_dict") is not None:
        source_encoder.load_state_dict(checkpoint["source_encoder_state_dict"])
    diffusion.to(device).eval()
    source_encoder.to(device).eval()

    source = _source_for_row(config, split=split, row_id=row_id)
    generated = _sample_ddpm_fixed_source(
        diffusion=diffusion,
        source_encoder=source_encoder,
        source=source,
        num_samples=num_samples,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )
    return _restore_target_values(
        config=config,
        target_info=target_info,
        num=generated["num"],
        cat=generated["cat"],
        metadata=metadata,
    )


def _generate_vae(
    *,
    disease: str,
    model_root: Path,
    row_id: int,
    split: str,
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    categorical_mode: str,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    model_dir = model_root / disease
    checkpoint = torch.load(model_dir / "checkpoint_best.pt", map_location="cpu")
    config = _load_vae_checkpoint_config(model_dir, checkpoint)
    schema = dict(checkpoint.get("schema") or _load_vae_schema(model_dir))
    model = _build_vae_model(config, schema)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    source = _source_for_row(config, split=split, row_id=row_id)
    generated = _sample_vae_fixed_source(
        model=model,
        source=source,
        num_samples=num_samples,
        batch_size=batch_size,
        seed=seed,
        device=device,
        categorical_mode=categorical_mode,
    )
    return _restore_target_values(
        config=config,
        target_info=schema["target"],
        num=generated["num"],
        cat=generated["cat"],
        metadata=metadata,
    )


def _load_ddpm_config(model_dir: Path) -> dict[str, Any]:
    checkpoint_path = model_dir / "checkpoint_best.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if checkpoint.get("config") is not None:
            return dict(checkpoint["config"])
    from ddpm_knhanes.config import load_config

    return load_config(model_dir / "train_ddpm_mlp.yaml")


def _source_for_row(config: dict[str, Any], *, split: str, row_id: int) -> dict[str, torch.Tensor]:
    row_ids = _row_ids_for_loaded_dataset(config, split=split)
    matches = np.flatnonzero(row_ids == row_id)
    if len(matches) != 1:
        raise ValueError(f"row_id={row_id} not found exactly once for target={config['data']['target']}.")
    dataset = load_conditional_tabular_dataset(config, split=split)
    index = int(matches[0])
    return {
        "source_num": dataset.source_num[index : index + 1],
        "source_cat": dataset.source_cat[index : index + 1],
        "source_num_mask": dataset.source_num_mask[index : index + 1],
        "source_cat_mask": dataset.source_cat_mask[index : index + 1],
    }


def _row_ids_for_loaded_dataset(config: dict[str, Any], *, split: str) -> np.ndarray:
    data_config = config["data"]
    dataset_root = Path(str(data_config["dataset_root"]))
    target_name = str(data_config["target"]["dataset"])
    target_dir = dataset_root / target_name
    info = json.loads((target_dir / "info.json").read_text(encoding="utf-8"))
    split_indices = make_train_validation_split_indices(
        n_rows=int(info["n_rows"]),
        train_ratio=float(info["train_ratio"]),
        validation_ratio=float(info["validation_ratio"]),
        test_ratio=float(info["test_ratio"]),
        seed=int(info["seed"]),
    )
    split_key = "validation" if split == "valid" else split
    row_ids = split_indices[split_key]
    if not bool(data_config.get("require_complete_target", True)):
        return row_ids
    valid_mask = pd.read_parquet(target_dir / f"{split}_valid_value_mask.parquet")
    keep = np.ones(len(valid_mask), dtype=bool)
    for columns in (info.get("numerical_features", []), info.get("categorical_features", [])):
        if columns:
            keep &= valid_mask[list(columns)].astype(bool).all(axis=1).to_numpy()
    return row_ids[keep]


@torch.no_grad()
def _sample_ddpm_fixed_source(
    *,
    diffusion: torch.nn.Module,
    source_encoder: torch.nn.Module,
    source: dict[str, torch.Tensor],
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    num_parts = []
    cat_parts = []
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        torch.manual_seed(seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + start)
        batch_source = _repeat_source(source, end - start, device)
        condition = source_encoder(
            batch_source["source_num"],
            batch_source["source_cat"],
            batch_source["source_num_mask"],
            batch_source["source_cat_mask"],
        )
        sample = diffusion.sample(batch_size=end - start, condition=condition)
        num_parts.append(sample["num"].detach().cpu().numpy())
        cat_parts.append(sample["cat"].detach().cpu().numpy())
    return {"num": np.concatenate(num_parts, axis=0), "cat": np.concatenate(cat_parts, axis=0)}


@torch.no_grad()
def _sample_vae_fixed_source(
    *,
    model: torch.nn.Module,
    source: dict[str, torch.Tensor],
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    categorical_mode: str,
) -> dict[str, np.ndarray]:
    num_parts = []
    cat_parts = []
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        torch.manual_seed(seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + start)
        batch_source = _repeat_source(source, end - start, device)
        condition = model.encode_condition(
            source_num=batch_source["source_num"],
            source_cat=batch_source["source_cat"],
            source_num_mask=batch_source["source_num_mask"],
            source_cat_mask=batch_source["source_cat_mask"],
        )
        z = model.sample_prior(condition, sample=True)
        decoded = model.decode(z, condition)
        num_parts.append(decoded["num_mean"].detach().cpu().numpy())
        cat_parts.append(
            _sample_categorical(
                decoded["cat_logits"],
                model.target_category_sizes,
                mode=categorical_mode,
            )
            .detach()
            .cpu()
            .numpy()
        )
    if cat_parts:
        cat = np.concatenate(cat_parts, axis=0)
    else:
        cat = np.empty((num_samples, 0), dtype=np.int64)
    return {"num": np.concatenate(num_parts, axis=0), "cat": cat}


def _repeat_source(
    source: dict[str, torch.Tensor],
    n: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        "source_num": source["source_num"].repeat(n, 1).to(device=device, dtype=torch.float32),
        "source_cat": source["source_cat"].repeat(n, 1).to(device=device, dtype=torch.long),
        "source_num_mask": source["source_num_mask"].repeat(n, 1).to(device=device, dtype=torch.float32),
        "source_cat_mask": source["source_cat_mask"].repeat(n, 1).to(device=device, dtype=torch.float32),
    }


def _plot_indicator_rates(summary: pd.DataFrame, path: Path) -> None:
    diseases = list(DISEASES)
    ddpm = [
        float(summary[(summary["disease"] == disease) & (summary["model"] == "ddpm")]["generated_positive_rate"].mean())
        for disease in diseases
    ]
    vae = [
        float(summary[(summary["disease"] == disease) & (summary["model"] == "vae")]["generated_positive_rate"].mean())
        for disease in diseases
    ]
    x = np.arange(len(diseases))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, ddpm, width, label="DDPM", color="#4C78A8")
    ax.bar(x + width / 2, vae, width, label="VAE", color="#F58518")
    ax.set_ylabel("Generated positive rate")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(diseases, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_indicator_rate_heatmap(summary: pd.DataFrame, path: Path) -> None:
    row_ids = sorted(summary["row_id"].drop_duplicates().astype(int).tolist())
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.45 * len(row_ids))), sharey=True)
    for ax, model in zip(axes, ["ddpm", "vae"], strict=True):
        pivot = (
            summary[summary["model"] == model]
            .pivot(index="row_id", columns="disease", values="generated_positive_rate")
            .reindex(index=row_ids, columns=list(DISEASES))
        )
        image = ax.imshow(pivot.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_title(model.upper())
        ax.set_xticks(np.arange(len(DISEASES)))
        ax.set_xticklabels(DISEASES, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(row_ids)))
        ax.set_yticklabels(row_ids)
        ax.set_xlabel("Disease")
    axes[0].set_ylabel("row_id")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Generated positive rate")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_disease(
    *,
    disease: str,
    ddpm: pd.DataFrame,
    vae: pd.DataFrame,
    metadata: pd.DataFrame,
    output_dir: Path,
) -> None:
    combined = pd.concat([ddpm, vae], ignore_index=True)
    _plot_indicator_distribution(disease, combined, output_dir / f"{disease}_indicator_distribution.png")
    numerical = _numerical_columns(combined, metadata)
    for column in numerical:
        _plot_numeric_histogram(disease, column, combined, output_dir / f"{disease}_{column}_hist.png")
    if len(numerical) >= 2:
        _plot_numeric_scatter(
            disease,
            numerical,
            combined,
            output_dir / f"{disease}_numerical_scatter.png",
        )


def _plot_indicator_distribution(disease: str, data: pd.DataFrame, path: Path) -> None:
    counts = (
        data.groupby(["model", "generated_indicator"])
        .size()
        .rename("count")
        .reset_index()
    )
    models = ["ddpm", "vae"]
    x = np.arange(len(models))
    width = 0.38
    negative = [
        _count_value(counts, model, 0) / max(1, len(data[data["model"] == model]))
        for model in models
    ]
    positive = [
        _count_value(counts, model, 1) / max(1, len(data[data["model"] == model]))
        for model in models
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, negative, width, label="0", color="#72B7B2")
    ax.bar(x + width / 2, positive, width, label="1", color="#E45756")
    ax.set_title(disease)
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(["DDPM", "VAE"])
    ax.legend(title="Indicator")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_numeric_histogram(disease: str, column: str, data: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, color in (("ddpm", "#4C78A8"), ("vae", "#F58518")):
        values = pd.to_numeric(data.loc[data["model"] == model, column], errors="coerce").dropna()
        ax.hist(values, bins=40, alpha=0.55, density=True, label=model.upper(), color=color)
    ax.set_title(f"{disease}: {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_numeric_scatter(
    disease: str,
    numerical: list[str],
    data: pd.DataFrame,
    path: Path,
) -> None:
    x_col, y_col = numerical[:2]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, model, color in zip(axes, ["ddpm", "vae"], ["#4C78A8", "#F58518"], strict=True):
        frame = data[data["model"] == model]
        ax.scatter(
            pd.to_numeric(frame[x_col], errors="coerce"),
            pd.to_numeric(frame[y_col], errors="coerce"),
            s=12,
            alpha=0.35,
            c=color,
            edgecolors="none",
        )
        ax.set_title(model.upper())
        ax.set_xlabel(x_col)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(y_col)
    fig.suptitle(f"{disease}: generated numerical scatter")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _numerical_columns(data: pd.DataFrame, metadata: pd.DataFrame) -> list[str]:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    columns = []
    for column in data.columns:
        if column not in metadata_by_name.index:
            continue
        if str(metadata_by_name.loc[column, "type"]) == "numerical":
            columns.append(column)
    return columns


def _count_value(counts: pd.DataFrame, model: str, value: int) -> int:
    match = counts[(counts["model"] == model) & (counts["generated_indicator"] == value)]
    if match.empty:
        return 0
    return int(match["count"].iloc[0])


def _true_label(labels: pd.DataFrame, row_id: int, disease: str) -> int | None:
    value = labels.iloc[row_id][disease]
    if pd.isna(value):
        return None
    return int(value)


def _write_run_info(
    path: Path,
    *,
    args: argparse.Namespace,
    selected_rows: list[dict[str, int]],
    helper: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    row_ids = [int(row["row_id"]) for row in selected_rows]
    payload = {
        "row_ids": row_ids,
        "split": args.split,
        "sample_index": int(args.sample_index),
        "num_source_rows": int(args.num_source_rows),
        "num_samples": int(args.num_samples),
        "seed": int(args.seed),
        "ddpm_root": args.ddpm_root,
        "vae_root": args.vae_root,
        "ddpm_state": args.ddpm_state,
        "vae_categorical_mode": args.categorical_mode,
        "helper": [
            {
                "row_id": int(row_id),
                "age": None if pd.isna(helper.iloc[row_id]["age"]) else float(helper.iloc[row_id]["age"]),
                "sex": None if pd.isna(helper.iloc[row_id]["sex"]) else str(helper.iloc[row_id]["sex"]),
            }
            for row_id in row_ids
        ],
        "true_labels": {
            disease: {
                str(row_id): _true_label(labels, row_id, disease)
                for row_id in row_ids
            }
            for disease in DISEASES
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
