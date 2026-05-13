"""Generate full test-set indicator tables from a Transformer DDPM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddpm_knhanes.config import load_config  # noqa: E402
from ddpm_knhanes.data.splits import make_train_validation_split_indices  # noqa: E402
from ddpm_knhanes.preprocessing.variables import load_metadata  # noqa: E402
from ddpm_knhanes.training.dataset import load_conditional_tabular_dataset  # noqa: E402
from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import (  # noqa: E402
    _resolve_device,
    _restore_target_values,
)
from scripts.train_ddpm.train_mlp import _build_model_stack, _load_info  # noqa: E402


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    if args.disease_subdir:
        model_dir = model_dir / args.disease_subdir
        output_dir = output_dir / args.disease_subdir
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    config_path = _find_config_path(model_dir)
    config = load_config(config_path)
    checkpoint = torch.load(model_dir / "checkpoint_best.pt", map_location="cpu")
    if checkpoint.get("config") is not None:
        config = checkpoint["config"]

    metadata = load_metadata(args.metadata_path)
    info = _load_info(config)
    target_info = info["roles"][str(config["data"]["target"]["role"])]
    dataset = load_conditional_tabular_dataset(config, split="test")
    row_ids = _test_row_ids_for_loaded_dataset(config)
    if len(row_ids) != len(dataset):
        raise ValueError(
            f"reconstructed row_ids ({len(row_ids)}) != loaded test dataset ({len(dataset)})."
        )

    source = _select_source_tensors(dataset)
    source_encoder, diffusion = _build_model_stack(config, info)
    if source_encoder is not None:
        raise ValueError("Expected Transformer DDPM without a separate source encoder.")
    state_key = "ema_model_state_dict" if args.state == "ema" else "model_state_dict"
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    device = _resolve_device(args.device)
    diffusion.to(device).eval()

    manifest_rows = []
    for sample_index in range(args.num_samples):
        sample_id = sample_index + 1
        if sample_id < args.sample_start or sample_id > args.sample_end:
            continue
        output_path = samples_dir / f"sample_{sample_id:03d}.parquet"
        if output_path.exists() and not args.overwrite:
            print(f"skip existing sample={sample_id}/{args.num_samples}: {output_path}", flush=True)
            manifest_rows.append({"sample": sample_id, "path": str(output_path), "rows": len(row_ids)})
            continue

        torch.manual_seed(args.seed + sample_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + sample_index)
        print(f"generate sample={sample_id}/{args.num_samples}", flush=True)
        generated = _sample_targets(
            diffusion=diffusion,
            source=source,
            batch_size=args.batch_size,
            device=device,
        )
        restored = _restore_target_values(
            config=config,
            target_info=target_info,
            num=generated["num"],
            cat=generated["cat"],
            metadata=metadata,
        )
        frame = restored.copy()
        frame.insert(0, "row_id", row_ids)
        frame.insert(1, "sample", sample_id)
        frame.to_parquet(output_path, index=False)
        manifest_rows.append({"sample": sample_id, "path": str(output_path), "rows": len(frame)})
        print(f"saved {output_path}", flush=True)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    _write_run_info(
        output_dir=output_dir,
        args=args,
        config_path=config_path,
        checkpoint=checkpoint,
        n_rows=len(row_ids),
        target_info=target_info,
    )
    print(f"saved manifest: {output_dir / 'manifest.csv'}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="outputs/ddpm_transformer_small")
    parser.add_argument(
        "--disease-subdir",
        help="Optional disease subdirectory under model-dir and output-dir.",
    )
    parser.add_argument("--output-dir", default="outputs/ddpm_transformer_small/generated_test_indicators")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--state", choices=["model", "ema"], default="model")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--sample-start", type=int, default=1)
    parser.add_argument("--sample-end", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _find_config_path(model_dir: Path) -> Path:
    candidates = [
        model_dir / "train_ddpm_transformer_small.yaml",
        model_dir / "train_ddpm_mlp.yaml",
        *sorted(model_dir.glob("train_ddpm_transformer*.yaml")),
        *sorted(model_dir.glob("train_ddpm*.yaml")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Transformer config not found in {model_dir}")


def _test_row_ids_for_loaded_dataset(config: dict[str, Any]) -> np.ndarray:
    data_config = config["data"]
    target_name = str(data_config["target"]["dataset"])
    target_dir = Path(str(data_config["dataset_root"])) / target_name
    info = json.loads((target_dir / "info.json").read_text(encoding="utf-8"))
    split_indices = make_train_validation_split_indices(
        n_rows=int(info["n_rows"]),
        train_ratio=float(info["train_ratio"]),
        validation_ratio=float(info["validation_ratio"]),
        test_ratio=float(info["test_ratio"]),
        seed=int(info["seed"]),
    )
    row_ids = split_indices["test"]
    valid_mask = pd.read_parquet(target_dir / "test_valid_value_mask.parquet")
    columns = list(info.get("numerical_features", [])) + list(info.get("categorical_features", []))
    keep = valid_mask[columns].astype(bool).all(axis=1).to_numpy()
    return row_ids[keep]


def _select_source_tensors(dataset: Any) -> dict[str, torch.Tensor]:
    return {
        "source_num": dataset.source_num,
        "source_cat": dataset.source_cat,
        "source_num_mask": dataset.source_num_mask,
        "source_cat_mask": dataset.source_cat_mask,
    }


@torch.no_grad()
def _sample_targets(
    *,
    diffusion: torch.nn.Module,
    source: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    n_rows = int(source["source_num"].shape[0])
    generated_num = []
    generated_cat = []
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        model_kwargs = {
            "source_num": source["source_num"][start:end].to(device=device, dtype=torch.float32),
            "source_cat": source["source_cat"][start:end].to(device=device, dtype=torch.long),
            "source_num_mask": source["source_num_mask"][start:end].to(device=device, dtype=torch.float32),
            "source_cat_mask": source["source_cat_mask"][start:end].to(device=device, dtype=torch.float32),
        }
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            sample = diffusion.sample(batch_size=end - start, model_kwargs=model_kwargs)
        generated_num.append(sample["num"].detach().cpu().numpy())
        generated_cat.append(sample["cat"].detach().cpu().numpy())
    return {
        "num": np.concatenate(generated_num, axis=0) if generated_num else np.empty((0, 0)),
        "cat": np.concatenate(generated_cat, axis=0) if generated_cat else np.empty((0, 0), dtype=np.int64),
    }


def _write_run_info(
    *,
    output_dir: Path,
    args: argparse.Namespace,
    config_path: Path,
    checkpoint: dict[str, Any],
    n_rows: int,
    target_info: dict[str, Any],
) -> None:
    payload = {
        "model_dir": args.model_dir,
        "config_path": str(config_path),
        "checkpoint": "checkpoint_best.pt",
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "checkpoint_best_valid_loss": float(checkpoint.get("best_valid_loss", float("nan"))),
        "state": args.state,
        "num_samples": int(args.num_samples),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "n_rows": int(n_rows),
        "numerical_features": list(target_info["numerical_features"]),
        "categorical_features": list(target_info["categorical_features"]),
    }
    with (output_dir / "run_info.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
