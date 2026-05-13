"""Save Conditional VAE generated target-value samples for split rows."""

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

from ddpm_knhanes.data.splits import make_train_validation_split_indices  # noqa: E402
from ddpm_knhanes.preprocessing.variables import load_metadata  # noqa: E402
from ddpm_knhanes.training.dataset import load_conditional_tabular_dataset  # noqa: E402
from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import (  # noqa: E402
    _resolve_device,
    _restore_target_values,
)
from scripts.eval_vae.generate_conditional_vae_test_scores import (  # noqa: E402
    _build_model,
    _load_checkpoint_config,
    _load_schema,
    _sample_targets,
    _select_source_tensors,
)


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = model_dir / args.checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = _load_checkpoint_config(model_dir, checkpoint)
    schema = dict(checkpoint.get("schema") or _load_schema(model_dir))
    target_info = schema["target"]
    metadata = load_metadata(args.metadata_path)

    dataset = load_conditional_tabular_dataset(config, split=args.split)
    row_ids = _row_ids_for_loaded_dataset(config, split=args.split)
    if len(row_ids) != len(dataset):
        raise ValueError(
            f"reconstructed row_ids ({len(row_ids)}) != loaded {args.split} dataset ({len(dataset)})."
        )

    selected = np.arange(len(row_ids))
    row_ids = row_ids[selected]
    source = _select_source_tensors(dataset, selected)

    model = _build_model(config, schema)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = _resolve_device(args.device)
    model.to(device).eval()

    manifest_rows = []
    for sample_index in range(args.num_samples):
        sample_id = sample_index + 1
        output_path = samples_dir / f"sample_{sample_id:03d}.parquet"
        if output_path.exists() and not args.overwrite:
            print(f"skip existing sample={sample_id}/{args.num_samples}: {output_path}", flush=True)
            manifest_rows.append({"sample": sample_id, "path": str(output_path), "rows": len(row_ids)})
            continue
        torch.manual_seed(args.seed + sample_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + sample_index)
        generated = _sample_targets(
            model=model,
            source=source,
            batch_size=args.batch_size,
            device=device,
            categorical_mode=args.categorical_mode,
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
        print(f"saved sample={sample_id}/{args.num_samples}: {output_path}", flush=True)

    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest.csv", index=False)
    print(f"saved manifest: {output_dir / 'manifest.csv'}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--categorical-mode",
        choices=["sample", "argmax"],
        default="sample",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
    columns = list(info.get("numerical_features", [])) + list(
        info.get("categorical_features", [])
    )
    if not columns:
        return row_ids
    keep = valid_mask[columns].astype(bool).all(axis=1).to_numpy()
    return row_ids[keep]


if __name__ == "__main__":
    main()
