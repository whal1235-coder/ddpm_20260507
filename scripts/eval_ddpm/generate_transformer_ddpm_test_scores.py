"""Generate disease-probability test scores from a joint Transformer DDPM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    DISEASES,
    _label_prediction,
    _load_helper,
    _resolve_device,
    _restore_target_values,
)
from scripts.train_ddpm.train_mlp import _build_model_stack, _load_info  # noqa: E402


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    helper = _load_helper(args)
    metadata = load_metadata(args.metadata_path)

    scores = _generate_scores(
        model_dir=Path(args.model_dir),
        labels=labels,
        helper=helper,
        metadata=metadata,
        diseases=args.diseases,
        state=args.state,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
        max_rows=args.max_rows,
    )
    for disease, frame in scores.items():
        path = output_dir / f"{disease}.csv"
        frame.to_csv(path, index=False)
        print(f"saved {path}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="outputs/ddpm_transformer_small")
    parser.add_argument("--output-dir", default="outputs/ddpm_transformer_small/test_scores")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--state", choices=["model", "ema"], default="model")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-rows", type=int, help="Optional row cap for smoke runs.")
    return parser.parse_args()


def _generate_scores(
    *,
    model_dir: Path,
    labels: pd.DataFrame,
    helper: pd.DataFrame,
    metadata: pd.DataFrame,
    diseases: list[str],
    state: str,
    batch_size: int,
    num_samples: int,
    seed: int,
    device: str,
    max_rows: int | None,
) -> dict[str, pd.DataFrame]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    config_path = model_dir / "train_ddpm_transformer_small.yaml"
    if not config_path.exists():
        candidates = sorted(model_dir.glob("train_ddpm_transformer*.yaml"))
        if not candidates:
            raise FileNotFoundError(f"Transformer config not found in {model_dir}")
        config_path = candidates[0]
    checkpoint_path = model_dir / "checkpoint_best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config = load_config(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("config") is not None:
        config = checkpoint["config"]

    info = _load_info(config)
    target_info = info["roles"][str(config["data"]["target"]["role"])]
    dataset = load_conditional_tabular_dataset(config, split="test")
    row_ids = _test_row_ids_for_loaded_dataset(config)
    if len(row_ids) != len(dataset):
        raise ValueError(
            f"reconstructed row_ids ({len(row_ids)}) != loaded test dataset ({len(dataset)})."
        )

    selected = np.arange(len(row_ids))
    if max_rows is not None and len(selected) > max_rows:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(selected, size=max_rows, replace=False))
    row_ids = row_ids[selected]
    source = _select_source_tensors(dataset, selected)
    helper_rows = helper.iloc[row_ids].reset_index(drop=True)

    source_encoder, diffusion = _build_model_stack(config, info)
    if source_encoder is not None:
        raise ValueError("Expected a Transformer DDPM without a separate source encoder.")
    state_key = "ema_model_state_dict" if state == "ema" else "model_state_dict"
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    torch_device = _resolve_device(device)
    diffusion.to(torch_device).eval()

    positive_counts = {
        disease: np.zeros(len(row_ids), dtype=np.int64)
        for disease in diseases
    }
    for sample_index in range(num_samples):
        torch.manual_seed(seed + sample_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + sample_index)
        print(f"sample={sample_index + 1}/{num_samples}", flush=True)
        generated = _sample_targets(
            diffusion=diffusion,
            source=source,
            batch_size=batch_size,
            device=torch_device,
        )
        restored = _restore_target_values(
            config=config,
            target_info=target_info,
            num=generated["num"],
            cat=generated["cat"],
            metadata=metadata,
        )
        for disease in diseases:
            positive_counts[disease] += _label_prediction(
                disease=disease,
                target=restored,
                helper=helper_rows,
            ).to_numpy(dtype=np.int64)

    outputs = {}
    for disease in diseases:
        outputs[disease] = pd.DataFrame(
            {
                "row_id": row_ids,
                "y_true": labels.iloc[row_ids][disease].to_numpy(),
                "disease_probability": positive_counts[disease] / float(num_samples),
                "positive_samples": positive_counts[disease],
                "num_samples": int(num_samples),
            }
        )
    return outputs


def _test_row_ids_for_loaded_dataset(config: dict) -> np.ndarray:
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


def _select_source_tensors(dataset, selected: np.ndarray) -> dict[str, torch.Tensor]:
    index = torch.as_tensor(selected, dtype=torch.long)
    return {
        "source_num": dataset.source_num[index],
        "source_cat": dataset.source_cat[index],
        "source_num_mask": dataset.source_num_mask[index],
        "source_cat_mask": dataset.source_cat_mask[index],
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


if __name__ == "__main__":
    main()
