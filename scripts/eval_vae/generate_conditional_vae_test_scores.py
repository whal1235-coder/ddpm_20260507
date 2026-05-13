"""Generate disease-probability split scores from Conditional VAE samples."""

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
from ddpm_knhanes.models import ConditionalMixedTypeVAE  # noqa: E402
from ddpm_knhanes.preprocessing.variables import load_metadata  # noqa: E402
from ddpm_knhanes.training.dataset import load_conditional_tabular_dataset  # noqa: E402
from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import (  # noqa: E402
    DISEASES,
    _label_prediction,
    _load_helper,
    _resolve_device,
    _restore_target_values,
)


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
        checkpoint_name=args.checkpoint,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
        max_rows=args.max_rows,
        categorical_mode=args.categorical_mode,
        split=args.split,
    )
    for disease, frame in scores.items():
        path = output_dir / f"{disease}.csv"
        if path.exists() and not args.overwrite:
            print(f"skip existing: {path}", flush=True)
            continue
        frame.to_csv(path, index=False)
        print(f"saved {path}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="outputs/conditional_vae_disease_indicator")
    parser.add_argument("--output-dir", default="outputs/conditional_vae_disease_indicator/test_scores_sample32")
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-rows", type=int, help="Optional row cap for smoke runs.")
    parser.add_argument(
        "--categorical-mode",
        choices=["sample", "argmax"],
        default="sample",
        help="How to turn decoder categorical logits into generated classes.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _generate_scores(
    *,
    model_dir: Path,
    labels: pd.DataFrame,
    helper: pd.DataFrame,
    metadata: pd.DataFrame,
    diseases: list[str],
    checkpoint_name: str,
    batch_size: int,
    num_samples: int,
    seed: int,
    device: str,
    max_rows: int | None,
    categorical_mode: str,
    split: str,
) -> dict[str, pd.DataFrame]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    checkpoint_path = model_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = _load_checkpoint_config(model_dir, checkpoint)
    schema = dict(checkpoint.get("schema") or _load_schema(model_dir))
    target_info = schema["target"]

    dataset = load_conditional_tabular_dataset(config, split=split)
    row_ids = _row_ids_for_loaded_dataset(config, split=split)
    if len(row_ids) != len(dataset):
        raise ValueError(
            f"reconstructed row_ids ({len(row_ids)}) != loaded {split} dataset ({len(dataset)})."
        )

    selected = np.arange(len(row_ids))
    if max_rows is not None and len(selected) > max_rows:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(selected, size=max_rows, replace=False))
    row_ids = row_ids[selected]
    source = _select_source_tensors(dataset, selected)

    model = _build_model(config, schema)
    _load_model_state(model, checkpoint["model_state_dict"])
    torch_device = _resolve_device(device)
    model.to(torch_device).eval()

    helper_rows = helper.iloc[row_ids].reset_index(drop=True)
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
            model=model,
            source=source,
            batch_size=batch_size,
            device=torch_device,
            categorical_mode=categorical_mode,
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


def _load_checkpoint_config(model_dir: Path, checkpoint: dict[str, Any]) -> dict[str, Any]:
    if checkpoint.get("config") is not None:
        return dict(checkpoint["config"])
    config_path = model_dir / "train_conditional_vae.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return load_config(config_path)


def _load_schema(model_dir: Path) -> dict[str, Any]:
    schema_path = model_dir / "schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _build_model(config: dict[str, Any], schema: dict[str, Any]) -> ConditionalMixedTypeVAE:
    model_config = config["model"]
    return ConditionalMixedTypeVAE(
        source_n_num_features=len(schema["source"]["numerical_features"]),
        source_category_sizes=[int(size) for size in schema["source"]["category_sizes"]],
        target_n_num_features=len(schema["target"]["numerical_features"]),
        target_category_sizes=[int(size) for size in schema["target"]["category_sizes"]],
        source_encoder_config=model_config["source_encoder"],
        latent_dim=int(model_config["latent_dim"]),
        encoder_hidden_layers=model_config.get("encoder_hidden_layers", []),
        prior_hidden_layers=model_config.get(
            "prior_hidden_layers",
            model_config.get("encoder_hidden_layers", []),
        ),
        decoder_hidden_layers=model_config.get("decoder_hidden_layers", []),
        dropout=float(model_config.get("dropout", 0.0)),
        activation=str(model_config.get("activation", "relu")),
        batch_norm=bool(model_config.get("batch_norm", False)),
    )


def _load_model_state(
    model: ConditionalMixedTypeVAE,
    state_dict: dict[str, torch.Tensor],
) -> None:
    result = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {"target_num_loss_weights", "target_cat_loss_weights"}
    missing = set(result.missing_keys) - allowed_missing
    unexpected = set(result.unexpected_keys)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing={sorted(missing)}")
        if unexpected:
            details.append(f"unexpected={sorted(unexpected)}")
        raise RuntimeError("Incompatible checkpoint state dict: " + ", ".join(details))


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
        return _limit_row_ids(row_ids, data_config)

    valid_mask = pd.read_parquet(target_dir / f"{split}_valid_value_mask.parquet")
    columns = list(info.get("numerical_features", [])) + list(
        info.get("categorical_features", [])
    )
    if not columns:
        return _limit_row_ids(row_ids, data_config)
    keep = valid_mask[columns].astype(bool).all(axis=1).to_numpy()
    return _limit_row_ids(row_ids[keep], data_config)


def _limit_row_ids(row_ids: np.ndarray, data_config: dict[str, Any]) -> np.ndarray:
    max_rows = data_config.get("max_rows_per_split")
    if max_rows is None:
        return row_ids
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("data.max_rows_per_split must be positive when set.")
    return row_ids[:max_rows]


def _select_source_tensors(dataset: Any, selected: np.ndarray) -> dict[str, torch.Tensor]:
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
    model: ConditionalMixedTypeVAE,
    source: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    categorical_mode: str,
) -> dict[str, np.ndarray]:
    n_rows = int(source["source_num"].shape[0])
    generated_num = []
    generated_cat = []
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        source_num = source["source_num"][start:end].to(device=device, dtype=torch.float32)
        source_cat = source["source_cat"][start:end].to(device=device, dtype=torch.long)
        source_num_mask = source["source_num_mask"][start:end].to(device=device, dtype=torch.float32)
        source_cat_mask = source["source_cat_mask"][start:end].to(device=device, dtype=torch.float32)
        condition = model.encode_condition(
            source_num=source_num,
            source_cat=source_cat,
            source_num_mask=source_num_mask,
            source_cat_mask=source_cat_mask,
        )
        z = model.sample_prior(condition, sample=True)
        decoded = model.decode(z, condition)
        generated_num.append(decoded["num_mean"].detach().cpu().numpy())
        generated_cat.append(
            _sample_categorical(
                decoded["cat_logits"],
                model.target_category_sizes,
                mode=categorical_mode,
            )
            .detach()
            .cpu()
            .numpy()
        )
    return {
        "num": np.concatenate(generated_num, axis=0) if generated_num else np.empty((0, 0)),
        "cat": (
            np.concatenate(generated_cat, axis=0)
            if generated_cat
            else np.empty((0, 0), dtype=np.int64)
        ),
    }


def _sample_categorical(
    cat_logits: torch.Tensor,
    category_sizes: list[int],
    *,
    mode: str,
) -> torch.Tensor:
    values = []
    offset = 0
    for size in category_sizes:
        logits = cat_logits[:, offset : offset + size]
        observed_logits = logits.clone()
        observed_logits[:, 0] = -torch.inf
        if mode == "argmax":
            value = observed_logits.argmax(dim=1)
        else:
            value = torch.distributions.Categorical(logits=observed_logits).sample()
        values.append(value)
        offset += size
    if not values:
        return torch.empty((cat_logits.shape[0], 0), device=cat_logits.device, dtype=torch.long)
    return torch.stack(values, dim=1)


if __name__ == "__main__":
    main()
