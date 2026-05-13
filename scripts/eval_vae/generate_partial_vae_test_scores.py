"""Generate disease-probability test scores from Partial VAE latent samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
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
from ddpm_knhanes.models.partial_vae import MixedTypePartialVAE  # noqa: E402
from ddpm_knhanes.preprocessing.variables import (  # noqa: E402
    load_metadata,
    normalize_code,
    split_codes,
)
from ddpm_knhanes.training.partial_vae import _load_unified_arrays  # noqa: E402
from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import (  # noqa: E402
    DISEASES,
    _label_prediction,
    _load_helper,
    _resolve_device,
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
    parser.add_argument("--model-dir", default="outputs/partial_vae_mixed")
    parser.add_argument("--output-dir", default="outputs/partial_vae_mixed/test_scores")
    parser.add_argument(
        "--checkpoint",
        default="checkpoint_best.pt",
        help="Checkpoint filename inside --model-dir.",
    )
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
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
) -> dict[str, pd.DataFrame]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    checkpoint_path = model_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    config = _load_checkpoint_config(model_dir, checkpoint)
    schema = dict(checkpoint.get("schema") or _load_schema(model_dir))
    dataset_root = Path(str(config["data"]["dataset_root"]))
    dataset_names = list(config["data"]["datasets"])
    target_dataset = "disease_indicator"
    if target_dataset not in dataset_names:
        raise ValueError("Partial VAE config must include disease_indicator dataset.")

    arrays = _load_unified_arrays(
        dataset_root=dataset_root,
        dataset_names=dataset_names,
        split="test",
    )
    target_info = _read_info(dataset_root / target_dataset)
    row_ids, keep = _test_row_ids_and_keep(target_info, dataset_root / target_dataset)
    if len(keep) != len(arrays["num"]):
        raise ValueError(
            f"test keep mask length ({len(keep)}) != unified test rows ({len(arrays['num'])})."
        )

    selected = np.flatnonzero(keep)
    if max_rows is not None and len(selected) > max_rows:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(selected, size=max_rows, replace=False))
    row_ids = row_ids[selected]

    selected_arrays = {
        key: value[torch.as_tensor(selected, dtype=torch.long)]
        for key, value in arrays.items()
    }
    source_masks = _source_only_masks(
        schema=schema,
        dataset_names=dataset_names,
        target_dataset=target_dataset,
        num_mask=selected_arrays["num_mask"],
        cat_mask=selected_arrays["cat_mask"],
    )

    model = _build_model(config, schema)
    model.load_state_dict(checkpoint["model_state_dict"])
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
        generated = _sample_disease_indicators(
            model=model,
            arrays=selected_arrays,
            source_masks=source_masks,
            schema=schema,
            target_info=target_info,
            dataset_root=dataset_root,
            batch_size=batch_size,
            device=torch_device,
            metadata=metadata,
            categorical_mode=categorical_mode,
        )
        for disease in diseases:
            positive_counts[disease] += _label_prediction(
                disease=disease,
                target=generated,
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
    config_path = model_dir / "train_partial_vae.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return load_config(config_path)


def _load_schema(model_dir: Path) -> dict[str, Any]:
    schema_path = model_dir / "schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _build_model(config: dict[str, Any], schema: dict[str, Any]) -> MixedTypePartialVAE:
    model_config = config["model"]
    return MixedTypePartialVAE(
        n_num_features=len(schema["numerical_features"]),
        category_sizes=[int(size) for size in schema["category_sizes"]],
        token_dim=int(model_config["token_dim"]),
        latent_dim=int(model_config["latent_dim"]),
        pnp_identity_dim=int(model_config.get("pnp_identity_dim", 10)),
        token_hidden_layers=model_config.get("token_hidden_layers", []),
        encoder_hidden_layers=model_config.get("encoder_hidden_layers", []),
        decoder_hidden_layers=model_config.get("decoder_hidden_layers", []),
    )


def _test_row_ids_and_keep(
    target_info: dict[str, Any],
    target_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    split_indices = make_train_validation_split_indices(
        n_rows=int(target_info["n_rows"]),
        train_ratio=float(target_info["train_ratio"]),
        validation_ratio=float(target_info["validation_ratio"]),
        test_ratio=float(target_info["test_ratio"]),
        seed=int(target_info["seed"]),
    )
    row_ids = split_indices["test"]
    valid_mask = pd.read_parquet(target_dir / "test_valid_value_mask.parquet")
    columns = list(target_info.get("numerical_features", [])) + list(
        target_info.get("categorical_features", [])
    )
    keep = valid_mask[columns].astype(bool).all(axis=1).to_numpy()
    return row_ids, keep


def _source_only_masks(
    *,
    schema: dict[str, Any],
    dataset_names: list[str],
    target_dataset: str,
    num_mask: torch.Tensor,
    cat_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    source_prefixes = tuple(
        f"{dataset_name}__"
        for dataset_name in dataset_names
        if dataset_name != target_dataset
    )
    num_keep = torch.tensor(
        [
            feature.startswith(source_prefixes)
            for feature in schema["numerical_features"]
        ],
        dtype=num_mask.dtype,
    )
    cat_keep = torch.tensor(
        [
            feature.startswith(source_prefixes)
            for feature in schema["categorical_features"]
        ],
        dtype=cat_mask.dtype,
    )
    return {
        "num_mask": num_mask * num_keep.unsqueeze(0),
        "cat_mask": cat_mask * cat_keep.unsqueeze(0),
    }


@torch.no_grad()
def _sample_disease_indicators(
    *,
    model: MixedTypePartialVAE,
    arrays: dict[str, torch.Tensor],
    source_masks: dict[str, torch.Tensor],
    schema: dict[str, Any],
    target_info: dict[str, Any],
    dataset_root: Path,
    batch_size: int,
    device: torch.device,
    metadata: pd.DataFrame,
    categorical_mode: str,
) -> pd.DataFrame:
    n_rows = int(arrays["num"].shape[0])
    target_num_indices = _feature_indices(
        schema["numerical_features"],
        "disease_indicator",
        target_info["numerical_features"],
    )
    target_cat_indices = _feature_indices(
        schema["categorical_features"],
        "disease_indicator",
        target_info["categorical_features"],
    )
    generated_num = []
    generated_cat = []
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        num = arrays["num"][start:end].to(device=device, dtype=torch.float32)
        cat = arrays["cat"][start:end].to(device=device, dtype=torch.long)
        num_mask = source_masks["num_mask"][start:end].to(device=device, dtype=torch.float32)
        cat_mask = source_masks["cat_mask"][start:end].to(device=device, dtype=torch.float32)
        mu, logvar = model.encode(
            num=num,
            cat=cat,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        decoded = model.decode(z)
        generated_num.append(
            decoded["num_mean"][:, target_num_indices].detach().cpu().numpy()
        )
        generated_cat.append(
            _sample_categorical(
                decoded["cat_logits"],
                model.category_sizes,
                target_cat_indices,
                mode=categorical_mode,
            )
            .detach()
            .cpu()
            .numpy()
        )
    num = np.concatenate(generated_num, axis=0) if generated_num else np.empty((0, 0))
    cat = (
        np.concatenate(generated_cat, axis=0)
        if generated_cat
        else np.empty((0, 0), dtype=np.int64)
    )
    return _restore_disease_indicator_values(
        dataset_root=dataset_root,
        target_info=target_info,
        num=num,
        cat=cat,
        metadata=metadata,
    )


def _feature_indices(
    schema_features: list[str],
    dataset_name: str,
    raw_features: list[str],
) -> list[int]:
    by_name = {feature: index for index, feature in enumerate(schema_features)}
    indices = []
    for raw_feature in raw_features:
        feature = f"{dataset_name}__{raw_feature}"
        if feature not in by_name:
            raise ValueError(f"Schema is missing feature: {feature}")
        indices.append(by_name[feature])
    return indices


def _sample_categorical(
    cat_logits: torch.Tensor,
    category_sizes: list[int],
    target_indices: list[int],
    *,
    mode: str,
) -> torch.Tensor:
    all_values = []
    offset = 0
    for size in category_sizes:
        logits = cat_logits[:, offset : offset + size]
        if mode == "argmax":
            values = logits.argmax(dim=1)
        else:
            values = torch.distributions.Categorical(logits=logits).sample()
        all_values.append(values)
        offset += size
    if not all_values:
        return torch.empty((cat_logits.shape[0], 0), device=cat_logits.device, dtype=torch.long)
    stacked = torch.stack(all_values, dim=1)
    return stacked[:, target_indices]


def _restore_disease_indicator_values(
    *,
    dataset_root: Path,
    target_info: dict[str, Any],
    num: np.ndarray,
    cat: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    columns: dict[str, Any] = {}
    numerical_features = list(target_info["numerical_features"])
    if numerical_features:
        restored_num = _inverse_numerical(dataset_root, numerical_features, num)
        for index, feature in enumerate(numerical_features):
            columns[feature] = restored_num[:, index]

    categorical_features = list(target_info["categorical_features"])
    if categorical_features:
        metadata_by_name = metadata.set_index("variable_name", drop=False)
        for index, feature in enumerate(categorical_features):
            classes = split_codes(metadata_by_name.loc[feature, "classes"])
            columns[feature] = [
                _normalized_code_text(classes[value])
                if 0 <= value < len(classes)
                else None
                for value in cat[:, index]
            ]
    return pd.DataFrame(columns)


def _inverse_numerical(
    dataset_root: Path,
    numerical_features: list[str],
    values: np.ndarray,
) -> np.ndarray:
    transformer_path = (
        dataset_root
        / "disease_indicator"
        / "gaussian_quantile_transformers.joblib"
    )
    transformers = joblib.load(transformer_path)
    restored = values.astype(np.float64, copy=True)
    for index, feature in enumerate(numerical_features):
        transformer = transformers.get(feature)
        if transformer is not None:
            restored[:, index] = transformer.inverse_transform(
                values[:, index].reshape(-1, 1)
            ).reshape(-1)
    return restored


def _normalized_code_text(value: Any) -> str | None:
    code = normalize_code(value)
    if code is None:
        return None
    return code[1]


def _read_info(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found: {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
