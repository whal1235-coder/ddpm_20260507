"""Train a source-conditioned mixed-type VAE from a YAML config."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ddpm_knhanes.config import load_config
from ddpm_knhanes.models import ConditionalMixedTypeVAE
from ddpm_knhanes.training import (
    ConditionalVAETrainer,
    create_conditional_dataloader,
)


def main() -> None:
    args = _parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    _apply_overrides(config, args)

    seed = int(config.get("seed", 42))
    _set_seed(seed)
    device = _resolve_device(str(config.get("device", "cuda")))
    output_dir = Path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / config_path.name)

    schema = _load_conditional_schema(config)
    model_config = config["model"]
    source_encoder_config = model_config["source_encoder"]
    model = ConditionalMixedTypeVAE(
        source_n_num_features=len(schema["source"]["numerical_features"]),
        source_category_sizes=schema["source"]["category_sizes"],
        target_n_num_features=len(schema["target"]["numerical_features"]),
        target_category_sizes=schema["target"]["category_sizes"],
        source_encoder_config=source_encoder_config,
        latent_dim=int(model_config["latent_dim"]),
        encoder_hidden_layers=model_config.get("encoder_hidden_layers", []),
        prior_hidden_layers=model_config.get(
            "prior_hidden_layers",
            model_config.get("encoder_hidden_layers", []),
        ),
        decoder_hidden_layers=model_config.get("decoder_hidden_layers", []),
        target_num_loss_weights=schema["target"]["num_loss_weights"],
        target_cat_loss_weights=schema["target"]["cat_loss_weights"],
        dropout=float(model_config.get("dropout", 0.0)),
        activation=str(model_config.get("activation", "relu")),
        batch_norm=bool(model_config.get("batch_norm", False)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"].get("weight_decay", 0.0)),
    )
    train_loader = create_conditional_dataloader(
        config,
        split="train",
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["train"].get("num_workers", 0)),
        seed=seed,
    )
    valid_loader = create_conditional_dataloader(
        config,
        split="valid",
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["train"].get("num_workers", 0)),
        seed=seed,
    )
    trainer = ConditionalVAETrainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        output_dir=output_dir,
        config=config,
        schema=schema,
        steps=int(config["train"]["steps"]),
        beta=float(config["train"].get("beta", 1.0)),
        gradient_clip_norm=float(config["train"].get("gradient_clip_norm", 0.0)),
        mixed_precision=bool(config["train"].get("mixed_precision", False)),
        log_every=int(config["logging"].get("log_every", 100)),
        validate_every=int(config["logging"].get("validate_every", 1000)),
        checkpoint_every=int(config["logging"].get("checkpoint_every", 5000)),
        save_best=bool(config["logging"].get("save_best", True)),
        masked_target_dropout=float(config["train"].get("masked_target_dropout", 0.0)),
    )

    print(
        "conditional VAE setup: "
        f"device={device}, steps={config['train']['steps']}, "
        f"batch_size={config['train']['batch_size']}, "
        f"source_num={len(schema['source']['numerical_features'])}, "
        f"source_cat={len(schema['source']['categorical_features'])}, "
        f"target_num={len(schema['target']['numerical_features'])}, "
        f"target_cat={len(schema['target']['categorical_features'])}, "
        f"target_num_weight_range={_format_weight_range(schema['target']['num_loss_weights'])}, "
        f"target_cat_weight_range={_format_weight_range(schema['target']['cat_loss_weights'])}, "
        f"condition_dim={model.condition_dim}, "
        f"latent_dim={model.latent_dim}, "
        f"beta={config['train'].get('beta', 1.0)}, "
        f"masked_target_dropout={config['train'].get('masked_target_dropout', 0.0)}"
    )
    trainer.fit()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/train/train_conditional_vae.yaml",
        help="Path to Conditional VAE training config.",
    )
    parser.add_argument("--data-root", help="Override data.dataset_root.")
    parser.add_argument(
        "--source-datasets",
        nargs="+",
        help="Preprocessed source dataset names, e.g. questionnaire dietary.",
    )
    parser.add_argument("--target-dataset", help="Preprocessed target dataset name.")
    parser.add_argument("--steps", type=int, help="Override train.steps.")
    parser.add_argument("--batch-size", type=int, help="Override train.batch_size.")
    parser.add_argument("--device", help="Override device.")
    parser.add_argument("--output-dir", help="Override output_dir.")
    parser.add_argument("--beta", type=float, help="Override train.beta.")
    parser.add_argument(
        "--masked-target-dropout",
        type=float,
        help="Override train.masked_target_dropout.",
    )
    parser.add_argument("--log-every", type=int, help="Override logging.log_every.")
    parser.add_argument(
        "--validate-every",
        type=int,
        help="Override logging.validate_every.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        help="Override logging.checkpoint_every.",
    )
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        help="Limit rows per split for smoke tests.",
    )
    parser.add_argument("--num-workers", type=int, help="Override train.num_workers.")
    return parser.parse_args()


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.data_root is not None:
        config.setdefault("data", {})["dataset_root"] = args.data_root
    if args.source_datasets is not None:
        config.setdefault("data", {}).setdefault("condition", {})[
            "datasets"
        ] = args.source_datasets
    if args.target_dataset is not None:
        config.setdefault("data", {}).setdefault("target", {})["dataset"] = args.target_dataset
    if args.max_rows_per_split is not None:
        config.setdefault("data", {})["max_rows_per_split"] = args.max_rows_per_split
    if args.steps is not None:
        config["train"]["steps"] = args.steps
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["train"]["num_workers"] = args.num_workers
    if args.device is not None:
        config["device"] = args.device
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.beta is not None:
        config["train"]["beta"] = args.beta
    if args.masked_target_dropout is not None:
        config["train"]["masked_target_dropout"] = args.masked_target_dropout
    if args.log_every is not None:
        config["logging"]["log_every"] = args.log_every
    if args.validate_every is not None:
        config["logging"]["validate_every"] = args.validate_every
    if args.checkpoint_every is not None:
        config["logging"]["checkpoint_every"] = args.checkpoint_every


def _load_conditional_schema(config: dict[str, Any]) -> dict[str, Any]:
    data_config = config["data"]
    dataset_root = Path(str(data_config["dataset_root"]))
    condition_config = data_config["condition"]
    target_config = data_config["target"]
    source = _combine_preprocessed_infos(
        dataset_root,
        list(condition_config.get("datasets", [])),
        include_loss_weights=False,
        min_observed_rate=_optional_float(condition_config.get("min_observed_rate")),
    )
    target = _combine_preprocessed_infos(
        dataset_root,
        [str(target_config["dataset"])],
        include_loss_weights=True,
        min_observed_rate=None,
    )
    return {
        "dataset_root": str(dataset_root),
        "source": source,
        "target": target,
    }


def _combine_preprocessed_infos(
    dataset_root: Path,
    dataset_names: list[str],
    *,
    include_loss_weights: bool,
    min_observed_rate: float | None,
) -> dict[str, Any]:
    if not dataset_names:
        raise ValueError("At least one dataset name is required.")
    numerical_features = []
    categorical_features = []
    category_sizes = []
    num_loss_weights = []
    cat_loss_weights = []
    groups = []
    for dataset_name in dataset_names:
        info_path = dataset_root / dataset_name / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"info.json not found: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        raw_numerical_features = list(info.get("numerical_features", []))
        raw_categorical_features = list(info.get("categorical_features", []))
        raw_category_sizes = [int(size) for size in info.get("category_sizes", [])]
        if min_observed_rate is not None:
            kept = _filter_feature_info_by_min_observed_rate(
                dataset_root / dataset_name,
                numerical_features=raw_numerical_features,
                categorical_features=raw_categorical_features,
                category_sizes=raw_category_sizes,
                min_observed_rate=min_observed_rate,
            )
            raw_numerical_features = kept["numerical_features"]
            raw_categorical_features = kept["categorical_features"]
            raw_category_sizes = kept["category_sizes"]
        groups.append(dataset_name)
        numerical_features.extend(
            [f"{dataset_name}__{feature}" for feature in raw_numerical_features]
        )
        categorical_features.extend(
            [f"{dataset_name}__{feature}" for feature in raw_categorical_features]
        )
        category_sizes.extend(size + 1 for size in raw_category_sizes)
        if include_loss_weights:
            weights = _loss_weights_from_train_mask(
                dataset_root / dataset_name,
                numerical_features=raw_numerical_features,
                categorical_features=raw_categorical_features,
                observed_category_sizes=raw_category_sizes,
            )
            num_loss_weights.extend(weights["num"])
            cat_loss_weights.extend(weights["cat"])
    return {
        "groups": groups,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "category_sizes": category_sizes,
        "num_loss_weights": (
            num_loss_weights if include_loss_weights else [1.0] * len(numerical_features)
        ),
        "cat_loss_weights": (
            cat_loss_weights if include_loss_weights else [1.0] * len(categorical_features)
        ),
    }


def _filter_feature_info_by_min_observed_rate(
    dataset_dir: Path,
    *,
    numerical_features: list[str],
    categorical_features: list[str],
    category_sizes: list[int],
    min_observed_rate: float,
) -> dict[str, Any]:
    if min_observed_rate < 0 or min_observed_rate > 1:
        raise ValueError("min_observed_rate must be in [0, 1].")
    if min_observed_rate <= 0:
        return {
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
            "category_sizes": category_sizes,
        }
    mask_path = dataset_dir / "train_valid_value_mask.parquet"
    if not mask_path.exists():
        raise FileNotFoundError(f"Train mask not found: {mask_path}")
    train_mask = pd.read_parquet(mask_path)
    kept_num = [
        feature
        for feature in numerical_features
        if _observed_rate(train_mask, feature) >= min_observed_rate
    ]
    kept_cat_pairs = [
        (feature, size)
        for feature, size in zip(categorical_features, category_sizes)
        if _observed_rate(train_mask, feature) >= min_observed_rate
    ]
    return {
        "numerical_features": kept_num,
        "categorical_features": [feature for feature, _ in kept_cat_pairs],
        "category_sizes": [size for _, size in kept_cat_pairs],
    }


def _loss_weights_from_train_mask(
    dataset_dir: Path,
    *,
    numerical_features: list[str],
    categorical_features: list[str],
    observed_category_sizes: list[int],
) -> dict[str, list[float]]:
    mask_path = dataset_dir / "train_valid_value_mask.parquet"
    if not mask_path.exists():
        raise FileNotFoundError(f"Train mask not found: {mask_path}")
    mask = pd.read_parquet(mask_path)
    num_weights = [
        _inverse_observed_probability(mask, feature)
        for feature in numerical_features
    ]
    cat_weights = [
        _inverse_observed_probability(mask, feature)
        / float(np.log(max(observed_size, 2)))
        for feature, observed_size in zip(categorical_features, observed_category_sizes)
    ]
    return {"num": num_weights, "cat": cat_weights}


def _inverse_observed_probability(mask: pd.DataFrame, feature: str) -> float:
    observed_probability = _observed_rate(mask, feature)
    if observed_probability <= 0:
        raise ValueError(f"Feature has no observed train values: {feature}")
    return 1.0 / observed_probability


def _observed_rate(mask: pd.DataFrame, feature: str) -> float:
    if feature not in mask.columns:
        raise ValueError(f"Train mask is missing feature: {feature}")
    return float(mask[feature].astype(bool).mean())


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _format_weight_range(weights: list[float]) -> str:
    if not weights:
        return "empty"
    return f"{min(weights):.4g}..{max(weights):.4g}"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(value: str) -> torch.device:
    if value == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(value)


if __name__ == "__main__":
    main()
