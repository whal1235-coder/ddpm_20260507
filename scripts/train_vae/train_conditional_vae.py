"""Train a source-conditioned mixed-type VAE from a YAML config."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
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
    )

    print(
        "conditional VAE setup: "
        f"device={device}, steps={config['train']['steps']}, "
        f"batch_size={config['train']['batch_size']}, "
        f"source_num={len(schema['source']['numerical_features'])}, "
        f"source_cat={len(schema['source']['categorical_features'])}, "
        f"target_num={len(schema['target']['numerical_features'])}, "
        f"target_cat={len(schema['target']['categorical_features'])}, "
        f"condition_dim={model.condition_dim}, "
        f"latent_dim={model.latent_dim}, "
        f"beta={config['train'].get('beta', 1.0)}"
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
    )
    target = _combine_preprocessed_infos(
        dataset_root,
        [str(target_config["dataset"])],
    )
    return {
        "dataset_root": str(dataset_root),
        "source": source,
        "target": target,
    }


def _combine_preprocessed_infos(
    dataset_root: Path,
    dataset_names: list[str],
) -> dict[str, Any]:
    if not dataset_names:
        raise ValueError("At least one dataset name is required.")
    numerical_features = []
    categorical_features = []
    category_sizes = []
    groups = []
    for dataset_name in dataset_names:
        info_path = dataset_root / dataset_name / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"info.json not found: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        groups.append(dataset_name)
        numerical_features.extend(
            [f"{dataset_name}__{feature}" for feature in info.get("numerical_features", [])]
        )
        categorical_features.extend(
            [f"{dataset_name}__{feature}" for feature in info.get("categorical_features", [])]
        )
        category_sizes.extend(int(size) for size in info.get("category_sizes", []))
    return {
        "groups": groups,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "category_sizes": category_sizes,
    }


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
