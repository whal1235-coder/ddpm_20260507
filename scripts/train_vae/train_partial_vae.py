"""Train a mixed-type Partial VAE from a YAML config."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ddpm_knhanes.config import load_config
from ddpm_knhanes.models import MixedTypePartialVAE
from ddpm_knhanes.training import (
    PartialVAETrainer,
    create_partial_vae_dataloader,
    load_unified_feature_info,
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

    schema = load_unified_feature_info(config["data"])
    model_config = config["model"]
    model = MixedTypePartialVAE(
        n_num_features=len(schema["numerical_features"]),
        category_sizes=schema["category_sizes"],
        token_dim=int(model_config["token_dim"]),
        latent_dim=int(model_config["latent_dim"]),
        pnp_identity_dim=int(model_config.get("pnp_identity_dim", 10)),
        token_hidden_layers=model_config.get("token_hidden_layers", []),
        encoder_hidden_layers=model_config.get("encoder_hidden_layers", []),
        decoder_hidden_layers=model_config.get("decoder_hidden_layers", []),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"].get("weight_decay", 0.0)),
    )
    train_loader = create_partial_vae_dataloader(
        config,
        split="train",
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["train"].get("num_workers", 0)),
        seed=seed,
    )
    valid_loader = create_partial_vae_dataloader(
        config,
        split="valid",
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["train"].get("num_workers", 0)),
        seed=seed,
    )
    trainer = PartialVAETrainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        output_dir=output_dir,
        config=config,
        schema=schema,
        steps=int(config["train"]["steps"]),
        artificial_missing_probability=float(
            config["train"].get("artificial_missing_probability", 0.0)
        ),
        reconstruction_mask=str(config["train"].get("reconstruction_mask", "encoder_observed")),
        beta=float(config["train"].get("beta", 1.0)),
        gradient_clip_norm=float(config["train"].get("gradient_clip_norm", 0.0)),
        mixed_precision=bool(config["train"].get("mixed_precision", False)),
        log_every=int(config["logging"].get("log_every", 100)),
        validate_every=int(config["logging"].get("validate_every", 1000)),
        checkpoint_every=int(config["logging"].get("checkpoint_every", 5000)),
        save_best=bool(config["logging"].get("save_best", True)),
    )

    print(
        "partial VAE setup: "
        f"device={device}, steps={config['train']['steps']}, "
        f"batch_size={config['train']['batch_size']}, "
        f"n_num={len(schema['numerical_features'])}, "
        f"n_cat={len(schema['categorical_features'])}, "
        f"cat_dim={sum(schema['category_sizes'])}, "
        f"latent_dim={model.latent_dim}, "
        f"reconstruction_mask={config['train'].get('reconstruction_mask', 'encoder_observed')}"
    )
    trainer.fit()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/train/train_partial_vae.yaml",
        help="Path to Partial VAE training config.",
    )
    parser.add_argument("--data-root", help="Override data.dataset_root.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Preprocessed dataset names for one unified feature universe.",
    )
    parser.add_argument("--steps", type=int, help="Override train.steps.")
    parser.add_argument("--batch-size", type=int, help="Override train.batch_size.")
    parser.add_argument("--device", help="Override device.")
    parser.add_argument("--output-dir", help="Override output_dir.")
    parser.add_argument(
        "--artificial-missing-probability",
        type=float,
        help="Override train.artificial_missing_probability.",
    )
    parser.add_argument(
        "--reconstruction-mask",
        choices=["encoder_observed", "original_observed"],
        help="Override train.reconstruction_mask.",
    )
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
    if args.datasets is not None:
        config.setdefault("data", {})["datasets"] = args.datasets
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
    if args.artificial_missing_probability is not None:
        config["train"]["artificial_missing_probability"] = args.artificial_missing_probability
    if args.reconstruction_mask is not None:
        config["train"]["reconstruction_mask"] = args.reconstruction_mask
    if args.beta is not None:
        config["train"]["beta"] = args.beta
    if args.log_every is not None:
        config["logging"]["log_every"] = args.log_every
    if args.validate_every is not None:
        config["logging"]["validate_every"] = args.validate_every
    if args.checkpoint_every is not None:
        config["logging"]["checkpoint_every"] = args.checkpoint_every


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
