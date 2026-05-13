"""Train an MLP-based conditional DDPM from a YAML config."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ddpm_knhanes.config import load_config
from ddpm_knhanes.diffusion import ConditionalGaussianMultinomialDiffusion
from ddpm_knhanes.models import (
    EDDISourceEncoder,
    MLPDenoiser,
    TabularValueEncoder,
    TransformerDenoiser,
)
from ddpm_knhanes.training import MLPDDPMTrainer, create_conditional_dataloader


def main() -> None:
    args = _parse_args()
    distributed = _is_distributed_launch()
    rank = _distributed_rank() if distributed else 0
    local_rank = _distributed_local_rank() if distributed else 0
    world_size = _distributed_world_size() if distributed else 1
    if distributed:
        _init_distributed(local_rank)

    config_path = Path(args.config)
    config = load_config(config_path)
    _apply_overrides(config, args)

    seed = int(config.get("seed", 42))
    _set_seed(seed)
    device = _resolve_device(str(config.get("device", "cuda")), local_rank if distributed else None)

    output_dir = Path(str(config["output_dir"]))
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config_path, output_dir / config_path.name)
    if distributed:
        _distributed_barrier(local_rank)

    info = _load_info(config)
    source_encoder, diffusion = _build_model_stack(config, info)
    diffusion = diffusion.to(device)
    if source_encoder is not None:
        source_encoder = source_encoder.to(device)
    if distributed:
        diffusion.denoise_fn = DistributedDataParallel(
            diffusion.denoise_fn,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
        )
        if source_encoder is not None and _has_trainable_parameters(source_encoder):
            source_encoder = DistributedDataParallel(
                source_encoder,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
            )
    optimizer_parameters = list(diffusion.denoise_fn.parameters())
    if source_encoder is not None and _has_trainable_parameters(source_encoder):
        optimizer_parameters.extend(source_encoder.parameters())
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    lr_scheduler = _build_lr_scheduler(optimizer, config)

    train_loader = create_conditional_dataloader(
        config,
        split="train",
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["train"].get("num_workers", 0)),
        seed=seed,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
    )
    valid_loader = create_conditional_dataloader(
        config,
        split="valid",
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["train"].get("num_workers", 0)),
        seed=seed,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
    )

    trainer = MLPDDPMTrainer(
        diffusion=diffusion,
        source_encoder=source_encoder,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        output_dir=output_dir,
        config=config,
        steps=int(config["train"]["steps"]),
        ema_rate=float(config["train"].get("ema_rate", 0.999)),
        gradient_clip_norm=float(config["train"].get("gradient_clip_norm", 0.0)),
        mixed_precision=bool(config["train"].get("mixed_precision", False)),
        log_every=int(config["logging"].get("log_every", 100)),
        validate_every=int(config["logging"].get("validate_every", 1000)),
        checkpoint_every=int(config["logging"].get("checkpoint_every", 5000)),
        save_best=bool(config["logging"].get("save_best", True)),
        source_feature_dropout=float(config["train"].get("source_feature_dropout", 0.0)),
        gradient_accumulation_steps=int(config["train"].get("gradient_accumulation_steps", 1)),
        distributed=distributed,
        rank=rank,
        world_size=world_size,
    )

    if rank == 0:
        print(
            "training setup: "
            f"device={device}, steps={config['train']['steps']}, "
            f"batch_size_per_process={config['train']['batch_size']}, "
            f"gradient_accumulation_steps={config['train'].get('gradient_accumulation_steps', 1)}, "
            f"world_size={world_size}, "
            f"global_batch_size={int(config['train']['batch_size']) * world_size * int(config['train'].get('gradient_accumulation_steps', 1))}, "
            f"target_dim={diffusion.target_dim}, "
            f"condition_dim={_module_output_dim(source_encoder)}"
        )
    try:
        trainer.fit()
    finally:
        if distributed:
            dist.destroy_process_group()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/train/train_ddpm_mlp.yaml",
        help="Path to MLP DDPM training config.",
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
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        help="Override train.gradient_accumulation_steps.",
    )
    parser.add_argument("--device", help="Override device.")
    parser.add_argument("--output-dir", help="Override output_dir.")
    parser.add_argument(
        "--num-timesteps",
        type=int,
        help="Override diffusion.num_timesteps.",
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
        "--lr-scheduler",
        choices=["constant", "cosine"],
        help="Override train.lr_scheduler.type.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        help="Override train.lr_scheduler.warmup_steps.",
    )
    parser.add_argument(
        "--min-learning-rate",
        type=float,
        help="Override train.lr_scheduler.min_learning_rate.",
    )
    parser.add_argument(
        "--d-model",
        "--d_model",
        dest="d_model",
        type=int,
        help="Override model.d_model for transformer models.",
    )
    parser.add_argument(
        "--n-heads",
        "--n_heads",
        dest="n_heads",
        type=int,
        help="Override model.n_heads for transformer models.",
    )
    parser.add_argument(
        "--n-layers",
        "--n_layers",
        dest="n_layers",
        type=int,
        help="Override model.n_layers for transformer models.",
    )
    parser.add_argument(
        "--ff",
        "--dim-feedforward",
        "--dim_feedforward",
        dest="dim_feedforward",
        type=int,
        help="Override model.dim_feedforward for transformer models.",
    )
    return parser.parse_args()


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.steps is not None:
        config["train"]["steps"] = args.steps
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.gradient_accumulation_steps is not None:
        config["train"]["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.device is not None:
        config["device"] = args.device
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.data_root is not None:
        config.setdefault("data", {})["dataset_root"] = args.data_root
    if args.source_datasets is not None:
        config.setdefault("data", {}).setdefault("condition", {})["datasets"] = args.source_datasets
    if args.target_dataset is not None:
        config.setdefault("data", {}).setdefault("target", {})["dataset"] = args.target_dataset
    if args.num_timesteps is not None:
        config["diffusion"]["num_timesteps"] = args.num_timesteps
    if args.log_every is not None:
        config["logging"]["log_every"] = args.log_every
    if args.validate_every is not None:
        config["logging"]["validate_every"] = args.validate_every
    if args.checkpoint_every is not None:
        config["logging"]["checkpoint_every"] = args.checkpoint_every
    if args.lr_scheduler is not None:
        config["train"].setdefault("lr_scheduler", {})["type"] = args.lr_scheduler
    if args.warmup_steps is not None:
        config["train"].setdefault("lr_scheduler", {})["warmup_steps"] = args.warmup_steps
    if args.min_learning_rate is not None:
        config["train"].setdefault("lr_scheduler", {})[
            "min_learning_rate"
        ] = args.min_learning_rate
    if args.d_model is not None:
        config["model"]["d_model"] = args.d_model
    if args.n_heads is not None:
        config["model"]["n_heads"] = args.n_heads
    if args.n_layers is not None:
        config["model"]["n_layers"] = args.n_layers
    if args.dim_feedforward is not None:
        config["model"]["dim_feedforward"] = args.dim_feedforward


def _load_info(config: dict[str, Any]) -> dict[str, Any]:
    data_config = config["data"]
    if "dataset_root" in data_config:
        return _load_preprocessed_info(data_config)

    info_path = Path(str(data_config["info_path"]))
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    for role_config in (data_config.get("condition"), data_config.get("target")):
        if role_config is None or "info_path" not in role_config:
            continue
        role_info_path = Path(str(role_config["info_path"]))
        if not role_info_path.exists():
            raise FileNotFoundError(f"info.json not found: {role_info_path}")
        role_info = json.loads(role_info_path.read_text(encoding="utf-8"))
        info.setdefault("roles", {}).update(role_info.get("roles", {}))
        info.setdefault("files", {}).update(role_info.get("files", {}))
    return info


def _load_preprocessed_info(data_config: dict[str, Any]) -> dict[str, Any]:
    dataset_root = Path(str(data_config["dataset_root"]))
    roles = {}
    condition_config = data_config.get("condition")
    if condition_config is not None:
        roles[str(condition_config.get("role", "source"))] = _combine_preprocessed_infos(
            dataset_root,
            list(condition_config.get("datasets", [])),
        )
    target_config = data_config["target"]
    roles[str(target_config.get("role", "target"))] = _combine_preprocessed_infos(
        dataset_root,
        [str(target_config["dataset"])],
    )
    first_role = next(iter(roles.values()))
    return {
        "seed": first_role.get("seed", 42),
        "train_ratio": first_role.get("train_ratio", 0.9),
        "validation_ratio": first_role.get("validation_ratio", 0.05),
        "test_ratio": first_role.get("test_ratio", 0.05),
        "roles": roles,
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
    seed = train_ratio = validation_ratio = test_ratio = None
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
        category_sizes.extend(info.get("category_sizes", []))
        seed = info.get("seed", seed)
        train_ratio = info.get("train_ratio", train_ratio)
        validation_ratio = info.get("validation_ratio", validation_ratio)
        test_ratio = info.get("test_ratio", test_ratio)
    return {
        "groups": groups,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "category_sizes": category_sizes,
        "seed": 42 if seed is None else seed,
        "train_ratio": 0.9 if train_ratio is None else train_ratio,
        "validation_ratio": 0.05 if validation_ratio is None else validation_ratio,
        "test_ratio": 0.05 if test_ratio is None else test_ratio,
    }


def _build_model_stack(
    config: dict[str, Any],
    info: dict[str, Any],
) -> tuple[torch.nn.Module | None, ConditionalGaussianMultinomialDiffusion]:
    target_role = str(config["data"]["target"]["role"])
    target_info = info["roles"][target_role]

    model_config = config["model"]
    model_type = str(model_config.get("type", "mlp")).lower()
    source_encoder = None
    condition_dim = 0
    condition_config = config["data"].get("condition")
    source_info = None
    if condition_config is not None:
        condition_role = str(condition_config["role"])
        source_info = info["roles"][condition_role]
        if model_type == "mlp":
            source_encoder = _build_source_encoder(
                role=condition_role,
                source_info=source_info,
                model_config=model_config,
            )
            condition_dim = source_encoder.output_dim

    target_n_num = len(target_info["numerical_features"])
    target_category_sizes = target_info["category_sizes"]
    target_dim = target_n_num + sum(target_category_sizes)

    if model_type == "mlp":
        denoise_fn = MLPDenoiser(
            target_dim=target_dim,
            condition_dim=condition_dim,
            time_embedding_dim=int(model_config["time_embedding_dim"]),
            hidden_layers=model_config["hidden_layers"],
            dropout=float(model_config.get("dropout", 0.0)),
            activation=str(model_config.get("activation", "relu")),
            batch_norm=bool(model_config.get("batch_norm", False)),
        )
    elif model_type == "transformer":
        denoise_fn = TransformerDenoiser(
            source_n_num_features=(
                0 if source_info is None else len(source_info["numerical_features"])
            ),
            source_category_sizes=(
                [] if source_info is None else source_info["category_sizes"]
            ),
            target_n_num_features=target_n_num,
            target_category_sizes=target_category_sizes,
            d_model=int(model_config["d_model"]),
            n_heads=int(model_config["n_heads"]),
            n_layers=int(model_config["n_layers"]),
            dim_feedforward=int(model_config["dim_feedforward"]),
            dropout=float(model_config.get("dropout", 0.0)),
            activation=str(model_config.get("activation", "gelu")),
            attention_style=str(model_config.get("attention_style", "decoder_cross")),
            source_tokenizer=str(model_config.get("source_tokenizer", "tabular")),
            source_kv_projection=str(model_config.get("source_kv_projection", "shared")),
            source_encoder_config=model_config.get("source_encoder", {}),
        )
    else:
        raise ValueError(f"Unsupported model.type: {model_type}")
    diffusion_config = config["diffusion"]
    diffusion = ConditionalGaussianMultinomialDiffusion(
        target_n_num_features=target_n_num,
        target_category_sizes=target_category_sizes,
        denoise_fn=denoise_fn,
        num_timesteps=int(diffusion_config["num_timesteps"]),
        scheduler=str(diffusion_config["scheduler"]),
        gaussian_loss_type=str(diffusion_config["gaussian_loss_type"]),
        gaussian_parametrization=str(diffusion_config["gaussian_parametrization"]),
        multinomial_loss_type=str(diffusion_config["multinomial_loss_type"]),
        categorical_parametrization=str(
            diffusion_config["categorical_parametrization"]
        ),
    )
    return source_encoder, diffusion


def _build_source_encoder(
    *,
    role: str,
    source_info: dict[str, Any],
    model_config: dict[str, Any],
) -> torch.nn.Module:
    encoder_config = model_config.get("source_encoder", {})
    encoder_type = str(encoder_config.get("type", "tabular_value")).lower()
    n_num_features = len(source_info["numerical_features"])
    category_sizes = source_info["category_sizes"]
    if encoder_type in {"tabular_value", "one_hot", "fixed"}:
        return TabularValueEncoder(
            role=role,
            n_num_features=n_num_features,
            category_sizes=category_sizes,
        )
    if encoder_type in {"eddi", "partial_vae", "set"}:
        embedding_dim = int(encoder_config.get("embedding_dim", 64))
        output_dim = int(encoder_config.get("output_dim", embedding_dim))
        hidden_layers = encoder_config.get("hidden_layers", [])
        return EDDISourceEncoder(
            role=role,
            n_num_features=n_num_features,
            category_sizes=category_sizes,
            embedding_dim=embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
            aggregation=str(encoder_config.get("aggregation", "sum")),
        )
    raise ValueError(f"Unsupported model.source_encoder.type: {encoder_type}")


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | None:
    scheduler_config = config["train"].get("lr_scheduler")
    if not scheduler_config:
        return None
    scheduler_type = str(scheduler_config.get("type", "constant")).lower()
    if scheduler_type in {"constant", "none", "off"}:
        return None
    if scheduler_type != "cosine":
        raise ValueError(f"Unsupported train.lr_scheduler.type: {scheduler_type}")

    total_steps = int(config["train"]["steps"])
    warmup_steps = int(scheduler_config.get("warmup_steps", 0))
    min_learning_rate = float(
        scheduler_config.get(
            "min_learning_rate",
            scheduler_config.get("min_lr", 0.0),
        )
    )
    if warmup_steps < 0:
        raise ValueError("train.lr_scheduler.warmup_steps must not be negative.")
    if warmup_steps >= total_steps:
        raise ValueError("train.lr_scheduler.warmup_steps must be smaller than train.steps.")
    if min_learning_rate < 0:
        raise ValueError("train.lr_scheduler.min_learning_rate must not be negative.")

    base_learning_rate = float(config["train"]["learning_rate"])
    if min_learning_rate > base_learning_rate:
        raise ValueError("train.lr_scheduler.min_learning_rate must not exceed learning_rate.")
    min_factor = min_learning_rate / base_learning_rate if base_learning_rate > 0 else 0.0

    def lr_lambda(step_index: int) -> float:
        step = step_index + 1
        if warmup_steps > 0 and step <= warmup_steps:
            return step / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _resolve_device(requested: str, local_rank: int | None = None) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    if local_rank is not None and requested.startswith("cuda"):
        return torch.device(f"cuda:{local_rank}")
    return torch.device(requested)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _has_trainable_parameters(module: torch.nn.Module) -> bool:
    return any(parameter.requires_grad for parameter in module.parameters())


def _module_output_dim(module: torch.nn.Module | None) -> int:
    if module is None:
        return 0
    wrapped = module.module if hasattr(module, "module") else module
    return int(getattr(wrapped, "output_dim"))


def _is_distributed_launch() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _distributed_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _distributed_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def _distributed_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def _init_distributed(local_rank: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
        )
    else:
        dist.init_process_group(backend="gloo")


def _distributed_barrier(local_rank: int) -> None:
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


if __name__ == "__main__":
    main()
