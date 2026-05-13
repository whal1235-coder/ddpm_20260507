"""Data loading and training loop for mixed-type Partial VAE."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import torch
import torch.nn as nn
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from ddpm_knhanes.models.partial_vae import MixedTypePartialVAE


SplitName = Literal["train", "valid", "test"]
ReconstructionMask = Literal["encoder_observed", "original_observed"]
METRIC_COLUMNS = [
    "step",
    "split",
    "loss",
    "loss_reconstruction",
    "loss_num",
    "loss_cat",
    "loss_kl",
    "loss_per_instance",
    "loss_reconstruction_per_instance",
    "loss_num_per_instance",
    "loss_cat_per_instance",
    "loss_kl_per_instance",
    "lr",
]
PER_INSTANCE_METRIC_KEYS = (
    "loss",
    "loss_reconstruction",
    "loss_num",
    "loss_cat",
    "loss_kl",
)


class UnifiedTabularDataset(Dataset):
    """One unified mixed-tabular dataset assembled from preprocessed groups."""

    def __init__(
        self,
        *,
        num: Tensor,
        cat: Tensor,
        num_mask: Tensor,
        cat_mask: Tensor,
    ) -> None:
        self.num = num
        self.cat = cat
        self.num_mask = num_mask
        self.cat_mask = cat_mask
        self._validate_lengths()

    def __len__(self) -> int:
        return int(self.num.shape[0])

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "num": self.num[index],
            "cat": self.cat[index],
            "num_mask": self.num_mask[index],
            "cat_mask": self.cat_mask[index],
        }

    def _validate_lengths(self) -> None:
        lengths = {
            "num": len(self.num),
            "cat": len(self.cat),
            "num_mask": len(self.num_mask),
            "cat_mask": len(self.cat_mask),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Dataset arrays have inconsistent row counts: {lengths}")


def create_partial_vae_dataloader(
    config: dict[str, Any],
    *,
    split: SplitName,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    dataset = load_unified_tabular_dataset(config["data"], split=split)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def load_unified_tabular_dataset(
    data_config: dict[str, Any],
    *,
    split: SplitName,
) -> UnifiedTabularDataset:
    dataset_root = Path(str(data_config["dataset_root"]))
    dataset_names = list(data_config["datasets"])
    max_rows = data_config.get("max_rows_per_split")
    loaded = _load_unified_arrays(
        dataset_root=dataset_root,
        dataset_names=dataset_names,
        split=split,
    )
    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows <= 0:
            raise ValueError("data.max_rows_per_split must be positive when set.")
        loaded = {
            key: value[:max_rows]
            for key, value in loaded.items()
        }
    return UnifiedTabularDataset(
        num=loaded["num"],
        cat=loaded["cat"],
        num_mask=loaded["num_mask"],
        cat_mask=loaded["cat_mask"],
    )


def load_unified_feature_info(data_config: dict[str, Any]) -> dict[str, Any]:
    dataset_root = Path(str(data_config["dataset_root"]))
    dataset_names = list(data_config["datasets"])
    if not dataset_names:
        raise ValueError("data.datasets must contain at least one dataset.")

    numerical_features = []
    categorical_features = []
    category_sizes = []
    seed = train_ratio = validation_ratio = test_ratio = None
    for dataset_name in dataset_names:
        info = _read_info(dataset_root / dataset_name)
        numerical_features.extend(
            [f"{dataset_name}__{feature}" for feature in info.get("numerical_features", [])]
        )
        categorical_features.extend(
            [f"{dataset_name}__{feature}" for feature in info.get("categorical_features", [])]
        )
        category_sizes.extend(int(size) for size in info.get("category_sizes", []))
        seed = info.get("seed", seed)
        train_ratio = info.get("train_ratio", train_ratio)
        validation_ratio = info.get("validation_ratio", validation_ratio)
        test_ratio = info.get("test_ratio", test_ratio)

    return {
        "datasets": dataset_names,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "category_sizes": category_sizes,
        "seed": 42 if seed is None else seed,
        "train_ratio": 0.9 if train_ratio is None else train_ratio,
        "validation_ratio": 0.05 if validation_ratio is None else validation_ratio,
        "test_ratio": 0.05 if test_ratio is None else test_ratio,
    }


def _load_unified_arrays(
    *,
    dataset_root: Path,
    dataset_names: Sequence[str],
    split: SplitName,
) -> dict[str, Tensor]:
    if not dataset_names:
        raise ValueError("At least one dataset name is required.")
    split_name = "valid" if split == "valid" else split

    num_parts = []
    cat_parts = []
    num_mask_parts = []
    cat_mask_parts = []
    row_count: int | None = None
    for dataset_name in dataset_names:
        dataset_dir = dataset_root / dataset_name
        info = _read_info(dataset_dir)
        values = pd.read_parquet(dataset_dir / f"{split_name}.parquet")
        masks = pd.read_parquet(dataset_dir / f"{split_name}_valid_value_mask.parquet")
        if row_count is None:
            row_count = int(len(values))
        elif row_count != len(values):
            raise ValueError(
                f"Preprocessed datasets have inconsistent rows for split={split_name}: "
                f"{row_count} != {len(values)} ({dataset_name})"
            )
        numerical_features = list(info.get("numerical_features", []))
        categorical_features = list(info.get("categorical_features", []))
        num_parts.append(_frame_to_tensor(values, numerical_features, torch.float32))
        cat_parts.append(_frame_to_tensor(values, categorical_features, torch.long))
        num_mask_parts.append(_frame_to_tensor(masks, numerical_features, torch.float32))
        cat_mask_parts.append(_frame_to_tensor(masks, categorical_features, torch.float32))

    return {
        "num": _cat_columns(num_parts, torch.float32),
        "cat": _cat_columns(cat_parts, torch.long),
        "num_mask": _cat_columns(num_mask_parts, torch.float32),
        "cat_mask": _cat_columns(cat_mask_parts, torch.float32),
    }


class PartialVAETrainer:
    """Train a mixed-type Partial VAE."""

    def __init__(
        self,
        *,
        model: MixedTypePartialVAE,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        valid_loader: DataLoader | None,
        device: torch.device,
        output_dir: Path,
        config: dict[str, Any],
        schema: dict[str, Any],
        steps: int,
        artificial_missing_probability: float,
        reconstruction_mask: ReconstructionMask,
        beta: float,
        gradient_clip_norm: float | None,
        mixed_precision: bool,
        log_every: int,
        validate_every: int,
        checkpoint_every: int,
        save_best: bool,
    ) -> None:
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if not 0 <= artificial_missing_probability < 1:
            raise ValueError("artificial_missing_probability must be in [0, 1).")
        if reconstruction_mask not in {"encoder_observed", "original_observed"}:
            raise ValueError(
                "reconstruction_mask must be 'encoder_observed' or 'original_observed'."
            )
        if beta < 0:
            raise ValueError("beta must not be negative.")
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.device = device
        self.output_dir = output_dir
        self.config = config
        self.schema = schema
        self.steps = int(steps)
        self.artificial_missing_probability = float(artificial_missing_probability)
        self.reconstruction_mask = reconstruction_mask
        self.beta = float(beta)
        self.gradient_clip_norm = gradient_clip_norm
        self.use_mixed_precision = bool(mixed_precision and device.type == "cuda")
        self.log_every = max(1, int(log_every))
        self.validate_every = max(1, int(validate_every))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.save_best = bool(save_best)
        self.scaler = GradScaler("cuda", enabled=self.use_mixed_precision)
        self.best_valid_loss = float("inf")
        self.metrics_path = self.output_dir / "metrics.csv"

    def fit(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_schema()
        self._ensure_metrics_header()
        train_iterator = _cycle(self.train_loader)
        running: dict[str, float] = {}
        for step in range(1, self.steps + 1):
            metrics = self.train_step(train_iterator)
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value

            if step == 1 or step % self.log_every == 0:
                averaged = _aggregate_metric_totals(running)
                running.clear()
                self._log_metrics(step, "train", averaged)
                print(_format_metrics(step, "train", averaged))

            if self.valid_loader is not None and step % self.validate_every == 0:
                valid_metrics = self.validate()
                self._log_metrics(step, "valid", valid_metrics)
                print(_format_metrics(step, "valid", valid_metrics))
                if valid_metrics["loss"] < self.best_valid_loss:
                    self.best_valid_loss = valid_metrics["loss"]
                    if self.save_best:
                        self.save_checkpoint(step, self.output_dir / "checkpoint_best.pt")

            if step % self.checkpoint_every == 0:
                self.save_checkpoint(step, self.output_dir / "checkpoint_latest.pt")

        self.save_checkpoint(self.steps, self.output_dir / "checkpoint_latest.pt")

    def train_step(self, train_iterator: Iterator[dict[str, Tensor]]) -> dict[str, float]:
        self.model.train()
        batch = _move_batch_to_device(next(train_iterator), self.device)
        encoder_num_mask, encoder_cat_mask = self._make_encoder_masks(batch)
        loss_num_mask, loss_cat_mask = self._make_loss_masks(
            batch,
            encoder_num_mask,
            encoder_cat_mask,
        )
        self.optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=self.use_mixed_precision):
            losses = self.model.loss(
                num=batch["num"],
                cat=batch["cat"],
                encoder_num_mask=encoder_num_mask,
                encoder_cat_mask=encoder_cat_mask,
                loss_num_mask=loss_num_mask,
                loss_cat_mask=loss_cat_mask,
                beta=self.beta,
                sample_latent=True,
            )
            loss = losses["loss"]
        self.scaler.scale(loss).backward()
        if self.gradient_clip_norm is not None and self.gradient_clip_norm > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
        learning_rate = self._current_learning_rate()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        metrics = _logging_metrics_from_losses(losses)
        metrics["lr"] = learning_rate
        return metrics

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.valid_loader is None:
            raise ValueError("valid_loader is not configured.")
        self.model.eval()
        totals: dict[str, float] = {}
        count = 0
        for batch in self.valid_loader:
            batch = _move_batch_to_device(batch, self.device)
            losses = self.model.loss(
                num=batch["num"],
                cat=batch["cat"],
                encoder_num_mask=batch["num_mask"],
                encoder_cat_mask=batch["cat_mask"],
                loss_num_mask=batch["num_mask"],
                loss_cat_mask=batch["cat_mask"],
                beta=self.beta,
                sample_latent=True,
            )
            batch_size = int(batch["num"].shape[0])
            count += batch_size
            for key in PER_INSTANCE_METRIC_KEYS:
                value = losses[key]
                totals[key] = totals.get(key, 0.0) + float(value.cpu()) * batch_size
            for key in (
                "loss_observed_sum",
                "loss_reconstruction_observed_sum",
                "loss_num_observed_sum",
                "loss_cat_observed_sum",
                "loss_kl_observed_sum",
                "observed_feature_count",
                "observed_num_count",
                "observed_cat_count",
            ):
                totals[key] = totals.get(key, 0.0) + float(losses[key].cpu())
        if count == 0:
            raise ValueError("Validation loader produced no batches.")
        metrics = {
            f"{key}_per_instance": totals[key] / count for key in PER_INSTANCE_METRIC_KEYS
        }
        metrics["loss"] = _safe_float_divide(
            totals["loss_observed_sum"],
            totals["observed_feature_count"],
        )
        metrics["loss_reconstruction"] = _safe_float_divide(
            totals["loss_reconstruction_observed_sum"],
            totals["observed_feature_count"],
        )
        metrics["loss_num"] = _safe_float_divide(
            totals["loss_num_observed_sum"],
            totals["observed_num_count"],
        )
        metrics["loss_cat"] = _safe_float_divide(
            totals["loss_cat_observed_sum"],
            totals["observed_cat_count"],
        )
        metrics["loss_kl"] = _safe_float_divide(
            totals["loss_kl_observed_sum"],
            totals["observed_feature_count"],
        )
        return metrics

    def save_checkpoint(self, step: int, path: Path) -> None:
        payload = {
            "step": int(step),
            "config": self.config,
            "schema": self.schema,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_valid_loss": self.best_valid_loss,
        }
        torch.save(payload, path)

    def _make_encoder_masks(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        num_mask = batch["num_mask"]
        cat_mask = batch["cat_mask"]
        keep_prob = 1.0 - self.artificial_missing_probability
        if keep_prob >= 1.0:
            return num_mask, cat_mask
        num_keep = torch.rand_like(num_mask) < keep_prob
        cat_keep = torch.rand_like(cat_mask) < keep_prob
        return (
            num_mask * num_keep.to(dtype=num_mask.dtype),
            cat_mask * cat_keep.to(dtype=cat_mask.dtype),
        )

    def _make_loss_masks(
        self,
        batch: dict[str, Tensor],
        encoder_num_mask: Tensor,
        encoder_cat_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.reconstruction_mask == "encoder_observed":
            return encoder_num_mask, encoder_cat_mask
        return batch["num_mask"], batch["cat_mask"]

    def _current_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _write_schema(self) -> None:
        path = self.output_dir / "schema.json"
        if path.exists():
            return
        with path.open("w", encoding="utf-8") as file:
            json.dump(self.schema, file, ensure_ascii=False, indent=2)
            file.write("\n")

    def _ensure_metrics_header(self) -> None:
        if self.metrics_path.exists():
            with self.metrics_path.open("r", encoding="utf-8", newline="") as file:
                current_header = next(csv.reader(file), None)
            if current_header == METRIC_COLUMNS:
                return
            raise ValueError(
                f"{self.metrics_path} has an old metrics schema. Use a fresh "
                "output_dir or remove the existing metrics.csv before training."
            )
        with self.metrics_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(METRIC_COLUMNS)

    def _log_metrics(self, step: int, split: str, metrics: dict[str, float]) -> None:
        with self.metrics_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    step if column == "step" else
                    split if column == "split" else
                    metrics.get("lr", "") if column == "lr" else
                    metrics.get(column, 0.0)
                    for column in METRIC_COLUMNS
                ]
            )


def _read_info(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found: {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))


def _frame_to_tensor(
    frame: pd.DataFrame,
    columns: list[str],
    dtype: torch.dtype,
) -> Tensor:
    if not columns:
        return torch.empty((len(frame), 0), dtype=dtype)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Preprocessed split is missing columns: {missing}")
    return torch.from_numpy(frame[columns].to_numpy(copy=True)).to(dtype=dtype)


def _cat_columns(parts: list[Tensor], dtype: torch.dtype) -> Tensor:
    if not parts:
        return torch.empty((0, 0), dtype=dtype)
    if len(parts) == 1:
        return parts[0].to(dtype=dtype)
    return torch.cat([part.to(dtype=dtype) for part in parts], dim=1)


def _cycle(loader: DataLoader) -> Iterator[dict[str, Tensor]]:
    while True:
        for batch in loader:
            yield batch


def _move_batch_to_device(
    batch: dict[str, Tensor],
    device: torch.device,
) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _logging_metrics_from_losses(losses: dict[str, Tensor]) -> dict[str, float]:
    batch_size = float(losses["mu"].shape[0])
    metrics = {
        "loss": losses["loss_per_observed_feature"],
        "loss_reconstruction": losses["loss_reconstruction_per_observed_feature"],
        "loss_num": losses["loss_num_per_observed_feature"],
        "loss_cat": losses["loss_cat_per_observed_feature"],
        "loss_kl": losses["loss_kl_per_observed_feature"],
        "loss_per_instance": losses["loss"],
        "loss_reconstruction_per_instance": losses["loss_reconstruction"],
        "loss_num_per_instance": losses["loss_num"],
        "loss_cat_per_instance": losses["loss_cat"],
        "loss_kl_per_instance": losses["loss_kl"],
        "loss_per_instance_sum": losses["loss"] * batch_size,
        "loss_reconstruction_per_instance_sum": losses["loss_reconstruction"] * batch_size,
        "loss_num_per_instance_sum": losses["loss_num"] * batch_size,
        "loss_cat_per_instance_sum": losses["loss_cat"] * batch_size,
        "loss_kl_per_instance_sum": losses["loss_kl"] * batch_size,
        "instance_count": losses["mu"].new_tensor(batch_size),
        "loss_observed_sum": losses["loss_observed_sum"],
        "loss_reconstruction_observed_sum": losses["loss_reconstruction_observed_sum"],
        "loss_num_observed_sum": losses["loss_num_observed_sum"],
        "loss_cat_observed_sum": losses["loss_cat_observed_sum"],
        "loss_kl_observed_sum": losses["loss_kl_observed_sum"],
        "observed_feature_count": losses["observed_feature_count"],
        "observed_num_count": losses["observed_num_count"],
        "observed_cat_count": losses["observed_cat_count"],
        "step_count": losses["mu"].new_tensor(1.0),
    }
    return {
        key: float(value.detach().float().cpu())
        for key, value in metrics.items()
    }


def _aggregate_metric_totals(totals: dict[str, float]) -> dict[str, float]:
    instance_count = totals.get("instance_count", 0.0)
    return {
        "loss": _safe_float_divide(
            totals.get("loss_observed_sum", 0.0),
            totals.get("observed_feature_count", 0.0),
        ),
        "loss_reconstruction": _safe_float_divide(
            totals.get("loss_reconstruction_observed_sum", 0.0),
            totals.get("observed_feature_count", 0.0),
        ),
        "loss_num": _safe_float_divide(
            totals.get("loss_num_observed_sum", 0.0),
            totals.get("observed_num_count", 0.0),
        ),
        "loss_cat": _safe_float_divide(
            totals.get("loss_cat_observed_sum", 0.0),
            totals.get("observed_cat_count", 0.0),
        ),
        "loss_kl": _safe_float_divide(
            totals.get("loss_kl_observed_sum", 0.0),
            totals.get("observed_feature_count", 0.0),
        ),
        "loss_per_instance": _safe_float_divide(
            totals.get("loss_per_instance_sum", 0.0),
            instance_count,
        ),
        "loss_reconstruction_per_instance": _safe_float_divide(
            totals.get("loss_reconstruction_per_instance_sum", 0.0),
            instance_count,
        ),
        "loss_num_per_instance": _safe_float_divide(
            totals.get("loss_num_per_instance_sum", 0.0),
            instance_count,
        ),
        "loss_cat_per_instance": _safe_float_divide(
            totals.get("loss_cat_per_instance_sum", 0.0),
            instance_count,
        ),
        "loss_kl_per_instance": _safe_float_divide(
            totals.get("loss_kl_per_instance_sum", 0.0),
            instance_count,
        ),
        "lr": _safe_float_divide(
            totals.get("lr", 0.0),
            totals.get("step_count", 0.0),
        ),
    }


def _safe_float_divide(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _format_metrics(step: int, split: str, metrics: dict[str, float]) -> str:
    return (
        f"step={step} split={split} "
        f"nelbo_obs={metrics.get('loss', 0.0):.6f} "
        f"recon_obs={metrics.get('loss_reconstruction', 0.0):.6f} "
        f"num_obs={metrics.get('loss_num', 0.0):.6f} "
        f"cat_obs={metrics.get('loss_cat', 0.0):.6f} "
        f"kl_obs={metrics.get('loss_kl', 0.0):.6f}"
        + (f" lr={metrics['lr']:.8f}" if "lr" in metrics else "")
    )
