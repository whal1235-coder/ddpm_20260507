"""Training loop for conditional mixed-type VAE."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from ddpm_knhanes.models.conditional_vae import ConditionalMixedTypeVAE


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


class ConditionalVAETrainer:
    """Train a source-conditioned mixed-type VAE."""

    def __init__(
        self,
        *,
        model: ConditionalMixedTypeVAE,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        valid_loader: DataLoader | None,
        device: torch.device,
        output_dir: Path,
        config: dict[str, Any],
        schema: dict[str, Any],
        steps: int,
        beta: float,
        gradient_clip_norm: float | None,
        mixed_precision: bool,
        log_every: int,
        validate_every: int,
        checkpoint_every: int,
        save_best: bool,
        masked_target_dropout: float = 0.0,
    ) -> None:
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if beta < 0:
            raise ValueError("beta must not be negative.")
        if not 0 <= masked_target_dropout <= 1:
            raise ValueError("masked_target_dropout must be in [0, 1].")
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.device = device
        self.output_dir = output_dir
        self.config = config
        self.schema = schema
        self.steps = int(steps)
        self.beta = float(beta)
        self.gradient_clip_norm = gradient_clip_norm
        self.use_mixed_precision = bool(mixed_precision and device.type == "cuda")
        self.log_every = max(1, int(log_every))
        self.validate_every = max(1, int(validate_every))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.save_best = bool(save_best)
        self.masked_target_dropout = float(masked_target_dropout)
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
        context_batch = _apply_masked_target_dropout(
            batch,
            probability=self.masked_target_dropout,
        )
        self.optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=self.use_mixed_precision):
            losses = self.model.loss(
                source_num=batch.get("source_num"),
                source_cat=batch.get("source_cat"),
                source_num_mask=batch.get("source_num_mask"),
                source_cat_mask=batch.get("source_cat_mask"),
                target_num=batch["target_num"],
                target_cat=batch["target_cat"],
                target_num_mask=batch["target_num_mask"],
                target_cat_mask=batch["target_cat_mask"],
                context_target_num=context_batch["target_num"],
                context_target_cat=context_batch["target_cat"],
                context_target_num_mask=context_batch["target_num_mask"],
                context_target_cat_mask=context_batch["target_cat_mask"],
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
                source_num=batch.get("source_num"),
                source_cat=batch.get("source_cat"),
                source_num_mask=batch.get("source_num_mask"),
                source_cat_mask=batch.get("source_cat_mask"),
                target_num=batch["target_num"],
                target_cat=batch["target_cat"],
                target_num_mask=batch["target_num_mask"],
                target_cat_mask=batch["target_cat_mask"],
                beta=self.beta,
                sample_latent=False,
            )
            batch_size = int(batch["target_num"].shape[0])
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


def _cycle(loader: DataLoader) -> Iterator[dict[str, Tensor]]:
    while True:
        for batch in loader:
            yield batch


def _move_batch_to_device(
    batch: dict[str, Tensor],
    device: torch.device,
) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _apply_masked_target_dropout(
    batch: dict[str, Tensor],
    *,
    probability: float,
) -> dict[str, Tensor]:
    if probability <= 0:
        return {
            "target_num": batch["target_num"],
            "target_cat": batch["target_cat"],
            "target_num_mask": batch["target_num_mask"],
            "target_cat_mask": batch["target_cat_mask"],
        }

    target_num_mask = batch["target_num_mask"].to(dtype=torch.float32).clamp(0.0, 1.0)
    target_cat_mask = batch["target_cat_mask"].to(dtype=torch.float32).clamp(0.0, 1.0)
    keep_num = (
        torch.rand_like(target_num_mask) >= probability
    ).to(dtype=target_num_mask.dtype)
    keep_cat = (
        torch.rand_like(target_cat_mask) >= probability
    ).to(dtype=target_cat_mask.dtype)
    context_num_mask = target_num_mask * keep_num
    context_cat_mask = target_cat_mask * keep_cat
    return {
        "target_num": batch["target_num"] * context_num_mask.to(batch["target_num"].dtype),
        "target_cat": torch.where(
            context_cat_mask.to(dtype=torch.bool),
            batch["target_cat"],
            torch.zeros_like(batch["target_cat"]),
        ),
        "target_num_mask": context_num_mask,
        "target_cat_mask": context_cat_mask,
    }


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
    return {key: float(value.detach().float().cpu()) for key, value in metrics.items()}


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
