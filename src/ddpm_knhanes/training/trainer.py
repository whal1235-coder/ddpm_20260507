"""Training loop for MLP-based conditional DDPM."""

from __future__ import annotations

import copy
import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from ddpm_knhanes.diffusion import ConditionalGaussianMultinomialDiffusion
from ddpm_knhanes.models import TabularValueEncoder


class MLPDDPMTrainer:
    """Train a conditional Gaussian/multinomial diffusion model."""

    def __init__(
        self,
        *,
        diffusion: ConditionalGaussianMultinomialDiffusion,
        source_encoder: TabularValueEncoder | None,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        valid_loader: DataLoader | None,
        device: torch.device,
        output_dir: Path,
        config: dict[str, Any],
        steps: int,
        ema_rate: float,
        gradient_clip_norm: float | None,
        mixed_precision: bool,
        log_every: int,
        validate_every: int,
        checkpoint_every: int,
        save_best: bool,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if not 0 <= ema_rate < 1:
            raise ValueError("ema_rate must be in [0, 1).")

        self.diffusion = diffusion.to(device)
        self.denoise_model = _unwrap_ddp(self.diffusion.denoise_fn)
        self.source_encoder = source_encoder.to(device) if source_encoder is not None else None
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.device = device
        self.output_dir = output_dir
        self.config = config
        self.steps = int(steps)
        self.ema_rate = float(ema_rate)
        self.gradient_clip_norm = gradient_clip_norm
        self.use_mixed_precision = bool(mixed_precision and device.type == "cuda")
        self.log_every = max(1, int(log_every))
        self.validate_every = max(1, int(validate_every))
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.save_best = bool(save_best)
        self.distributed = bool(distributed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.is_main_process = self.rank == 0
        self.scaler = GradScaler("cuda", enabled=self.use_mixed_precision)
        self.ema_model = copy.deepcopy(self.denoise_model).to(device)
        self.ema_model.eval()
        for parameter in self.ema_model.parameters():
            parameter.requires_grad_(False)
        self.best_valid_loss = float("inf")
        if self.is_main_process:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.csv"
        self._ensure_metrics_header()

    def fit(self) -> None:
        """Run the full training loop."""
        train_iterator = _cycle(self.train_loader)
        running: dict[str, float] = {}
        running_count = 0
        for step in range(1, self.steps + 1):
            batch = _move_batch_to_device(next(train_iterator), self.device)
            metrics = self.train_step(batch)
            running_count += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value

            if step == 1 or step % self.log_every == 0:
                averaged = {
                    key: value / running_count
                    for key, value in running.items()
                }
                running.clear()
                running_count = 0
                if self.is_main_process:
                    self._log_metrics(step, "train", averaged)
                    print(_format_metrics(step, "train", averaged))

            if self.valid_loader is not None and step % self.validate_every == 0:
                valid_metrics = self.validate()
                if self.is_main_process:
                    self._log_metrics(step, "valid", valid_metrics)
                    print(_format_metrics(step, "valid", valid_metrics))
                    valid_loss = valid_metrics["loss"]
                    if valid_loss < self.best_valid_loss:
                        self.best_valid_loss = valid_loss
                        if self.save_best:
                            self.save_checkpoint(step, self.output_dir / "checkpoint_best.pt")

            if self.is_main_process and step % self.checkpoint_every == 0:
                self.save_checkpoint(step, self.output_dir / "checkpoint_latest.pt")

        if self.is_main_process:
            self.save_checkpoint(self.steps, self.output_dir / "checkpoint_latest.pt")

    def train_step(self, batch: dict[str, Tensor]) -> dict[str, float]:
        self.diffusion.train()
        if self.source_encoder is not None:
            self.source_encoder.eval()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            condition = self._encode_condition(batch)
        model_kwargs = self._build_model_kwargs(batch)

        with autocast("cuda", enabled=self.use_mixed_precision):
            losses = self.diffusion.mixed_loss(
                target_num=batch["target_num"],
                target_cat=batch["target_cat"],
                target_num_mask=batch["target_num_mask"],
                target_cat_mask=batch["target_cat_mask"],
                condition=condition,
                model_kwargs=model_kwargs,
            )
            loss = losses["loss"]

        self.scaler.scale(loss).backward()
        if self.gradient_clip_norm is not None and self.gradient_clip_norm > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                self.denoise_model.parameters(),
                self.gradient_clip_norm,
            )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self._update_ema()

        metrics = {key: value.detach().float() for key, value in losses.items()}
        metrics = _all_reduce_mean(metrics, self.distributed)
        return {key: float(value.cpu()) for key, value in metrics.items()}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.valid_loader is None:
            raise ValueError("valid_loader is not configured.")
        self.diffusion.eval()
        if self.source_encoder is not None:
            self.source_encoder.eval()
        totals: dict[str, float] = {}
        count = 0
        for batch in self.valid_loader:
            batch = _move_batch_to_device(batch, self.device)
            condition = self._encode_condition(batch)
            model_kwargs = self._build_model_kwargs(batch)
            losses = self.diffusion.mixed_loss(
                target_num=batch["target_num"],
                target_cat=batch["target_cat"],
                target_num_mask=batch["target_num_mask"],
                target_cat_mask=batch["target_cat_mask"],
                condition=condition,
                model_kwargs=model_kwargs,
            )
            batch_size = int(batch["target_num"].shape[0])
            count += batch_size
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.cpu()) * batch_size

        if self.distributed:
            total_tensor = torch.tensor(
                [
                    totals.get("loss", 0.0),
                    totals.get("loss_gaussian", 0.0),
                    totals.get("loss_multinomial", 0.0),
                    float(count),
                ],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
            totals = {
                "loss": float(total_tensor[0].cpu()),
                "loss_gaussian": float(total_tensor[1].cpu()),
                "loss_multinomial": float(total_tensor[2].cpu()),
            }
            count = int(total_tensor[3].item())

        if count == 0:
            raise ValueError("Validation loader produced no batches.")
        return {key: value / count for key, value in totals.items()}

    def save_checkpoint(self, step: int, path: Path) -> None:
        payload = {
            "step": int(step),
            "config": self.config,
            "model_state_dict": self.denoise_model.state_dict(),
            "ema_model_state_dict": self.ema_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_valid_loss": self.best_valid_loss,
        }
        torch.save(payload, path)

    def _encode_condition(self, batch: dict[str, Tensor]) -> Tensor | None:
        if self.source_encoder is None:
            return None
        return self.source_encoder(
            batch["source_num"],
            batch["source_cat"],
            batch["source_num_mask"],
            batch["source_cat_mask"],
        )

    def _build_model_kwargs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.source_encoder is not None:
            return {}
        keys = ("source_num", "source_cat", "source_num_mask", "source_cat_mask")
        return {key: batch[key] for key in keys if key in batch}

    def _update_ema(self) -> None:
        with torch.no_grad():
            for ema_parameter, parameter in zip(
                self.ema_model.parameters(),
                self.denoise_model.parameters(),
            ):
                ema_parameter.mul_(self.ema_rate).add_(
                    parameter.detach(),
                    alpha=1.0 - self.ema_rate,
                )

    def _ensure_metrics_header(self) -> None:
        if not self.is_main_process:
            return
        if self.metrics_path.exists():
            return
        with self.metrics_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "split", "loss", "loss_gaussian", "loss_multinomial"])

    def _log_metrics(self, step: int, split: str, metrics: dict[str, float]) -> None:
        with self.metrics_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    step,
                    split,
                    metrics.get("loss", 0.0),
                    metrics.get("loss_gaussian", 0.0),
                    metrics.get("loss_multinomial", 0.0),
                ]
            )


def _cycle(loader: DataLoader) -> Iterator[dict[str, Tensor]]:
    epoch = 0
    while True:
        sampler = getattr(loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def _move_batch_to_device(
    batch: dict[str, Tensor],
    device: torch.device,
) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _format_metrics(step: int, split: str, metrics: dict[str, float]) -> str:
    return (
        f"step={step} split={split} "
        f"loss={metrics.get('loss', 0.0):.6f} "
        f"gaussian={metrics.get('loss_gaussian', 0.0):.6f} "
        f"multinomial={metrics.get('loss_multinomial', 0.0):.6f}"
    )


def _unwrap_ddp(module: nn.Module) -> nn.Module:
    return module.module if hasattr(module, "module") else module


def _all_reduce_mean(
    metrics: dict[str, Tensor],
    distributed: bool,
) -> dict[str, Tensor]:
    if not distributed:
        return metrics
    reduced = {}
    for key, value in metrics.items():
        tensor = value.detach().clone()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= dist.get_world_size()
        reduced[key] = tensor
    return reduced
