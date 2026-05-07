"""Denoising backbones for conditional tabular diffusion."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from ddpm_knhanes.models.encoding import SourceTargetTabularTokenizer


class SinusoidalTimeEmbedding(nn.Module):
    """Create sinusoidal timestep embeddings."""

    def __init__(self, embedding_dim: int, max_period: int = 10000) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if max_period <= 0:
            raise ValueError("max_period must be positive.")
        self.embedding_dim = int(embedding_dim)
        self.max_period = int(max_period)

    def forward(self, timesteps: Tensor) -> Tensor:
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape (batch,).")
        half_dim = self.embedding_dim // 2
        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(
                start=0,
                end=half_dim,
                dtype=torch.float32,
                device=timesteps.device,
            )
            / half_dim
        )
        args = timesteps[:, None].float() * frequencies[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
        if self.embedding_dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])],
                dim=1,
            )
        return embedding


class MLPDenoiser(nn.Module):
    """Simple conditional MLP denoiser.

    The network does not project target or condition inputs separately. It
    concatenates noisy target values, source condition values, and sinusoidal
    timestep embeddings, then predicts a denoised target-sized output.
    """

    def __init__(
        self,
        *,
        target_dim: int,
        condition_dim: int,
        time_embedding_dim: int,
        hidden_layers: Sequence[int],
        dropout: float = 0.0,
        activation: str = "relu",
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if target_dim <= 0:
            raise ValueError("target_dim must be positive.")
        if condition_dim < 0:
            raise ValueError("condition_dim must not be negative.")
        if time_embedding_dim <= 0:
            raise ValueError("time_embedding_dim must be positive.")
        if dropout < 0 or dropout >= 1:
            raise ValueError("dropout must be in [0, 1).")

        self.target_dim = int(target_dim)
        self.condition_dim = int(condition_dim)
        self.time_embedding_dim = int(time_embedding_dim)
        self.hidden_layers = [int(width) for width in hidden_layers]
        self.batch_norm = bool(batch_norm)
        if any(width <= 0 for width in self.hidden_layers):
            raise ValueError("All hidden layer widths must be positive.")

        self.time_embedding = SinusoidalTimeEmbedding(self.time_embedding_dim)
        input_dim = self.target_dim + self.condition_dim + self.time_embedding_dim

        layers: list[nn.Module] = []
        previous_dim = input_dim
        for width in self.hidden_layers:
            layers.append(nn.Linear(previous_dim, width))
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(width))
            layers.append(_make_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous_dim = width
        layers.append(nn.Linear(previous_dim, self.target_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        noisy_target: Tensor,
        timesteps: Tensor,
        *,
        condition: Tensor | None = None,
    ) -> Tensor:
        if noisy_target.ndim != 2:
            raise ValueError("noisy_target must have shape (batch, target_dim).")
        if noisy_target.shape[1] != self.target_dim:
            raise ValueError(
                f"Expected noisy_target dim {self.target_dim}, got {noisy_target.shape[1]}."
            )
        if timesteps.ndim != 1 or timesteps.shape[0] != noisy_target.shape[0]:
            raise ValueError("timesteps must have shape (batch,).")

        if self.condition_dim == 0:
            condition_values = noisy_target.new_empty((noisy_target.shape[0], 0))
        else:
            if condition is None:
                raise ValueError("condition is required when condition_dim > 0.")
            if condition.ndim != 2:
                raise ValueError("condition must have shape (batch, condition_dim).")
            if condition.shape != (noisy_target.shape[0], self.condition_dim):
                raise ValueError(
                    f"Expected condition shape "
                    f"{(noisy_target.shape[0], self.condition_dim)}, "
                    f"got {tuple(condition.shape)}."
                )
            condition_values = condition.to(dtype=noisy_target.dtype)

        time_values = self.time_embedding(timesteps).to(dtype=noisy_target.dtype)
        model_input = torch.cat(
            [noisy_target, condition_values, time_values],
            dim=1,
        )
        return self.net(model_input)


class TransformerDenoiser(nn.Module):
    """Transformer denoiser over source context and noisy target feature tokens."""

    uses_target_masks = True

    def __init__(
        self,
        *,
        source_n_num_features: int = 0,
        source_category_sizes: Sequence[int] = (),
        target_n_num_features: int,
        target_category_sizes: Sequence[int],
        d_model: int,
        n_heads: int,
        n_layers: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if target_n_num_features < 0:
            raise ValueError("target_n_num_features must not be negative.")
        if d_model <= 0:
            raise ValueError("d_model must be positive.")
        if n_heads <= 0:
            raise ValueError("n_heads must be positive.")
        if n_layers <= 0:
            raise ValueError("n_layers must be positive.")
        if dim_feedforward <= 0:
            raise ValueError("dim_feedforward must be positive.")
        if dropout < 0 or dropout >= 1:
            raise ValueError("dropout must be in [0, 1).")

        self.source_n_num_features = int(source_n_num_features)
        self.source_category_sizes = [int(size) for size in source_category_sizes]
        self.source_n_cat_features = len(self.source_category_sizes)
        self.target_n_num_features = int(target_n_num_features)
        self.target_category_sizes = [int(size) for size in target_category_sizes]
        if any(size <= 0 for size in self.source_category_sizes):
            raise ValueError("All source category sizes must be positive.")
        if any(size <= 0 for size in self.target_category_sizes):
            raise ValueError("All target category sizes must be positive.")
        self.target_n_cat_features = len(self.target_category_sizes)
        self.target_cat_dim = sum(self.target_category_sizes)
        self.target_dim = self.target_n_num_features + self.target_cat_dim
        if self.target_dim <= 0:
            raise ValueError("At least one target feature is required.")

        self.tokenizer = SourceTargetTabularTokenizer(
            source_n_num_features=self.source_n_num_features,
            source_category_sizes=self.source_category_sizes,
            target_n_num_features=self.target_n_num_features,
            target_category_sizes=self.target_category_sizes,
            d_model=d_model,
        )
        self.time_embedding = SinusoidalTimeEmbedding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_norm = nn.LayerNorm(d_model)
        self.num_head = (
            nn.Linear(d_model, 1) if self.target_n_num_features > 0 else None
        )
        self.target_max_n_classes = max(self.target_category_sizes, default=0)
        self.cat_head = (
            nn.Linear(d_model, self.target_max_n_classes)
            if self.target_n_cat_features > 0
            else None
        )

        self.register_buffer(
            "target_cat_offsets",
            torch.tensor(
                [0, *torch.tensor(self.target_category_sizes).cumsum(0).tolist()],
                dtype=torch.long,
            ),
        )
        self.register_buffer(
            "target_cat_sizes",
            torch.tensor(self.target_category_sizes, dtype=torch.long),
        )

    def forward(
        self,
        noisy_target: Tensor,
        timesteps: Tensor,
        *,
        condition: Tensor | None = None,
        source_num: Tensor | None = None,
        source_cat: Tensor | None = None,
        source_num_mask: Tensor | None = None,
        source_cat_mask: Tensor | None = None,
        target_num_mask: Tensor | None = None,
        target_cat_mask: Tensor | None = None,
    ) -> Tensor:
        if condition is not None:
            raise ValueError("TransformerDenoiser expects raw source tensors, not condition.")
        if noisy_target.ndim != 2:
            raise ValueError("noisy_target must have shape (batch, target_dim).")
        if noisy_target.shape[1] != self.target_dim:
            raise ValueError(
                f"Expected noisy_target dim {self.target_dim}, "
                f"got {noisy_target.shape[1]}."
            )
        if timesteps.ndim != 1 or timesteps.shape[0] != noisy_target.shape[0]:
            raise ValueError("timesteps must have shape (batch,).")

        batch_size = int(noisy_target.shape[0])
        device = noisy_target.device
        target_num = noisy_target[:, : self.target_n_num_features]
        target_log_cat = noisy_target[:, self.target_n_num_features :]
        target_cat = self._log_cat_to_index(target_log_cat)
        target_num_mask = self._default_mask(
            target_num_mask,
            batch_size,
            self.target_n_num_features,
            device,
        )
        target_cat_mask = self._default_mask(
            target_cat_mask,
            batch_size,
            self.target_n_cat_features,
            device,
        )
        if self.target_n_cat_features > 0:
            target_cat = torch.where(
                target_cat_mask.to(dtype=torch.bool),
                target_cat,
                torch.full_like(target_cat, -1),
            )

        if self.source_n_num_features == 0:
            source_num = noisy_target.new_empty((batch_size, 0))
            source_num_mask = noisy_target.new_empty((batch_size, 0))
        if self.source_n_cat_features == 0:
            source_cat = torch.empty((batch_size, 0), device=device, dtype=torch.long)
            source_cat_mask = noisy_target.new_empty((batch_size, 0))

        tokens = self.tokenizer(
            source_num=source_num,
            source_cat=source_cat,
            source_num_mask=source_num_mask,
            source_cat_mask=source_cat_mask,
            target_num=target_num,
            target_cat=target_cat,
            target_num_mask=target_num_mask,
            target_cat_mask=target_cat_mask,
        )
        time_values = self.time_embedding(timesteps).to(dtype=tokens.dtype).unsqueeze(1)
        hidden = self.transformer(tokens + time_values)
        hidden = self.output_norm(hidden)

        target_num_start = self.source_n_num_features
        target_num_end = target_num_start + self.target_n_num_features
        target_cat_start = (
            self.source_n_num_features
            + self.target_n_num_features
            + self.source_n_cat_features
        )
        target_cat_end = target_cat_start + self.target_n_cat_features

        outputs = []
        if self.target_n_num_features > 0:
            num_hidden = hidden[:, target_num_start:target_num_end]
            outputs.append(self.num_head(num_hidden).squeeze(2))
        if self.target_n_cat_features > 0:
            cat_hidden = hidden[:, target_cat_start:target_cat_end]
            cat_logits = self.cat_head(cat_hidden)
            outputs.append(self._flatten_target_cat_logits(cat_logits))
        return torch.cat(outputs, dim=1)

    def _log_cat_to_index(self, log_cat: Tensor) -> Tensor:
        if self.target_n_cat_features == 0:
            return torch.empty(
                (log_cat.shape[0], 0),
                device=log_cat.device,
                dtype=torch.long,
            )
        if log_cat.shape[1] != self.target_cat_dim:
            raise ValueError(
                f"Expected categorical dim {self.target_cat_dim}, got {log_cat.shape[1]}."
            )
        indices = []
        for start, end in zip(
            self.target_cat_offsets[:-1].tolist(),
            self.target_cat_offsets[1:].tolist(),
        ):
            indices.append(log_cat[:, start:end].argmax(dim=1, keepdim=True))
        return torch.cat(indices, dim=1)

    def _flatten_target_cat_logits(self, logits: Tensor) -> Tensor:
        if logits.shape != (
            logits.shape[0],
            self.target_n_cat_features,
            self.target_max_n_classes,
        ):
            raise ValueError(
                "Categorical logits must have shape "
                f"(batch, {self.target_n_cat_features}, {self.target_max_n_classes})."
            )
        parts = [
            logits[:, index, : int(size)]
            for index, size in enumerate(self.target_category_sizes)
        ]
        return torch.cat(parts, dim=1)

    @staticmethod
    def _default_mask(
        mask: Tensor | None,
        batch_size: int,
        n_features: int,
        device: torch.device,
    ) -> Tensor:
        if mask is None:
            return torch.ones((batch_size, n_features), device=device, dtype=torch.float32)
        return mask.to(device=device, dtype=torch.float32)


def _make_activation(name: str) -> nn.Module:
    normalized = name.lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "silu":
        return nn.SiLU()
    if normalized == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")
