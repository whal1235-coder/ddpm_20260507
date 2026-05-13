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
    """Decoder-style transformer denoiser over source and noisy target tokens."""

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
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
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
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.source_n_tokens = self.source_n_num_features + self.source_n_cat_features
        self.target_n_tokens = self.target_n_num_features + self.target_n_cat_features

        self.tokenizer = SourceTargetTabularTokenizer(
            source_n_num_features=self.source_n_num_features,
            source_category_sizes=self.source_category_sizes,
            target_n_num_features=self.target_n_num_features,
            target_category_sizes=self.target_category_sizes,
            d_model=d_model,
        )
        self.time_embedding = SinusoidalTimeEmbedding(d_model)
        self.source_k_proj = (
            nn.Linear(d_model, d_model) if self.source_n_tokens > 0 else None
        )
        self.source_v_proj = (
            nn.Linear(d_model, d_model) if self.source_n_tokens > 0 else None
        )
        self.layers = nn.ModuleList(
            [
                _TargetDecoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.num_heads = nn.ModuleList(
            [nn.Linear(d_model, 1) for _ in range(self.target_n_num_features)]
        )
        self.cat_heads = nn.ModuleList(
            [nn.Linear(d_model, size) for size in self.target_category_sizes]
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

        tokenized = self.tokenizer(
            source_num=source_num,
            source_cat=source_cat,
            source_num_mask=source_num_mask,
            source_cat_mask=source_cat_mask,
            target_num=target_num,
            target_cat=target_cat,
            target_num_mask=target_num_mask,
            target_cat_mask=target_cat_mask,
        )
        source_tokens = tokenized["source_tokens"]
        source_mask = tokenized["source_mask"].to(dtype=torch.bool)
        target_tokens = tokenized["target_tokens"]
        target_mask = tokenized["target_mask"].to(dtype=torch.bool)

        time_values = self.time_embedding(timesteps).to(dtype=target_tokens.dtype)
        target_hidden = target_tokens + time_values.unsqueeze(1)
        source_k, source_v = self._source_key_values(source_tokens, source_mask)
        for layer in self.layers:
            target_hidden = layer(
                target_hidden,
                target_mask,
                source_k=source_k,
                source_v=source_v,
                source_mask=source_mask,
            )
        hidden = self.output_norm(target_hidden)

        outputs = []
        if self.target_n_num_features > 0:
            num_hidden = hidden[:, : self.target_n_num_features]
            outputs.append(
                torch.cat(
                    [
                        head(num_hidden[:, index])
                        for index, head in enumerate(self.num_heads)
                    ],
                    dim=1,
                )
            )
        if self.target_n_cat_features > 0:
            cat_hidden = hidden[:, self.target_n_num_features :]
            outputs.append(
                torch.cat(
                    [
                        head(cat_hidden[:, index])
                        for index, head in enumerate(self.cat_heads)
                    ],
                    dim=1,
                )
            )
        return torch.cat(outputs, dim=1)

    def _source_key_values(
        self,
        source_tokens: Tensor,
        source_mask: Tensor,
    ) -> tuple[Tensor | None, Tensor | None]:
        if self.source_n_tokens == 0:
            return None, None
        if self.source_k_proj is None or self.source_v_proj is None:
            raise ValueError("Source projections are not initialized.")
        source_mask_values = source_mask.to(dtype=source_tokens.dtype).unsqueeze(2)
        source_k = self.source_k_proj(source_tokens) * source_mask_values
        source_v = self.source_v_proj(source_tokens) * source_mask_values
        return _split_heads(source_k, self.n_heads), _split_heads(source_v, self.n_heads)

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


class _TargetDecoderLayer(nn.Module):
    """Pre-norm target decoder layer with reused source key/value tensors."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.self_norm = nn.LayerNorm(d_model)
        self.cross_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.self_q_proj = nn.Linear(d_model, d_model)
        self.self_k_proj = nn.Linear(d_model, d_model)
        self.self_v_proj = nn.Linear(d_model, d_model)
        self.self_out_proj = nn.Linear(d_model, d_model)
        self.cross_q_proj = nn.Linear(d_model, d_model)
        self.cross_out_proj = nn.Linear(d_model, d_model)
        self.ffn_in = nn.Linear(d_model, dim_feedforward)
        self.ffn_out = nn.Linear(dim_feedforward, d_model)
        self.activation = _make_activation(activation)
        self.attn_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        target: Tensor,
        target_mask: Tensor,
        *,
        source_k: Tensor | None,
        source_v: Tensor | None,
        source_mask: Tensor,
    ) -> Tensor:
        target_mask_values = target_mask.to(dtype=target.dtype).unsqueeze(2)

        self_input = self.self_norm(target)
        self_q = self.self_q_proj(self_input) * target_mask_values
        self_k = self.self_k_proj(self_input) * target_mask_values
        self_v = self.self_v_proj(self_input) * target_mask_values
        self_attn = _masked_attention(
            _split_heads(self_q, self.n_heads),
            _split_heads(self_k, self.n_heads),
            _split_heads(self_v, self.n_heads),
            query_mask=target_mask,
            key_mask=target_mask,
            dropout=self.attn_dropout,
        )
        self_update = self.self_out_proj(_merge_heads(self_attn)) * target_mask_values
        target = target + self.residual_dropout(self_update)

        if source_k is not None and source_v is not None:
            cross_input = self.cross_norm(target)
            cross_q = self.cross_q_proj(cross_input) * target_mask_values
            cross_attn = _masked_attention(
                _split_heads(cross_q, self.n_heads),
                source_k,
                source_v,
                query_mask=target_mask,
                key_mask=source_mask,
                dropout=self.attn_dropout,
            )
            cross_update = self.cross_out_proj(_merge_heads(cross_attn))
            cross_update = cross_update * target_mask_values
            target = target + self.residual_dropout(cross_update)

        ffn_input = self.ffn_norm(target)
        ffn_update = self.ffn_out(
            self.ffn_dropout(self.activation(self.ffn_in(ffn_input)))
        )
        ffn_update = ffn_update * target_mask_values
        return target + self.residual_dropout(ffn_update)


def _split_heads(values: Tensor, n_heads: int) -> Tensor:
    batch_size, n_tokens, d_model = values.shape
    head_dim = d_model // n_heads
    return values.view(batch_size, n_tokens, n_heads, head_dim).transpose(1, 2)


def _merge_heads(values: Tensor) -> Tensor:
    batch_size, n_heads, n_tokens, head_dim = values.shape
    return values.transpose(1, 2).reshape(batch_size, n_tokens, n_heads * head_dim)


def _masked_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    query_mask: Tensor,
    key_mask: Tensor,
    dropout: nn.Module,
) -> Tensor:
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    key_mask = key_mask.to(dtype=torch.bool)
    has_key = key_mask.any(dim=1)
    scores = scores.masked_fill(~key_mask[:, None, None, :], -torch.inf)
    scores = torch.where(has_key[:, None, None, None], scores, torch.zeros_like(scores))
    weights = torch.softmax(scores, dim=-1)
    weights = weights * key_mask[:, None, None, :].to(dtype=weights.dtype)
    weights = weights * query_mask[:, None, :, None].to(dtype=weights.dtype)
    weights = dropout(weights)
    output = torch.matmul(weights, value)
    return output * query_mask[:, None, :, None].to(dtype=output.dtype)


def _make_activation(name: str) -> nn.Module:
    normalized = name.lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "silu":
        return nn.SiLU()
    if normalized == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")
