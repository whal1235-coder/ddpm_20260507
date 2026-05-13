"""Conditional VAE modules for mixed tabular targets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ddpm_knhanes.models.encoding import make_eddi_source_encoder


class ConditionalMixedTypeVAE(nn.Module):
    """Mixed-type VAE conditioned on mask-aware source feature encodings."""

    def __init__(
        self,
        *,
        source_n_num_features: int,
        source_category_sizes: Sequence[int],
        target_n_num_features: int,
        target_category_sizes: Sequence[int],
        source_encoder_config: Mapping[str, object],
        latent_dim: int,
        encoder_hidden_layers: Sequence[int] = (),
        prior_hidden_layers: Sequence[int] | None = None,
        decoder_hidden_layers: Sequence[int] = (),
        target_num_loss_weights: Sequence[float] | None = None,
        target_cat_loss_weights: Sequence[float] | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if target_n_num_features < 0:
            raise ValueError("target_n_num_features must not be negative.")
        if dropout < 0 or dropout >= 1:
            raise ValueError("dropout must be in [0, 1).")

        self.target_n_num_features = int(target_n_num_features)
        self.target_category_sizes = [int(size) for size in target_category_sizes]
        if any(size <= 0 for size in self.target_category_sizes):
            raise ValueError("All target category sizes must be positive.")
        self.target_n_cat_features = len(self.target_category_sizes)
        self.target_cat_dim = sum(self.target_category_sizes)
        if self.target_n_num_features + self.target_n_cat_features <= 0:
            raise ValueError("At least one target feature is required.")
        self.latent_dim = int(latent_dim)

        self.source_encoder = _build_eddi_encoder(
            role="source",
            n_num_features=source_n_num_features,
            category_sizes=source_category_sizes,
            config=source_encoder_config,
        )
        condition_dim = self.source_encoder.output_dim
        target_context_dim = (
            self.target_n_num_features
            + self.target_cat_dim
            + self.target_n_num_features
            + self.target_n_cat_features
        )
        self.encoder = _make_mlp(
            input_dim=condition_dim + target_context_dim,
            hidden_layers=encoder_hidden_layers,
            output_dim=2 * self.latent_dim,
            dropout=dropout,
            activation=activation,
            batch_norm=batch_norm,
        )
        self.prior = _make_mlp(
            input_dim=condition_dim,
            hidden_layers=(
                encoder_hidden_layers
                if prior_hidden_layers is None
                else prior_hidden_layers
            ),
            output_dim=2 * self.latent_dim,
            dropout=dropout,
            activation=activation,
            batch_norm=batch_norm,
        )
        self.decoder = _make_mlp(
            input_dim=condition_dim + self.latent_dim,
            hidden_layers=decoder_hidden_layers,
            output_dim=self.target_n_num_features + self.target_cat_dim,
            dropout=dropout,
            activation=activation,
            batch_norm=batch_norm,
        )
        self.register_buffer(
            "target_category_sizes_tensor",
            torch.tensor(self.target_category_sizes, dtype=torch.long),
        )
        self.register_buffer(
            "target_num_loss_weights",
            _loss_weight_tensor(
                target_num_loss_weights,
                expected_features=self.target_n_num_features,
                name="target_num_loss_weights",
            ),
        )
        self.register_buffer(
            "target_cat_loss_weights",
            _loss_weight_tensor(
                target_cat_loss_weights,
                expected_features=self.target_n_cat_features,
                name="target_cat_loss_weights",
            ),
        )

    @property
    def condition_dim(self) -> int:
        return self.source_encoder.output_dim

    def encode_condition(
        self,
        *,
        source_num: Tensor | None,
        source_cat: Tensor | None,
        source_num_mask: Tensor | None,
        source_cat_mask: Tensor | None,
    ) -> Tensor:
        return self.source_encoder(
            source_num,
            source_cat,
            source_num_mask,
            source_cat_mask,
        )

    def encode(
        self,
        *,
        source_num: Tensor | None,
        source_cat: Tensor | None,
        source_num_mask: Tensor | None,
        source_cat_mask: Tensor | None,
        target_num: Tensor | None,
        target_cat: Tensor | None,
        target_num_mask: Tensor | None,
        target_cat_mask: Tensor | None,
        context_target_num: Tensor | None = None,
        context_target_cat: Tensor | None = None,
        context_target_num_mask: Tensor | None = None,
        context_target_cat_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        condition = self.encode_condition(
            source_num=source_num,
            source_cat=source_cat,
            source_num_mask=source_num_mask,
            source_cat_mask=source_cat_mask,
        )
        target_context = self.encode_target_context(
            target_num=target_num if context_target_num is None else context_target_num,
            target_cat=target_cat if context_target_cat is None else context_target_cat,
            target_num_mask=(
                target_num_mask
                if context_target_num_mask is None
                else context_target_num_mask
            ),
            target_cat_mask=(
                target_cat_mask
                if context_target_cat_mask is None
                else context_target_cat_mask
            ),
        )
        parameters = self.encoder(torch.cat([target_context, condition], dim=1))
        mu, logvar = parameters.chunk(2, dim=1)
        return mu, logvar, condition

    def encode_prior(self, condition: Tensor) -> tuple[Tensor, Tensor]:
        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"condition must have shape (batch, {self.condition_dim}), "
                f"got {tuple(condition.shape)}."
            )
        parameters = self.prior(condition)
        prior_mu, prior_logvar = parameters.chunk(2, dim=1)
        return prior_mu, prior_logvar

    def encode_target_context(
        self,
        *,
        target_num: Tensor | None,
        target_cat: Tensor | None,
        target_num_mask: Tensor | None,
        target_cat_mask: Tensor | None,
    ) -> Tensor:
        batch_size = _infer_batch_size(
            target_num,
            target_cat,
            target_num_mask,
            target_cat_mask,
        )
        device = _infer_device(target_num, target_cat, target_num_mask, target_cat_mask)
        if self.target_n_num_features == 0:
            num_values = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
            num_mask = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
        else:
            num_values = _validate_matrix(
                target_num,
                "target_num",
                self.target_n_num_features,
            ).to(device=device, dtype=torch.float32)
            num_mask = _validate_matrix(
                target_num_mask,
                "target_num_mask",
                self.target_n_num_features,
            ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        if self.target_n_cat_features == 0:
            cat_values = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
            cat_mask = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
        else:
            target_cat = _validate_matrix(
                target_cat,
                "target_cat",
                self.target_n_cat_features,
            ).to(device=device, dtype=torch.long)
            cat_mask = _validate_matrix(
                target_cat_mask,
                "target_cat_mask",
                self.target_n_cat_features,
            ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            self._validate_target_cat_range(target_cat, cat_mask)
            cat_values = self._target_cat_onehot(target_cat, cat_mask)

        return torch.cat([num_values, cat_values, num_mask, cat_mask], dim=1)

    def _target_cat_onehot(self, target_cat: Tensor, cat_mask: Tensor) -> Tensor:
        encoded = []
        valid = cat_mask.to(dtype=torch.bool)
        for feature_index, size in enumerate(self.target_category_sizes):
            values = target_cat[:, feature_index].clamp(min=0, max=size - 1)
            onehot = F.one_hot(values, num_classes=size).to(dtype=torch.float32)
            onehot = onehot * valid[:, feature_index].unsqueeze(1).to(dtype=torch.float32)
            encoded.append(onehot)
        return torch.cat(encoded, dim=1)

    def reparameterize(
        self,
        mu: Tensor,
        logvar: Tensor,
        *,
        sample: bool | None = None,
    ) -> Tensor:
        if self.training if sample is None else sample:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z: Tensor, condition: Tensor) -> dict[str, Tensor]:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"z must have shape (batch, {self.latent_dim}), got {tuple(z.shape)}."
            )
        if condition.ndim != 2 or condition.shape[0] != z.shape[0]:
            raise ValueError("condition must have shape (batch, condition_dim).")
        decoded = self.decoder(torch.cat([z, condition], dim=1))
        num_mean = decoded[:, : self.target_n_num_features]
        cat_logits = decoded[:, self.target_n_num_features :]
        return {"num_mean": num_mean, "cat_logits": cat_logits}

    def forward(
        self,
        *,
        source_num: Tensor | None,
        source_cat: Tensor | None,
        source_num_mask: Tensor | None,
        source_cat_mask: Tensor | None,
        target_num: Tensor | None,
        target_cat: Tensor | None,
        target_num_mask: Tensor | None,
        target_cat_mask: Tensor | None,
        context_target_num: Tensor | None = None,
        context_target_cat: Tensor | None = None,
        context_target_num_mask: Tensor | None = None,
        context_target_cat_mask: Tensor | None = None,
        sample_latent: bool | None = None,
    ) -> dict[str, Tensor]:
        mu, logvar, condition = self.encode(
            source_num=source_num,
            source_cat=source_cat,
            source_num_mask=source_num_mask,
            source_cat_mask=source_cat_mask,
            target_num=target_num,
            target_cat=target_cat,
            target_num_mask=target_num_mask,
            target_cat_mask=target_cat_mask,
            context_target_num=context_target_num,
            context_target_cat=context_target_cat,
            context_target_num_mask=context_target_num_mask,
            context_target_cat_mask=context_target_cat_mask,
        )
        z = self.reparameterize(mu, logvar, sample=sample_latent)
        prior_mu, prior_logvar = self.encode_prior(condition)
        decoded = self.decode(z, condition)
        return {
            "mu": mu,
            "logvar": logvar,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "z": z,
            "condition": condition,
            **decoded,
        }

    def sample_prior(self, condition: Tensor, *, sample: bool = True) -> Tensor:
        prior_mu, prior_logvar = self.encode_prior(condition)
        return self.reparameterize(prior_mu, prior_logvar, sample=sample)

    def loss(
        self,
        *,
        source_num: Tensor | None,
        source_cat: Tensor | None,
        source_num_mask: Tensor | None,
        source_cat_mask: Tensor | None,
        target_num: Tensor | None,
        target_cat: Tensor | None,
        target_num_mask: Tensor | None,
        target_cat_mask: Tensor | None,
        beta: float = 1.0,
        context_target_num: Tensor | None = None,
        context_target_cat: Tensor | None = None,
        context_target_num_mask: Tensor | None = None,
        context_target_cat_mask: Tensor | None = None,
        sample_latent: bool | None = None,
    ) -> dict[str, Tensor]:
        outputs = self(
            source_num=source_num,
            source_cat=source_cat,
            source_num_mask=source_num_mask,
            source_cat_mask=source_cat_mask,
            target_num=target_num,
            target_cat=target_cat,
            target_num_mask=target_num_mask,
            target_cat_mask=target_cat_mask,
            context_target_num=context_target_num,
            context_target_cat=context_target_cat,
            context_target_num_mask=context_target_num_mask,
            context_target_cat_mask=context_target_cat_mask,
            sample_latent=sample_latent,
        )
        loss_num = self._num_reconstruction_loss(
            outputs["num_mean"],
            target_num,
            target_num_mask,
        )
        loss_cat = self._cat_reconstruction_loss(
            outputs["cat_logits"],
            target_cat,
            target_cat_mask,
        )
        loss_reconstruction = loss_num + loss_cat
        loss_kl = _diagonal_gaussian_kl(
            outputs["mu"],
            outputs["logvar"],
            outputs["prior_mu"],
            outputs["prior_logvar"],
        )
        loss = loss_reconstruction + float(beta) * loss_kl
        observed_num_count = _masked_feature_count(
            target_num_mask,
            self.target_n_num_features,
            device=loss.device,
            dtype=loss.dtype,
            name="target_num_mask",
            weights=self.target_num_loss_weights,
        )
        observed_cat_count = _masked_feature_count(
            target_cat_mask,
            self.target_n_cat_features,
            device=loss.device,
            dtype=loss.dtype,
            name="target_cat_mask",
            weights=self.target_cat_loss_weights,
        )
        observed_feature_count = observed_num_count + observed_cat_count
        batch_size = outputs["mu"].new_tensor(outputs["mu"].shape[0])
        loss_num_sum = loss_num * batch_size
        loss_cat_sum = loss_cat * batch_size
        loss_reconstruction_sum = loss_reconstruction * batch_size
        loss_kl_sum = loss_kl * batch_size
        loss_sum = loss * batch_size
        return {
            "loss": loss,
            "loss_reconstruction": loss_reconstruction,
            "loss_num": loss_num,
            "loss_cat": loss_cat,
            "loss_kl": loss_kl,
            "loss_per_observed_feature": _safe_divide(loss_sum, observed_feature_count),
            "loss_reconstruction_per_observed_feature": _safe_divide(
                loss_reconstruction_sum,
                observed_feature_count,
            ),
            "loss_num_per_observed_feature": _safe_divide(
                loss_num_sum,
                observed_num_count,
            ),
            "loss_cat_per_observed_feature": _safe_divide(
                loss_cat_sum,
                observed_cat_count,
            ),
            "loss_kl_per_observed_feature": _safe_divide(
                loss_kl_sum,
                observed_feature_count,
            ),
            "loss_observed_sum": loss_sum,
            "loss_reconstruction_observed_sum": loss_reconstruction_sum,
            "loss_num_observed_sum": loss_num_sum,
            "loss_cat_observed_sum": loss_cat_sum,
            "loss_kl_observed_sum": loss_kl_sum,
            "observed_feature_count": observed_feature_count,
            "observed_num_count": observed_num_count,
            "observed_cat_count": observed_cat_count,
            **outputs,
        }

    def _num_reconstruction_loss(
        self,
        num_mean: Tensor,
        target: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor:
        if self.target_n_num_features == 0:
            return num_mean.new_zeros(())
        target = _validate_matrix(target, "target_num", self.target_n_num_features).to(
            device=num_mean.device,
            dtype=num_mean.dtype,
        )
        mask = _validate_matrix(mask, "target_num_mask", self.target_n_num_features).to(
            device=num_mean.device,
            dtype=num_mean.dtype,
        ).clamp(0.0, 1.0)
        return _masked_feature_sum_mean(
            (num_mean - target) ** 2,
            mask,
            self.target_num_loss_weights,
        )

    def _cat_reconstruction_loss(
        self,
        cat_logits: Tensor,
        target: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor:
        if self.target_n_cat_features == 0:
            return cat_logits.new_zeros(())
        target = _validate_matrix(target, "target_cat", self.target_n_cat_features).to(
            device=cat_logits.device,
            dtype=torch.long,
        )
        mask = _validate_matrix(mask, "target_cat_mask", self.target_n_cat_features).to(
            device=cat_logits.device,
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        self._validate_target_cat_range(target, mask)

        per_feature = torch.empty(
            (cat_logits.shape[0], self.target_n_cat_features),
            device=cat_logits.device,
            dtype=cat_logits.dtype,
        )
        offset = 0
        for feature_index, size in enumerate(self.target_category_sizes):
            logits = cat_logits[:, offset : offset + size]
            safe_target = target[:, feature_index].clamp(min=0, max=size - 1)
            per_feature[:, feature_index] = F.cross_entropy(
                logits,
                safe_target,
                reduction="none",
            )
            offset += size
        return _masked_feature_sum_mean(
            per_feature,
            mask,
            self.target_cat_loss_weights,
        )

    def _validate_target_cat_range(self, values: Tensor, mask: Tensor) -> None:
        if torch.any(values < 0):
            raise ValueError("Categorical values must be non-negative class ids.")
        valid = mask.to(dtype=torch.bool)
        if not valid.any():
            return
        sizes = self.target_category_sizes_tensor.to(device=values.device).view(1, -1)
        invalid = valid & ((values == 0) | (values >= sizes))
        if torch.any(invalid):
            raise ValueError("Target categorical values contain invalid observed ids.")


def _build_eddi_encoder(
    *,
    role: str,
    n_num_features: int,
    category_sizes: Sequence[int],
    config: Mapping[str, object],
) -> nn.Module:
    encoder_type = str(config.get("type", "eddi")).lower()
    type_variants = {
        "eddi": "current",
        "set": "current",
        "eddi_cat_feature_only": "cat_feature_only",
        "cat_feature_only": "cat_feature_only",
        "categorical_feature_only": "cat_feature_only",
        "feature_only": "cat_feature_only",
        "cat_no_value": "cat_feature_only",
        "no_cat_value": "cat_feature_only",
        "eddi_cat_concat": "cat_concat",
        "cat_concat": "cat_concat",
        "categorical_concat": "cat_concat",
        "eddi_concat": "concat",
        "concat": "concat",
        "eddi_add_concat": "add_concat",
        "eddi_concat_add": "add_concat",
        "add_concat": "add_concat",
        "concat_add": "add_concat",
        "eddi_paper": "paper",
        "paper": "paper",
        "eddi_github": "github",
        "github": "github",
    }
    if encoder_type not in type_variants:
        raise ValueError(
            f"{role}_encoder.type must be one of: eddi, set, "
            "eddi_cat_feature_only, eddi_cat_concat, eddi_concat, eddi_add_concat, "
            "eddi_paper, eddi_github."
        )
    embedding_dim = int(config.get("embedding_dim", 64))
    output_dim = int(config.get("output_dim", embedding_dim))
    hidden_layers = config.get("hidden_layers", [])
    if not isinstance(hidden_layers, Sequence) or isinstance(hidden_layers, str):
        raise ValueError(f"{role}_encoder.hidden_layers must be a sequence.")
    return make_eddi_source_encoder(
        role=role,
        n_num_features=n_num_features,
        category_sizes=category_sizes,
        embedding_dim=embedding_dim,
        hidden_layers=hidden_layers,
        output_dim=output_dim,
        aggregation=str(config.get("aggregation", "sum")),
        variant=str(config.get("variant", type_variants[encoder_type])),
    )


def _make_mlp(
    *,
    input_dim: int,
    hidden_layers: Sequence[int],
    output_dim: int,
    dropout: float = 0.0,
    activation: str = "relu",
    batch_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = int(input_dim)
    for hidden_dim in hidden_layers:
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError("Hidden layer dimensions must be positive.")
        layers.append(nn.Linear(current_dim, hidden_dim))
        if batch_norm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(_make_activation(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, int(output_dim)))
    return nn.Sequential(*layers)


def _make_activation(name: str) -> nn.Module:
    normalized = name.lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "silu":
        return nn.SiLU()
    if normalized == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


def _loss_weight_tensor(
    weights: Sequence[float] | None,
    *,
    expected_features: int,
    name: str,
) -> Tensor:
    if expected_features == 0:
        return torch.empty((0,), dtype=torch.float32)
    if weights is None:
        return torch.ones((expected_features,), dtype=torch.float32)
    if len(weights) != expected_features:
        raise ValueError(
            f"{name} must contain {expected_features} weights, got {len(weights)}."
        )
    tensor = torch.tensor([float(weight) for weight in weights], dtype=torch.float32)
    if torch.any(~torch.isfinite(tensor)) or torch.any(tensor <= 0):
        raise ValueError(f"{name} must contain positive finite weights.")
    return tensor


def _masked_feature_sum_mean(
    per_feature: Tensor,
    mask: Tensor,
    weights: Tensor | None = None,
) -> Tensor:
    if per_feature.shape != mask.shape:
        raise ValueError(
            f"Mask shape must match loss shape: {tuple(mask.shape)} != "
            f"{tuple(per_feature.shape)}."
        )
    if weights is not None:
        weights = weights.to(device=per_feature.device, dtype=per_feature.dtype)
        if weights.ndim != 1 or weights.shape[0] != per_feature.shape[1]:
            raise ValueError(
                f"Weight shape must match feature dimension: {tuple(weights.shape)} "
                f"!= ({per_feature.shape[1]},)."
            )
        mask = mask * weights.view(1, -1)
    return (per_feature * mask).sum(dim=1).mean()


def _masked_feature_count(
    mask: Tensor | None,
    expected_features: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    weights: Tensor | None = None,
) -> Tensor:
    if expected_features == 0:
        return torch.zeros((), device=device, dtype=dtype)
    mask_values = (
        _validate_matrix(mask, name, expected_features)
        .to(device=device, dtype=dtype)
        .clamp(0.0, 1.0)
    )
    if weights is not None:
        weights = weights.to(device=device, dtype=dtype)
        if weights.ndim != 1 or weights.shape[0] != expected_features:
            raise ValueError(
                f"Weight shape must match {name} features: {tuple(weights.shape)} "
                f"!= ({expected_features},)."
            )
        mask_values = mask_values * weights.view(1, -1)
    return mask_values.sum()


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1.0),
        torch.zeros_like(numerator),
    )


def _diagonal_gaussian_kl(
    mu: Tensor,
    logvar: Tensor,
    prior_mu: Tensor,
    prior_logvar: Tensor,
) -> Tensor:
    if (
        mu.shape != logvar.shape
        or mu.shape != prior_mu.shape
        or mu.shape != prior_logvar.shape
    ):
        raise ValueError("Posterior and prior parameters must have matching shapes.")
    var_ratio = (logvar - prior_logvar).exp()
    mean_difference = (mu - prior_mu).pow(2) * (-prior_logvar).exp()
    per_sample = 0.5 * (
        prior_logvar
        - logvar
        + var_ratio
        + mean_difference
        - 1.0
    ).sum(dim=1)
    return per_sample.mean()


def _validate_matrix(
    values: Tensor | None,
    name: str,
    expected_features: int,
) -> Tensor:
    if values is None:
        raise ValueError(f"{name} must not be None when its features exist.")
    if values.ndim != 2:
        raise ValueError(f"{name} must have shape (batch, features).")
    if values.shape[1] != expected_features:
        raise ValueError(
            f"Expected {name} to have {expected_features} features, "
            f"got {values.shape[1]}."
        )
    return values


def _infer_batch_size(*values: Tensor | None) -> int:
    batch_sizes = [int(value.shape[0]) for value in values if value is not None]
    if not batch_sizes:
        raise ValueError("At least one input tensor must be provided.")
    if len(set(batch_sizes)) != 1:
        raise ValueError(f"Input tensors have inconsistent batch sizes: {batch_sizes}")
    return batch_sizes[0]


def _infer_device(*values: Tensor | None) -> torch.device:
    for value in values:
        if value is not None:
            return value.device
    return torch.device("cpu")
