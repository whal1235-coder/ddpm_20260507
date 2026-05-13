"""Partial VAE modules for mixed numerical and categorical tabular data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MixedTypePartialVAE(nn.Module):
    """Partial VAE over one mixed-type tabular feature universe.

    The encoder accepts arbitrary observed masks. Unobserved feature tokens are
    zeroed before summing, matching the Partial VAE/EDDI set-encoder pattern.
    """

    def __init__(
        self,
        *,
        n_num_features: int,
        category_sizes: Sequence[int],
        token_dim: int,
        latent_dim: int,
        pnp_identity_dim: int = 10,
        token_hidden_layers: Sequence[int] = (),
        encoder_hidden_layers: Sequence[int] = (),
        decoder_hidden_layers: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if n_num_features < 0:
            raise ValueError("n_num_features must not be negative.")
        if token_dim <= 0:
            raise ValueError("token_dim must be positive.")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if pnp_identity_dim <= 0:
            raise ValueError("pnp_identity_dim must be positive.")

        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        if any(size <= 0 for size in self.category_sizes):
            raise ValueError("All category sizes must be positive.")
        self.n_cat_features = len(self.category_sizes)
        self.token_dim = int(token_dim)
        self.latent_dim = int(latent_dim)
        self.pnp_identity_dim = int(pnp_identity_dim)
        self.cat_dim = sum(self.category_sizes)
        if self.n_num_features + self.n_cat_features <= 0:
            raise ValueError("At least one numerical or categorical feature is required.")

        if self.n_num_features:
            self.num_feature_identity = nn.Parameter(
                torch.empty(self.n_num_features, self.pnp_identity_dim)
            )
            self.num_feature_bias = nn.Parameter(
                torch.empty(self.n_num_features, 1)
            )
        else:
            self.register_parameter("num_feature_identity", None)
            self.register_parameter("num_feature_bias", None)

        self.max_n_classes = max(self.category_sizes, default=0)
        if self.n_cat_features:
            self.cat_feature_embedding = nn.Embedding(
                self.n_cat_features,
                self.pnp_identity_dim,
            )
            self.cat_value_embedding = nn.Parameter(
                torch.empty(
                    self.n_cat_features,
                    self.max_n_classes,
                    self.pnp_identity_dim,
                )
            )
            self.cat_feature_bias = nn.Parameter(
                torch.empty(self.n_cat_features, 1)
            )
            self.register_buffer(
                "category_sizes_tensor",
                torch.tensor(self.category_sizes, dtype=torch.long),
            )
        else:
            self.cat_feature_embedding = None
            self.cat_value_embedding = None
            self.register_parameter("cat_feature_bias", None)
            self.register_buffer(
                "category_sizes_tensor",
                torch.empty((0,), dtype=torch.long),
            )

        self.token_network = _make_token_mlp(
            input_dim=self.pnp_identity_dim + 1,
            hidden_layers=token_hidden_layers,
            output_dim=self.token_dim,
        )
        self.encoder = _make_mlp(
            input_dim=self.token_dim,
            hidden_layers=encoder_hidden_layers,
            output_dim=2 * self.latent_dim,
        )
        self.decoder = _make_mlp(
            input_dim=self.latent_dim,
            hidden_layers=decoder_hidden_layers,
            output_dim=self.n_num_features + self.cat_dim,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.num_feature_identity is not None:
            nn.init.xavier_uniform_(self.num_feature_identity)
        if self.num_feature_bias is not None:
            nn.init.xavier_uniform_(self.num_feature_bias)
        if self.cat_feature_embedding is not None:
            nn.init.xavier_uniform_(self.cat_feature_embedding.weight)
        if self.cat_value_embedding is not None:
            nn.init.xavier_uniform_(self.cat_value_embedding)
        if self.cat_feature_bias is not None:
            nn.init.xavier_uniform_(self.cat_feature_bias)

    @property
    def n_features(self) -> int:
        return self.n_num_features + self.n_cat_features

    def encode(
        self,
        *,
        num: Tensor | None,
        cat: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        token_inputs, masks = self.encode_tokens(
            num=num,
            cat=cat,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )
        encoded_tokens = self.token_network(token_inputs)
        hidden = torch.relu((encoded_tokens * masks.unsqueeze(-1)).sum(dim=1))
        parameters = self.encoder(hidden)
        mu, logvar = parameters.chunk(2, dim=1)
        return mu, logvar

    def encode_tokens(
        self,
        *,
        num: Tensor | None,
        cat: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        batch_size = _infer_batch_size(num, cat, num_mask, cat_mask)
        device = _infer_device(num, cat, num_mask, cat_mask)
        token_groups = []
        mask_groups = []

        if self.n_num_features:
            if self.num_feature_identity is None or self.num_feature_bias is None:
                raise ValueError("Numerical embeddings are not initialized.")
            num_values = _validate_matrix(num, "num", self.n_num_features).to(
                device=device,
                dtype=self.num_feature_identity.dtype,
            )
            num_mask_values = _validate_matrix(
                num_mask,
                "num_mask",
                self.n_num_features,
            ).to(device=device, dtype=self.num_feature_identity.dtype)
            num_mask_values = num_mask_values.clamp(0.0, 1.0)
            feature_identity = self.num_feature_identity.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )
            feature_bias = self.num_feature_bias.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )
            tokens = torch.cat(
                [
                    num_values.unsqueeze(2) * feature_identity,
                    feature_bias,
                ],
                dim=2,
            )
            token_groups.append(tokens)
            mask_groups.append(num_mask_values)
        else:
            token_groups.append(
                _empty_tokens(batch_size, self.pnp_identity_dim + 1, device)
            )
            mask_groups.append(_empty_mask(batch_size, device))

        if self.n_cat_features:
            if (
                self.cat_feature_embedding is None
                or self.cat_value_embedding is None
                or self.cat_feature_bias is None
            ):
                raise ValueError("Categorical embeddings are not initialized.")
            cat_values = _validate_matrix(cat, "cat", self.n_cat_features).to(
                device=device,
                dtype=torch.long,
            )
            cat_mask_values = _validate_matrix(
                cat_mask,
                "cat_mask",
                self.n_cat_features,
            ).to(device=device, dtype=torch.float32)
            cat_mask_values = cat_mask_values.clamp(0.0, 1.0)
            self._validate_cat_range(cat_values, cat_mask_values)
            feature_ids = torch.arange(self.n_cat_features, device=device)
            feature_tokens = self.cat_feature_embedding(feature_ids)
            safe_values = cat_values.clamp(min=0, max=self.max_n_classes - 1)
            value_tokens = self.cat_value_embedding[
                feature_ids.unsqueeze(0),
                safe_values,
            ]
            feature_bias = self.cat_feature_bias.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )
            token_groups.append(
                torch.cat(
                    [
                        value_tokens * feature_tokens.unsqueeze(0),
                        feature_bias,
                    ],
                    dim=2,
                )
            )
            mask_groups.append(cat_mask_values)
        else:
            token_groups.append(
                _empty_tokens(batch_size, self.pnp_identity_dim + 1, device)
            )
            mask_groups.append(_empty_mask(batch_size, device))

        return torch.cat(token_groups, dim=1), torch.cat(mask_groups, dim=1)

    def decode(self, z: Tensor) -> dict[str, Tensor]:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"z must have shape (batch, {self.latent_dim}), got {tuple(z.shape)}."
            )
        decoded = self.decoder(z)
        num_mean = decoded[:, : self.n_num_features]
        cat_logits = decoded[:, self.n_num_features :]
        return {"num_mean": num_mean, "cat_logits": cat_logits}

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

    def forward(
        self,
        *,
        num: Tensor | None,
        cat: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
        sample_latent: bool | None = None,
    ) -> dict[str, Tensor]:
        mu, logvar = self.encode(
            num=num,
            cat=cat,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )
        z = self.reparameterize(mu, logvar, sample=sample_latent)
        decoded = self.decode(z)
        return {"mu": mu, "logvar": logvar, "z": z, **decoded}

    def loss(
        self,
        *,
        num: Tensor | None,
        cat: Tensor | None,
        encoder_num_mask: Tensor | None,
        encoder_cat_mask: Tensor | None,
        loss_num_mask: Tensor | None,
        loss_cat_mask: Tensor | None,
        beta: float = 1.0,
        sample_latent: bool | None = None,
    ) -> dict[str, Tensor]:
        outputs = self(
            num=num,
            cat=cat,
            num_mask=encoder_num_mask,
            cat_mask=encoder_cat_mask,
            sample_latent=sample_latent,
        )
        loss_num = self._num_reconstruction_loss(
            outputs["num_mean"],
            num,
            loss_num_mask,
        )
        loss_cat = self._cat_reconstruction_loss(
            outputs["cat_logits"],
            cat,
            loss_cat_mask,
        )
        loss_reconstruction = loss_num + loss_cat
        loss_kl = _standard_normal_kl(outputs["mu"], outputs["logvar"])
        loss = loss_reconstruction + float(beta) * loss_kl
        batch_size = outputs["mu"].new_tensor(outputs["mu"].shape[0])
        loss_num_sum = loss_num * batch_size
        loss_cat_sum = loss_cat * batch_size
        loss_reconstruction_sum = loss_reconstruction * batch_size
        loss_kl_sum = loss_kl * batch_size
        loss_sum = loss * batch_size
        observed_num_count = _masked_feature_count(
            loss_num_mask,
            self.n_num_features,
            device=loss.device,
            dtype=loss.dtype,
            name="loss_num_mask",
        )
        observed_cat_count = _masked_feature_count(
            loss_cat_mask,
            self.n_cat_features,
            device=loss.device,
            dtype=loss.dtype,
            name="loss_cat_mask",
        )
        observed_feature_count = observed_num_count + observed_cat_count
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
        if self.n_num_features == 0:
            return num_mean.new_zeros(())
        target = _validate_matrix(target, "num", self.n_num_features).to(
            device=num_mean.device,
            dtype=num_mean.dtype,
        )
        mask = _validate_matrix(mask, "loss_num_mask", self.n_num_features).to(
            device=num_mean.device,
            dtype=num_mean.dtype,
        ).clamp(0.0, 1.0)
        return _masked_feature_sum_mean((num_mean - target) ** 2, mask)

    def _cat_reconstruction_loss(
        self,
        cat_logits: Tensor,
        target: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor:
        if self.n_cat_features == 0:
            return cat_logits.new_zeros(())
        target = _validate_matrix(target, "cat", self.n_cat_features).to(
            device=cat_logits.device,
            dtype=torch.long,
        )
        mask = _validate_matrix(mask, "loss_cat_mask", self.n_cat_features).to(
            device=cat_logits.device,
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        self._validate_cat_range(target, mask)

        per_feature = torch.empty(
            (cat_logits.shape[0], self.n_cat_features),
            device=cat_logits.device,
            dtype=cat_logits.dtype,
        )
        offset = 0
        for feature_index, size in enumerate(self.category_sizes):
            logits = cat_logits[:, offset : offset + size]
            safe_target = target[:, feature_index].clamp(min=0, max=size - 1)
            per_feature[:, feature_index] = F.cross_entropy(
                logits,
                safe_target,
                reduction="none",
            )
            offset += size
        return _masked_feature_sum_mean(per_feature, mask)

    def _validate_cat_range(self, values: Tensor, mask: Tensor) -> None:
        if torch.any(values < -1):
            raise ValueError("Categorical values must be -1 or non-negative class ids.")
        if self.n_cat_features == 0:
            return
        if mask.shape != values.shape:
            raise ValueError(
                f"Categorical mask shape must match values: {tuple(mask.shape)} != "
                f"{tuple(values.shape)}."
            )
        valid = mask.to(dtype=torch.bool)
        if not valid.any():
            return
        sizes = self.category_sizes_tensor.to(device=values.device).view(1, -1)
        invalid = valid & ((values < 0) | (values >= sizes))
        if torch.any(invalid):
            raise ValueError("Categorical values contain valid ids outside class ranges.")


def _make_mlp(
    *,
    input_dim: int,
    hidden_layers: Sequence[int],
    output_dim: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = int(input_dim)
    for hidden_dim in hidden_layers:
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError("Hidden layer dimensions must be positive.")
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, int(output_dim)))
    return nn.Sequential(*layers)


def _make_token_mlp(
    *,
    input_dim: int,
    hidden_layers: Sequence[int],
    output_dim: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = int(input_dim)
    for hidden_dim in hidden_layers:
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError("Token hidden layer dimensions must be positive.")
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        current_dim = hidden_dim
    layers.extend([nn.Linear(current_dim, int(output_dim)), nn.ReLU()])
    return nn.Sequential(*layers)


def _masked_feature_sum_mean(per_feature: Tensor, mask: Tensor) -> Tensor:
    if per_feature.shape != mask.shape:
        raise ValueError(
            f"Mask shape must match loss shape: {tuple(mask.shape)} != "
            f"{tuple(per_feature.shape)}."
        )
    per_sample = (per_feature * mask).sum(dim=1)
    return per_sample.mean()


def _masked_feature_count(
    mask: Tensor | None,
    expected_features: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> Tensor:
    if expected_features == 0:
        return torch.zeros((), device=device, dtype=dtype)
    return (
        _validate_matrix(mask, name, expected_features)
        .to(device=device, dtype=dtype)
        .clamp(0.0, 1.0)
        .sum()
    )


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1.0),
        torch.zeros_like(numerator),
    )


def _standard_normal_kl(mu: Tensor, logvar: Tensor) -> Tensor:
    per_sample = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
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


def _empty_tokens(batch_size: int, token_dim: int, device: torch.device) -> Tensor:
    return torch.empty((batch_size, 0, token_dim), device=device, dtype=torch.float32)


def _empty_mask(batch_size: int, device: torch.device) -> Tensor:
    return torch.empty((batch_size, 0), device=device, dtype=torch.float32)


def metrics_without_outputs(losses: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return scalar metrics from a loss payload."""
    keys = (
        "loss",
        "loss_reconstruction",
        "loss_num",
        "loss_cat",
        "loss_kl",
        "loss_per_observed_feature",
        "loss_reconstruction_per_observed_feature",
        "loss_num_per_observed_feature",
        "loss_cat_per_observed_feature",
        "loss_kl_per_observed_feature",
    )
    return {key: losses[key] for key in keys}
