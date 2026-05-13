"""Encoding modules for mixed numerical and categorical tabular values."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class OneHotFeatureEncoder(nn.Module):
    """One-hot encode one categorical feature while preserving missing values.

    Input values must be integer class ids in ``0..num_classes-1`` or ``-1`` for
    missing values. Missing values are encoded as an all-zero vector.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        self.num_classes = int(num_classes)

    @property
    def output_dim(self) -> int:
        return self.num_classes

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim == 2 and values.shape[1] == 1:
            values = values.squeeze(1)
        if values.ndim != 1:
            raise ValueError(
                "OneHotFeatureEncoder expects shape (batch,) or (batch, 1)."
            )

        values = values.long()
        if torch.any(values < -1):
            raise ValueError("Categorical values must be -1 or non-negative class ids.")
        if torch.any(values >= self.num_classes):
            raise ValueError(
                f"Categorical values must be smaller than {self.num_classes}."
            )

        valid_mask = values >= 0
        encoded = F.one_hot(
            values.clamp_min(0),
            num_classes=self.num_classes,
        ).to(dtype=torch.float32)
        return encoded * valid_mask.unsqueeze(1).to(dtype=encoded.dtype)


class TabularValueEncoder(nn.Module):
    """Encode one tabular role into ``num | cat_onehot | num_mask | cat_mask``."""

    def __init__(
        self,
        role: str,
        n_num_features: int,
        category_sizes: Sequence[int],
    ) -> None:
        super().__init__()
        role = role.strip()
        if not role:
            raise ValueError("role must not be blank.")
        if n_num_features < 0:
            raise ValueError("n_num_features must not be negative.")
        self.role = role
        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        if any(size <= 0 for size in self.category_sizes):
            raise ValueError("All category sizes must be positive.")
        self.categorical_encoders = nn.ModuleList(
            OneHotFeatureEncoder(size) for size in self.category_sizes
        )

    @property
    def n_cat_features(self) -> int:
        return len(self.category_sizes)

    @property
    def categorical_output_dim(self) -> int:
        return sum(self.category_sizes)

    @property
    def output_dim(self) -> int:
        return (
            self.n_num_features
            + self.categorical_output_dim
            + self.n_num_features
            + self.n_cat_features
        )

    def forward(
        self,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> Tensor:
        if self.n_num_features == 0 and self.n_cat_features == 0:
            raise ValueError("At least one numerical or categorical feature is required.")

        batch_size = _infer_batch_size(num_features, cat_features, num_mask, cat_mask)
        device = _infer_device(num_features, cat_features, num_mask, cat_mask)

        if self.n_num_features == 0:
            encoded_num = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
            encoded_num_mask = torch.empty(
                (batch_size, 0),
                device=device,
                dtype=torch.float32,
            )
        else:
            encoded_num = self._validate_role_matrix(
                num_features,
                name="num_features",
                expected_features=self.n_num_features,
            ).to(dtype=torch.float32)
            encoded_num_mask = self._validate_role_matrix(
                num_mask,
                name="num_mask",
                expected_features=self.n_num_features,
            ).to(dtype=torch.float32)

        if self.n_cat_features == 0:
            encoded_cat = torch.empty((batch_size, 0), device=device, dtype=torch.float32)
            encoded_cat_mask = torch.empty(
                (batch_size, 0),
                device=device,
                dtype=torch.float32,
            )
        else:
            encoded_cat = self._encode_categorical(cat_features)
            encoded_cat_mask = self._validate_role_matrix(
                cat_mask,
                name="cat_mask",
                expected_features=self.n_cat_features,
            ).to(dtype=torch.float32)

        return torch.cat(
            [encoded_num, encoded_cat, encoded_num_mask, encoded_cat_mask],
            dim=1,
        )

    def _encode_categorical(self, x_cat: Tensor | None) -> Tensor:
        x_cat = self._validate_role_matrix(
            x_cat,
            name="cat_features",
            expected_features=self.n_cat_features,
        )

        encoded_features = [
            encoder(x_cat[:, index])
            for index, encoder in enumerate(self.categorical_encoders)
        ]
        return torch.cat(encoded_features, dim=1)

    def _validate_role_matrix(
        self,
        values: Tensor | None,
        name: str,
        expected_features: int,
    ) -> Tensor:
        if values is None:
            raise ValueError(
                f"{self.role}.{name} must not be None when its features exist."
            )
        if values.ndim != 2:
            raise ValueError(f"{self.role}.{name} must have shape (batch, features).")
        if values.shape[1] != expected_features:
            raise ValueError(
                f"Expected {self.role}.{name} to have {expected_features} features, "
                f"got {values.shape[1]}."
            )
        return values


class EDDISourceEncoder(nn.Module):
    """Encode observed source features as a set of learnable feature tokens.

    Each observed feature becomes a token carrying feature identity and value
    information. Numerical features use a learned feature embedding multiplied
    by the value plus a feature-specific additive bias when observed. A shared
    network maps tokens into a common space, and a permutation-invariant pooling
    operation returns a fixed-size condition vector.
    """

    def __init__(
        self,
        *,
        role: str,
        n_num_features: int,
        category_sizes: Sequence[int],
        embedding_dim: int,
        hidden_layers: Sequence[int] = (),
        output_dim: int,
        aggregation: str = "sum",
    ) -> None:
        super().__init__()
        role = role.strip()
        if not role:
            raise ValueError("role must not be blank.")
        if n_num_features < 0:
            raise ValueError("n_num_features must not be negative.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")
        aggregation = aggregation.lower()
        if aggregation not in {"sum", "mean", "max"}:
            raise ValueError("aggregation must be one of: sum, mean, max.")

        self.role = role
        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        if any(size <= 0 for size in self.category_sizes):
            raise ValueError("All category sizes must be positive.")
        self.n_cat_features = len(self.category_sizes)
        self.embedding_dim = int(embedding_dim)
        self._output_dim = int(output_dim)
        self.aggregation = aggregation

        if self.n_num_features > 0:
            self.num_feature_embedding = nn.Embedding(
                self.n_num_features,
                self.embedding_dim,
            )
            self.num_feature_bias = nn.Parameter(
                torch.empty(self.n_num_features, self.embedding_dim)
            )
        else:
            self.num_feature_embedding = None
            self.register_parameter("num_feature_bias", None)

        self.max_n_classes = max(self.category_sizes, default=0)
        if self.n_cat_features > 0:
            self.cat_feature_embedding = nn.Embedding(
                self.n_cat_features,
                self.embedding_dim,
            )
            self.cat_value_embedding = nn.Parameter(
                torch.empty(
                    self.n_cat_features,
                    self.max_n_classes,
                    self.embedding_dim,
                )
            )
            self.register_buffer(
                "category_sizes_tensor",
                torch.tensor(self.category_sizes, dtype=torch.long),
            )
        else:
            self.cat_feature_embedding = None
            self.cat_value_embedding = None
            self.register_buffer(
                "category_sizes_tensor",
                torch.empty((0,), dtype=torch.long),
            )

        layers: list[nn.Module] = []
        in_dim = self.embedding_dim
        for hidden_dim in hidden_layers:
            hidden_dim = int(hidden_dim)
            if hidden_dim <= 0:
                raise ValueError("hidden_layers must contain positive dimensions.")
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU()])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, self._output_dim))
        self.token_network = nn.Sequential(*layers)
        self.reset_parameters()

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def n_tokens(self) -> int:
        return self.n_num_features + self.n_cat_features

    def reset_parameters(self) -> None:
        if self.num_feature_embedding is not None:
            nn.init.normal_(self.num_feature_embedding.weight, std=0.02)
        if self.num_feature_bias is not None:
            nn.init.normal_(self.num_feature_bias, std=0.02)
        if self.cat_feature_embedding is not None:
            nn.init.normal_(self.cat_feature_embedding.weight, std=0.02)
        if self.cat_value_embedding is not None:
            nn.init.normal_(self.cat_value_embedding, std=0.02)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        bias_key = prefix + "num_feature_bias"
        if self.num_feature_bias is not None and bias_key not in state_dict:
            state_dict[bias_key] = torch.zeros_like(self.num_feature_bias)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> Tensor:
        encoded_tokens, masks = self.encode_tokens(
            num_features=num_features,
            cat_features=cat_features,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )

        if self.aggregation == "sum":
            return encoded_tokens.sum(dim=1)
        if self.aggregation == "mean":
            denominator = masks.sum(dim=1, keepdim=True).clamp_min(1.0)
            return encoded_tokens.sum(dim=1) / denominator

        masked_tokens = encoded_tokens.masked_fill(masks.unsqueeze(-1) == 0, -torch.inf)
        pooled = masked_tokens.max(dim=1).values
        return torch.where(torch.isfinite(pooled), pooled, torch.zeros_like(pooled))

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if self.n_num_features == 0 and self.n_cat_features == 0:
            raise ValueError("At least one numerical or categorical feature is required.")

        _infer_batch_size(num_features, cat_features, num_mask, cat_mask)
        device = _infer_device(num_features, cat_features, num_mask, cat_mask)
        token_groups = []
        mask_groups = []

        if self.n_num_features > 0:
            num_values = self._validate_role_matrix(
                num_features,
                name="num_features",
                expected_features=self.n_num_features,
            ).to(dtype=torch.float32)
            num_mask_values = self._validate_role_matrix(
                num_mask,
                name="num_mask",
                expected_features=self.n_num_features,
            ).to(dtype=torch.float32).clamp(0.0, 1.0)
            feature_ids = torch.arange(self.n_num_features, device=device)
            feature_tokens = self.num_feature_embedding(feature_ids)
            feature_bias = self.num_feature_bias[feature_ids]
            num_tokens = num_values.unsqueeze(-1) * feature_tokens.unsqueeze(0)
            num_tokens = (
                num_tokens
                + num_mask_values.unsqueeze(-1) * feature_bias.unsqueeze(0)
            )
            token_groups.append(num_tokens)
            mask_groups.append(num_mask_values)

        if self.n_cat_features > 0:
            cat_values = self._validate_role_matrix(
                cat_features,
                name="cat_features",
                expected_features=self.n_cat_features,
            ).long()
            cat_mask_values = self._validate_role_matrix(
                cat_mask,
                name="cat_mask",
                expected_features=self.n_cat_features,
            ).to(dtype=torch.float32).clamp(0.0, 1.0)
            self._validate_cat_range(cat_values)
            feature_ids = torch.arange(self.n_cat_features, device=device)
            feature_tokens = self.cat_feature_embedding(feature_ids)
            safe_values = cat_values.clamp_min(0)
            cat_value_tokens = self.cat_value_embedding[
                feature_ids.unsqueeze(0),
                safe_values,
            ]
            cat_tokens = feature_tokens.unsqueeze(0) + cat_value_tokens
            valid_cat = (cat_values >= 0).to(dtype=torch.float32) * cat_mask_values
            token_groups.append(cat_tokens)
            mask_groups.append(valid_cat)

        tokens = torch.cat(token_groups, dim=1)
        masks = torch.cat(mask_groups, dim=1)
        encoded_tokens = self.token_network(tokens)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks

    def _validate_cat_range(self, values: Tensor) -> None:
        if torch.any(values < -1):
            raise ValueError("Categorical values must be -1 or non-negative class ids.")
        if self.n_cat_features == 0:
            return
        valid = values >= 0
        if not valid.any():
            return
        sizes = self.category_sizes_tensor.to(device=values.device).unsqueeze(0)
        if torch.any(values[valid] >= sizes.expand_as(values)[valid]):
            raise ValueError("Categorical values exceed their feature cardinality.")

    def _validate_role_matrix(
        self,
        values: Tensor | None,
        name: str,
        expected_features: int,
    ) -> Tensor:
        if values is None:
            raise ValueError(
                f"{self.role}.{name} must not be None when its features exist."
            )
        if values.ndim != 2:
            raise ValueError(f"{self.role}.{name} must have shape (batch, features).")
        if values.shape[1] != expected_features:
            raise ValueError(
                f"Expected {self.role}.{name} to have {expected_features} features, "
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
