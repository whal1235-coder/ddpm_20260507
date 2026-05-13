"""Encoding modules for mixed numerical and categorical tabular values."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class OneHotFeatureEncoder(nn.Module):
    """One-hot encode one categorical feature.

    Input values must be integer class ids in ``0..num_classes-1``. By
    convention, class ``0`` may represent a missing categorical value.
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
        if torch.any(values < 0):
            raise ValueError("Categorical values must be non-negative class ids.")
        if torch.any(values >= self.num_classes):
            raise ValueError(
                f"Categorical values must be smaller than {self.num_classes}."
            )

        encoded = F.one_hot(
            values,
            num_classes=self.num_classes,
        ).to(dtype=torch.float32)
        return encoded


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
            cat_value_tokens = self.cat_value_embedding[
                feature_ids.unsqueeze(0),
                cat_values,
            ]
            cat_tokens = feature_tokens.unsqueeze(0) + cat_value_tokens
            token_groups.append(cat_tokens)
            mask_groups.append(cat_mask_values)

        tokens = torch.cat(token_groups, dim=1)
        masks = torch.cat(mask_groups, dim=1)
        encoded_tokens = self.token_network(tokens)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks

    def _validate_cat_range(self, values: Tensor) -> None:
        if torch.any(values < 0):
            raise ValueError("Categorical values must be non-negative class ids.")
        if self.n_cat_features == 0:
            return
        sizes = self.category_sizes_tensor.to(device=values.device).unsqueeze(0)
        if torch.any(values >= sizes.expand_as(values)):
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


class EDDICatFeatureOnlySourceEncoder(nn.Module):
    """Current EDDI encoder without categorical value embeddings.

    Numerical tokens stay identical to ``EDDISourceEncoder``:
    ``x_d * e_d + mask_d * b_d``.

    Categorical tokens carry only feature identity:
    ``feature_embedding_d``. The categorical class id is still range-checked,
    but it does not select or add a class-specific embedding.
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
        _validate_eddi_init(
            role=role,
            n_num_features=n_num_features,
            category_sizes=category_sizes,
            embedding_dim=embedding_dim,
            output_dim=output_dim,
            aggregation=aggregation,
        )
        self.role = role.strip()
        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        self.n_cat_features = len(self.category_sizes)
        self.embedding_dim = int(embedding_dim)
        self._output_dim = int(output_dim)
        self.aggregation = aggregation.lower()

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

        if self.n_cat_features > 0:
            self.cat_feature_embedding = nn.Embedding(
                self.n_cat_features,
                self.embedding_dim,
            )
            self.register_buffer(
                "category_sizes_tensor",
                torch.tensor(self.category_sizes, dtype=torch.long),
            )
        else:
            self.cat_feature_embedding = None
            self.register_buffer(
                "category_sizes_tensor",
                torch.empty((0,), dtype=torch.long),
            )

        self.token_network = _make_token_network(
            input_dim=self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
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
        return _aggregate_tokens(encoded_tokens, masks, self.aggregation)

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        _infer_batch_size(num_features, cat_features, num_mask, cat_mask)
        device = _infer_device(num_features, cat_features, num_mask, cat_mask)
        token_groups = []
        mask_groups = []

        if self.n_num_features > 0:
            num_values = _validate_role_matrix(
                values=num_features,
                role=self.role,
                name="num_features",
                expected_features=self.n_num_features,
            ).to(device=device, dtype=torch.float32)
            num_mask_values = _validate_role_matrix(
                values=num_mask,
                role=self.role,
                name="num_mask",
                expected_features=self.n_num_features,
            ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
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
            cat_values = _validate_role_matrix(
                values=cat_features,
                role=self.role,
                name="cat_features",
                expected_features=self.n_cat_features,
            ).to(device=device, dtype=torch.long)
            cat_mask_values = _validate_role_matrix(
                values=cat_mask,
                role=self.role,
                name="cat_mask",
                expected_features=self.n_cat_features,
            ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            _validate_cat_range(cat_values, self.category_sizes_tensor)
            feature_ids = torch.arange(self.n_cat_features, device=device)
            feature_tokens = self.cat_feature_embedding(feature_ids)
            cat_tokens = feature_tokens.unsqueeze(0).expand(
                cat_values.shape[0],
                -1,
                -1,
            )
            token_groups.append(cat_tokens)
            mask_groups.append(cat_mask_values)

        tokens = torch.cat(token_groups, dim=1)
        masks = torch.cat(mask_groups, dim=1)
        encoded_tokens = self.token_network(tokens)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks


class EDDICatConcatSourceEncoder(nn.Module):
    """Current EDDI encoder with categorical feature/class halves concatenated.

    Numerical tokens stay identical to ``EDDISourceEncoder``:
    ``x_d * e_d + mask_d * b_d``.

    Categorical tokens keep the same total width as ``embedding_dim`` but split
    it into class-specific and feature-specific halves:
    ``[class_embedding_d, feature_embedding_d]``.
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
        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even for cat_concat variant.")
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
        if self.n_num_features + self.n_cat_features <= 0:
            raise ValueError("At least one numerical or categorical feature is required.")
        self.embedding_dim = int(embedding_dim)
        self.cat_half_dim = self.embedding_dim // 2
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
                self.cat_half_dim,
            )
            self.cat_value_embedding = nn.Parameter(
                torch.empty(
                    self.n_cat_features,
                    self.max_n_classes,
                    self.cat_half_dim,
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

        self.token_network = _make_token_network(
            input_dim=self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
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
        return _aggregate_tokens(encoded_tokens, masks, self.aggregation)

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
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
            class_tokens = self.cat_value_embedding[
                feature_ids.unsqueeze(0),
                cat_values,
            ]
            cat_tokens = torch.cat(
                [
                    class_tokens,
                    feature_tokens.unsqueeze(0).expand(cat_values.shape[0], -1, -1),
                ],
                dim=-1,
            )
            token_groups.append(cat_tokens)
            mask_groups.append(cat_mask_values)

        tokens = torch.cat(token_groups, dim=1)
        masks = torch.cat(mask_groups, dim=1)
        encoded_tokens = self.token_network(tokens)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks

    def _validate_cat_range(self, values: Tensor) -> None:
        if torch.any(values < 0):
            raise ValueError("Categorical values must be non-negative class ids.")
        if self.n_cat_features == 0:
            return
        sizes = self.category_sizes_tensor.to(device=values.device).unsqueeze(0)
        if torch.any(values >= sizes.expand_as(values)):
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


class EDDIConcatSourceEncoder(nn.Module):
    """EDDI-style encoder that concatenates feature and value components.

    This keeps the original conditional VAE categorical encoder path, but
    replaces numerical additive token composition with concatenation:

    - numerical: ``[x_d * e_d, mask_d * b_d]``
    - categorical: ``feature_embedding_d + class_embedding_d``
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
        if self.n_num_features + self.n_cat_features <= 0:
            raise ValueError("At least one numerical or categorical feature is required.")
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

        self.num_token_network = _make_token_network(
            input_dim=2 * self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
        self.cat_token_network = _make_token_network(
            input_dim=self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
        self.token_network = self.num_token_network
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
        return _aggregate_tokens(encoded_tokens, masks, self.aggregation)

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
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
            num_tokens = torch.cat(
                [
                    num_values.unsqueeze(-1) * feature_tokens.unsqueeze(0),
                    num_mask_values.unsqueeze(-1) * feature_bias.unsqueeze(0),
                ],
                dim=-1,
            )
            token_groups.append(self.num_token_network(num_tokens))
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
            cat_value_tokens = self.cat_value_embedding[
                feature_ids.unsqueeze(0),
                cat_values,
            ]
            cat_base_tokens = feature_tokens.unsqueeze(0) + cat_value_tokens
            token_groups.append(self.cat_token_network(cat_base_tokens))
            mask_groups.append(cat_mask_values)

        encoded_tokens = torch.cat(token_groups, dim=1)
        masks = torch.cat(mask_groups, dim=1)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks

    def _validate_cat_range(self, values: Tensor) -> None:
        if torch.any(values < 0):
            raise ValueError("Categorical values must be non-negative class ids.")
        if self.n_cat_features == 0:
            return
        sizes = self.category_sizes_tensor.to(device=values.device).unsqueeze(0)
        if torch.any(values >= sizes.expand_as(values)):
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


class EDDIAddConcatSourceEncoder(nn.Module):
    """EDDI-style encoder that keeps additive and concatenated components.

    With ``embedding_dim=128``, token inputs have width ``2 * embedding_dim``:

    - numerical: ``[x_d * e_d + mask_d * b_d, mask_d * b_d]``
    - categorical: ``feature_embedding_d + class_embedding_d``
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
        if self.n_num_features + self.n_cat_features <= 0:
            raise ValueError("At least one numerical or categorical feature is required.")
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

        self.num_token_network = _make_token_network(
            input_dim=2 * self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
        self.cat_token_network = _make_token_network(
            input_dim=self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
        self.token_network = self.num_token_network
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
        return _aggregate_tokens(encoded_tokens, masks, self.aggregation)

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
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
            value_component = num_values.unsqueeze(-1) * feature_tokens.unsqueeze(0)
            bias_component = (
                num_mask_values.unsqueeze(-1) * feature_bias.unsqueeze(0)
            )
            num_tokens = torch.cat(
                [
                    value_component + bias_component,
                    bias_component,
                ],
                dim=-1,
            )
            token_groups.append(self.num_token_network(num_tokens))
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
            feature_component = feature_tokens.unsqueeze(0).expand(
                cat_values.shape[0],
                -1,
                -1,
            )
            value_component = self.cat_value_embedding[
                feature_ids.unsqueeze(0),
                cat_values,
            ]
            cat_base_tokens = feature_component + value_component
            token_groups.append(self.cat_token_network(cat_base_tokens))
            mask_groups.append(cat_mask_values)

        encoded_tokens = torch.cat(token_groups, dim=1)
        masks = torch.cat(mask_groups, dim=1)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks

    def _validate_cat_range(self, values: Tensor) -> None:
        if torch.any(values < 0):
            raise ValueError("Categorical values must be non-negative class ids.")
        if self.n_cat_features == 0:
            return
        sizes = self.category_sizes_tensor.to(device=values.device).unsqueeze(0)
        if torch.any(values >= sizes.expand_as(values)):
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


class EDDIPaperSourceEncoder(nn.Module):
    """EDDI PNP encoder following the paper's ``s_d = e_d * x_d`` form.

    Categorical features are expanded into one-hot scalar variables first. When
    a categorical feature is observed, every class indicator is treated as an
    observed scalar variable; when it is missing, all of its class indicators are
    masked out.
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
        _validate_eddi_init(
            role=role,
            n_num_features=n_num_features,
            category_sizes=category_sizes,
            embedding_dim=embedding_dim,
            output_dim=output_dim,
            aggregation=aggregation,
        )
        self.role = role.strip()
        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        self.n_cat_features = len(self.category_sizes)
        self.embedding_dim = int(embedding_dim)
        self._output_dim = int(output_dim)
        self.aggregation = aggregation.lower()
        self.n_scalar_features = self.n_num_features + sum(self.category_sizes)
        self.feature_embedding = nn.Embedding(
            self.n_scalar_features,
            self.embedding_dim,
        )
        self.token_network = _make_token_network(
            input_dim=self.embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=False,
        )
        self.register_buffer(
            "category_sizes_tensor",
            torch.tensor(self.category_sizes, dtype=torch.long),
        )
        self.reset_parameters()

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def reset_parameters(self) -> None:
        nn.init.normal_(self.feature_embedding.weight, std=0.02)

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
        return _aggregate_tokens(encoded_tokens, masks, self.aggregation)

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        values, masks = _flatten_scalar_features(
            role=self.role,
            n_num_features=self.n_num_features,
            category_sizes=self.category_sizes,
            category_sizes_tensor=self.category_sizes_tensor,
            num_features=num_features,
            cat_features=cat_features,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )
        feature_ids = torch.arange(self.n_scalar_features, device=values.device)
        feature_embeddings = self.feature_embedding(feature_ids)
        token_inputs = values.unsqueeze(-1) * feature_embeddings.unsqueeze(0)
        encoded_tokens = self.token_network(token_inputs)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks


class EDDIGitHubSourceEncoder(nn.Module):
    """EDDI PNP encoder matching the reference GitHub tokenization.

    The original TensorFlow implementation builds each scalar variable token as
    ``[x_d, x_d * F_d, b_d]`` with ``F_d`` an ID vector and ``b_d`` a scalar
    feature bias, then applies a shared linear map to ``K`` dimensions before
    sum aggregation.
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
        _validate_eddi_init(
            role=role,
            n_num_features=n_num_features,
            category_sizes=category_sizes,
            embedding_dim=embedding_dim,
            output_dim=output_dim,
            aggregation=aggregation,
        )
        self.role = role.strip()
        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        self.n_cat_features = len(self.category_sizes)
        self.embedding_dim = int(embedding_dim)
        self._output_dim = int(output_dim)
        self.aggregation = aggregation.lower()
        self.n_scalar_features = self.n_num_features + sum(self.category_sizes)
        self.feature_embedding = nn.Embedding(
            self.n_scalar_features,
            self.embedding_dim,
        )
        self.feature_bias = nn.Parameter(torch.empty(self.n_scalar_features, 1))
        self.token_network = _make_token_network(
            input_dim=self.embedding_dim + 2,
            hidden_layers=hidden_layers,
            output_dim=self._output_dim,
            final_activation=True,
        )
        self.register_buffer(
            "category_sizes_tensor",
            torch.tensor(self.category_sizes, dtype=torch.long),
        )
        self.reset_parameters()

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def reset_parameters(self) -> None:
        nn.init.normal_(self.feature_embedding.weight, std=0.02)
        nn.init.normal_(self.feature_bias, std=0.02)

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
        pooled = _aggregate_tokens(encoded_tokens, masks, self.aggregation)
        return F.relu(pooled)

    def encode_tokens(
        self,
        *,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        values, masks = _flatten_scalar_features(
            role=self.role,
            n_num_features=self.n_num_features,
            category_sizes=self.category_sizes,
            category_sizes_tensor=self.category_sizes_tensor,
            num_features=num_features,
            cat_features=cat_features,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )
        feature_ids = torch.arange(self.n_scalar_features, device=values.device)
        feature_embeddings = self.feature_embedding(feature_ids)
        feature_bias = self.feature_bias[feature_ids]
        values_expanded = values.unsqueeze(-1)
        token_inputs = torch.cat(
            [
                values_expanded,
                values_expanded * feature_embeddings.unsqueeze(0),
                feature_bias.unsqueeze(0).expand(values.shape[0], -1, -1),
            ],
            dim=-1,
        )
        encoded_tokens = self.token_network(token_inputs)
        encoded_tokens = encoded_tokens * masks.unsqueeze(-1)
        return encoded_tokens, masks


EDDISourceEncoderVariant = Literal[
    "current",
    "cat_feature_only",
    "cat_concat",
    "concat",
    "add_concat",
    "paper",
    "github",
]


def make_eddi_source_encoder(
    *,
    role: str,
    n_num_features: int,
    category_sizes: Sequence[int],
    embedding_dim: int,
    hidden_layers: Sequence[int] = (),
    output_dim: int,
    aggregation: str = "sum",
    variant: str = "current",
) -> nn.Module:
    """Build an EDDI source encoder variant without changing existing defaults."""

    variant = _normalize_eddi_variant(variant)
    encoder_class: type[nn.Module]
    if variant == "paper":
        encoder_class = EDDIPaperSourceEncoder
    elif variant == "github":
        encoder_class = EDDIGitHubSourceEncoder
    elif variant == "cat_feature_only":
        encoder_class = EDDICatFeatureOnlySourceEncoder
    elif variant == "cat_concat":
        encoder_class = EDDICatConcatSourceEncoder
    elif variant == "concat":
        encoder_class = EDDIConcatSourceEncoder
    elif variant == "add_concat":
        encoder_class = EDDIAddConcatSourceEncoder
    else:
        encoder_class = EDDISourceEncoder
    return encoder_class(
        role=role,
        n_num_features=n_num_features,
        category_sizes=category_sizes,
        embedding_dim=embedding_dim,
        hidden_layers=hidden_layers,
        output_dim=output_dim,
        aggregation=aggregation,
    )


def _normalize_eddi_variant(value: str) -> EDDISourceEncoderVariant:
    normalized = str(value).strip().lower().replace("-", "_")
    aliases = {
        "current": "current",
        "default": "current",
        "original": "current",
        "eddi": "current",
        "set": "current",
        "cat_feature_only": "cat_feature_only",
        "categorical_feature_only": "cat_feature_only",
        "feature_only": "cat_feature_only",
        "cat_no_value": "cat_feature_only",
        "no_cat_value": "cat_feature_only",
        "eddi_cat_feature_only": "cat_feature_only",
        "eddi_no_cat_value": "cat_feature_only",
        "cat_concat": "cat_concat",
        "categorical_concat": "cat_concat",
        "eddi_cat_concat": "cat_concat",
        "eddi_categorical_concat": "cat_concat",
        "current_cat_concat": "cat_concat",
        "concat": "concat",
        "eddi_concat": "concat",
        "current_concat": "concat",
        "add_concat": "add_concat",
        "concat_add": "add_concat",
        "eddi_add_concat": "add_concat",
        "eddi_concat_add": "add_concat",
        "current_add_concat": "add_concat",
        "paper": "paper",
        "eddi_paper": "paper",
        "pnp_paper": "paper",
        "github": "github",
        "eddi_github": "github",
        "github_pnp": "github",
    }
    if normalized not in aliases:
        raise ValueError(
            "EDDI variant must be one of: current, cat_feature_only, "
            "cat_concat, concat, add_concat, paper, github."
        )
    return aliases[normalized]  # type: ignore[return-value]


def _make_token_network(
    *,
    input_dim: int,
    hidden_layers: Sequence[int],
    output_dim: int,
    final_activation: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = int(input_dim)
    for hidden_dim in hidden_layers:
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError("hidden_layers must contain positive dimensions.")
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, int(output_dim)))
    if final_activation:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _aggregate_tokens(
    encoded_tokens: Tensor,
    masks: Tensor,
    aggregation: str,
) -> Tensor:
    if aggregation == "sum":
        return encoded_tokens.sum(dim=1)
    if aggregation == "mean":
        denominator = masks.sum(dim=1, keepdim=True).clamp_min(1.0)
        return encoded_tokens.sum(dim=1) / denominator
    masked_tokens = encoded_tokens.masked_fill(masks.unsqueeze(-1) == 0, -torch.inf)
    pooled = masked_tokens.max(dim=1).values
    return torch.where(torch.isfinite(pooled), pooled, torch.zeros_like(pooled))


def _flatten_scalar_features(
    *,
    role: str,
    n_num_features: int,
    category_sizes: Sequence[int],
    category_sizes_tensor: Tensor,
    num_features: Tensor | None,
    cat_features: Tensor | None,
    num_mask: Tensor | None,
    cat_mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    if n_num_features == 0 and len(category_sizes) == 0:
        raise ValueError("At least one numerical or categorical feature is required.")

    _infer_batch_size(num_features, cat_features, num_mask, cat_mask)
    device = _infer_device(num_features, cat_features, num_mask, cat_mask)
    value_groups = []
    mask_groups = []

    if n_num_features > 0:
        num_values = _validate_role_matrix(
            values=num_features,
            role=role,
            name="num_features",
            expected_features=n_num_features,
        ).to(device=device, dtype=torch.float32)
        num_mask_values = _validate_role_matrix(
            values=num_mask,
            role=role,
            name="num_mask",
            expected_features=n_num_features,
        ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        value_groups.append(num_values)
        mask_groups.append(num_mask_values)

    if category_sizes:
        cat_values = _validate_role_matrix(
            values=cat_features,
            role=role,
            name="cat_features",
            expected_features=len(category_sizes),
        ).to(device=device, dtype=torch.long)
        cat_mask_values = _validate_role_matrix(
            values=cat_mask,
            role=role,
            name="cat_mask",
            expected_features=len(category_sizes),
        ).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        _validate_cat_range(cat_values, category_sizes_tensor)
        cat_one_hot_groups = [
            F.one_hot(cat_values[:, index], num_classes=int(size)).to(
                dtype=torch.float32
            )
            for index, size in enumerate(category_sizes)
        ]
        cat_mask_groups = [
            cat_mask_values[:, index : index + 1].expand(-1, int(size))
            for index, size in enumerate(category_sizes)
        ]
        value_groups.append(torch.cat(cat_one_hot_groups, dim=1))
        mask_groups.append(torch.cat(cat_mask_groups, dim=1))

    return torch.cat(value_groups, dim=1), torch.cat(mask_groups, dim=1)


def _validate_eddi_init(
    *,
    role: str,
    n_num_features: int,
    category_sizes: Sequence[int],
    embedding_dim: int,
    output_dim: int,
    aggregation: str,
) -> None:
    if not role.strip():
        raise ValueError("role must not be blank.")
    if n_num_features < 0:
        raise ValueError("n_num_features must not be negative.")
    if any(int(size) <= 0 for size in category_sizes):
        raise ValueError("All category sizes must be positive.")
    if n_num_features + len(category_sizes) <= 0:
        raise ValueError("At least one numerical or categorical feature is required.")
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive.")
    if output_dim <= 0:
        raise ValueError("output_dim must be positive.")
    if aggregation.lower() not in {"sum", "mean", "max"}:
        raise ValueError("aggregation must be one of: sum, mean, max.")


def _validate_cat_range(values: Tensor, category_sizes_tensor: Tensor) -> None:
    if torch.any(values < 0):
        raise ValueError("Categorical values must be non-negative class ids.")
    if values.shape[1] == 0:
        return
    sizes = category_sizes_tensor.to(device=values.device).unsqueeze(0)
    if torch.any(values >= sizes.expand_as(values)):
        raise ValueError("Categorical values exceed their feature cardinality.")


def _validate_role_matrix(
    *,
    values: Tensor | None,
    role: str,
    name: str,
    expected_features: int,
) -> Tensor:
    if values is None:
        raise ValueError(f"{role}.{name} must not be None when its features exist.")
    if values.ndim != 2:
        raise ValueError(f"{role}.{name} must have shape (batch, features).")
    if values.shape[1] != expected_features:
        raise ValueError(
            f"Expected {role}.{name} to have {expected_features} features, "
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
