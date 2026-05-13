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

    This follows the Partial VAE/EDDI idea: each observed feature becomes a token
    carrying feature identity and value information. Numerical features use a
    learned feature embedding multiplied by the value plus a feature-specific
    additive bias when observed. A shared network maps tokens into a common
    space, and a permutation-invariant pooling operation returns a fixed-size
    condition vector.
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


class EDDISourceTokenEncoder(EDDISourceEncoder):
    """Return EDDI source feature embeddings as per-feature tokens.

    This shares the MLP EDDI source encoder's feature/value tokenization and
    shared token network, but leaves pooling to the downstream attention module.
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
    ) -> None:
        super().__init__(
            role=role,
            n_num_features=n_num_features,
            category_sizes=category_sizes,
            embedding_dim=embedding_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
            aggregation="sum",
        )

    def forward(
        self,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        source_tokens, source_mask = self.encode_tokens(
            num_features=num_features,
            cat_features=cat_features,
            num_mask=num_mask,
            cat_mask=cat_mask,
        )
        return {
            "source_tokens": source_tokens,
            "source_mask": source_mask.to(dtype=torch.bool),
        }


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


class SourceTargetTabularTokenizer(nn.Module):
    """Tokenize source and target tabular values for a decoder-style transformer.

    Source tokens are ordered ``source_num | source_cat`` and target tokens are
    ordered ``target_num | target_cat``. Numerical features use explicit
    feature-wise value and identifier embeddings:

    ``token_i = value_i * value_embedding_i + valid_mask_i * identifier_i``.

    Categorical features use one padded embedding table with shape
    ``(n_cat_features, max_n_classes + 1, d_model)``. Each feature uses its own
    cardinality as the tokenizer-only missing-class index.
    """

    def __init__(
        self,
        *,
        source_n_num_features: int = 0,
        source_category_sizes: Sequence[int] = (),
        target_n_num_features: int,
        target_category_sizes: Sequence[int],
        d_model: int,
    ) -> None:
        super().__init__()
        if source_n_num_features < 0:
            raise ValueError("source_n_num_features must not be negative.")
        if target_n_num_features < 0:
            raise ValueError("target_n_num_features must not be negative.")
        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        self.source_n_num_features = int(source_n_num_features)
        self.target_n_num_features = int(target_n_num_features)
        self.source_category_sizes = [int(size) for size in source_category_sizes]
        self.target_category_sizes = [int(size) for size in target_category_sizes]
        self.source_n_cat_features = len(self.source_category_sizes)
        self.target_n_cat_features = len(self.target_category_sizes)
        self.category_sizes = self.source_category_sizes + self.target_category_sizes
        if any(size <= 0 for size in self.category_sizes):
            raise ValueError("All category sizes must be positive.")
        self.d_model = int(d_model)

        self.n_num_features = self.source_n_num_features + self.target_n_num_features
        self.n_cat_features = len(self.category_sizes)
        self.n_tokens = self.n_num_features + self.n_cat_features
        if self.n_tokens == 0:
            raise ValueError("At least one numerical or categorical feature is required.")

        self.register_buffer(
            "category_sizes_tensor",
            torch.tensor(self.category_sizes, dtype=torch.long),
        )
        self.max_n_classes = max(self.category_sizes, default=0)
        self.categorical_table_size = self.max_n_classes + 1 if self.n_cat_features else 0

        if self.n_num_features:
            self.numerical_value_embedding = nn.Parameter(
                torch.empty(self.n_num_features, self.d_model)
            )
            self.numerical_identifier_embedding = nn.Parameter(
                torch.empty(self.n_num_features, self.d_model)
            )
        else:
            self.register_parameter("numerical_value_embedding", None)
            self.register_parameter("numerical_identifier_embedding", None)

        if self.n_cat_features:
            self.categorical_embedding = nn.Parameter(
                torch.empty(
                    self.n_cat_features,
                    self.categorical_table_size,
                    self.d_model,
                )
            )
        else:
            self.register_parameter("categorical_embedding", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if (
            self.numerical_value_embedding is not None
            and self.numerical_identifier_embedding is not None
        ):
            nn.init.uniform_(self.numerical_value_embedding, -1.0, 1.0)
            nn.init.uniform_(self.numerical_identifier_embedding, -1.0, 1.0)
        if self.categorical_embedding is not None:
            bound = 1 / self.d_model**0.5
            nn.init.uniform_(self.categorical_embedding, -bound, bound)

    def forward(
        self,
        *,
        source_num: Tensor | None = None,
        source_cat: Tensor | None = None,
        source_num_mask: Tensor | None = None,
        source_cat_mask: Tensor | None = None,
        target_num: Tensor | None,
        target_cat: Tensor | None,
        target_num_mask: Tensor | None,
        target_cat_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        batch_size = _infer_batch_size(
            source_num,
            source_cat,
            source_num_mask,
            source_cat_mask,
            target_num,
            target_cat,
            target_num_mask,
            target_cat_mask,
        )
        device = _infer_device(
            source_num,
            source_cat,
            source_num_mask,
            source_cat_mask,
            target_num,
            target_cat,
            target_num_mask,
            target_cat_mask,
        )

        source_num_tokens, source_num_mask_values = self._tokenize_numerical(
            source_num,
            source_num_mask,
            name="source_num",
            mask_name="source_num_mask",
            n_features=self.source_n_num_features,
            feature_offset=0,
            batch_size=batch_size,
            device=device,
        )
        target_num_tokens, target_num_mask_values = self._tokenize_numerical(
            target_num,
            target_num_mask,
            name="target_num",
            mask_name="target_num_mask",
            n_features=self.target_n_num_features,
            feature_offset=self.source_n_num_features,
            batch_size=batch_size,
            device=device,
        )
        source_cat_tokens, source_cat_mask_values = self._tokenize_categorical(
            source_cat,
            source_cat_mask,
            name="source_cat",
            mask_name="source_cat_mask",
            n_features=self.source_n_cat_features,
            feature_offset=0,
            batch_size=batch_size,
            device=device,
        )
        target_cat_tokens, target_cat_mask_values = self._tokenize_categorical(
            target_cat,
            target_cat_mask,
            name="target_cat",
            mask_name="target_cat_mask",
            n_features=self.target_n_cat_features,
            feature_offset=self.source_n_cat_features,
            batch_size=batch_size,
            device=device,
        )

        source_tokens = torch.cat([source_num_tokens, source_cat_tokens], dim=1)
        target_tokens = torch.cat([target_num_tokens, target_cat_tokens], dim=1)
        source_mask = torch.cat(
            [source_num_mask_values, source_cat_mask_values],
            dim=1,
        ).clamp(0.0, 1.0)
        target_mask = torch.cat(
            [target_num_mask_values, target_cat_mask_values],
            dim=1,
        ).clamp(0.0, 1.0)
        return {
            "source_tokens": source_tokens,
            "source_mask": source_mask,
            "target_tokens": target_tokens,
            "target_mask": target_mask,
        }

    def _tokenize_numerical(
        self,
        values: Tensor | None,
        mask: Tensor | None,
        *,
        name: str,
        mask_name: str,
        n_features: int,
        feature_offset: int,
        batch_size: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if n_features == 0:
            return self._empty_tokens(batch_size, device), self._empty_mask(batch_size, device)
        if (
            self.numerical_value_embedding is None
            or self.numerical_identifier_embedding is None
        ):
            raise ValueError("Numerical embeddings are not initialized.")
        values = _validate_optional_matrix(values, name, n_features).to(
            device=device,
            dtype=self.numerical_value_embedding.dtype,
        )
        mask_values = _validate_optional_matrix(mask, mask_name, n_features).to(
            device=device,
            dtype=self.numerical_value_embedding.dtype,
        ).clamp(0.0, 1.0)
        feature_slice = slice(feature_offset, feature_offset + n_features)
        value_embedding = self.numerical_value_embedding[feature_slice].unsqueeze(0)
        identifier_embedding = self.numerical_identifier_embedding[
            feature_slice
        ].unsqueeze(0)
        tokens = values.unsqueeze(2) * value_embedding
        tokens = tokens + mask_values.unsqueeze(2) * identifier_embedding
        return tokens, mask_values

    def _tokenize_categorical(
        self,
        values: Tensor | None,
        mask: Tensor | None,
        *,
        name: str,
        mask_name: str,
        n_features: int,
        feature_offset: int,
        batch_size: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if n_features == 0:
            return self._empty_tokens(batch_size, device), self._empty_mask(batch_size, device)
        if self.categorical_embedding is None:
            raise ValueError("Categorical embeddings are not initialized.")
        values = _validate_optional_matrix(values, name, n_features).to(
            device=device,
            dtype=torch.long,
        )
        mask_values = _validate_optional_matrix(mask, mask_name, n_features).to(
            device=device,
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        category_sizes = self.category_sizes_tensor[
            feature_offset : feature_offset + n_features
        ].to(device=device)
        valid = mask_values.to(dtype=torch.bool)
        invalid_valid_values = valid & (
            (values < 0) | (values >= category_sizes.view(1, -1))
        )
        if torch.any(invalid_valid_values):
            raise ValueError(f"{name} contains valid categorical ids outside class ranges.")
        missing_index = category_sizes.view(1, -1)
        safe_values = torch.where(valid, values, missing_index)
        embedding_table = self.categorical_embedding[
            feature_offset : feature_offset + n_features
        ].unsqueeze(0).expand(batch_size, -1, -1, -1)
        gather_index = safe_values.unsqueeze(2).unsqueeze(3).expand(
            -1,
            -1,
            1,
            self.d_model,
        )
        tokens = embedding_table.gather(2, gather_index).squeeze(2)
        return tokens, mask_values

    def _empty_tokens(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.empty(
            (batch_size, 0, self.d_model),
            device=device,
            dtype=torch.float32,
        )

    @staticmethod
    def _empty_mask(batch_size: int, device: torch.device) -> Tensor:
        return torch.empty((batch_size, 0), device=device, dtype=torch.float32)


def _validate_optional_matrix(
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


class TabularTransformerEmbedding(nn.Module):
    """Embed one tabular role as feature-wise transformer tokens.

    Numerical tokens are produced from ``[value, valid_mask]`` for each feature.
    Categorical tokens are produced from ``[one_hot(value), valid_mask]`` for
    each feature. Categorical ``-1`` values are encoded as all-zero one-hot
    vectors before the mask is appended.
    """

    def __init__(
        self,
        role: str,
        n_num_features: int,
        category_sizes: Sequence[int],
        d_model: int,
    ) -> None:
        super().__init__()
        role = role.strip()
        if not role:
            raise ValueError("role must not be blank.")
        if n_num_features < 0:
            raise ValueError("n_num_features must not be negative.")
        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        self.role = role
        self.n_num_features = int(n_num_features)
        self.category_sizes = [int(size) for size in category_sizes]
        if any(size <= 0 for size in self.category_sizes):
            raise ValueError("All category sizes must be positive.")
        self.d_model = int(d_model)

        if self.n_num_features > 0:
            self.numerical_weight = nn.Parameter(
                torch.empty(self.n_num_features, self.d_model, 2)
            )
            self.numerical_bias = nn.Parameter(
                torch.empty(self.n_num_features, self.d_model)
            )
        else:
            self.register_parameter("numerical_weight", None)
            self.register_parameter("numerical_bias", None)

        self._cat_group_specs: tuple[tuple[str, int], ...] = ()
        self._register_categorical_groups()
        self.reset_parameters()

    @property
    def n_cat_features(self) -> int:
        return len(self.category_sizes)

    @property
    def n_tokens(self) -> int:
        return self.n_num_features + self.n_cat_features

    def forward(
        self,
        num_features: Tensor | None,
        cat_features: Tensor | None,
        num_mask: Tensor | None,
        cat_mask: Tensor | None,
    ) -> Tensor:
        if self.n_tokens == 0:
            raise ValueError("At least one numerical or categorical feature is required.")

        batch_size = _infer_batch_size(num_features, cat_features, num_mask, cat_mask)
        device = _infer_device(num_features, cat_features, num_mask, cat_mask)

        if self.n_num_features == 0:
            num_tokens = torch.empty(
                (batch_size, 0, self.d_model),
                device=device,
                dtype=torch.float32,
            )
        else:
            num_tokens = self._embed_numerical(num_features, num_mask)

        if self.n_cat_features == 0:
            cat_tokens = torch.empty(
                (batch_size, 0, self.d_model),
                device=device,
                dtype=torch.float32,
            )
        else:
            cat_tokens = self._embed_categorical(cat_features, cat_mask)

        return torch.cat([num_tokens, cat_tokens], dim=1)

    def reset_parameters(self) -> None:
        """Initialize batched per-feature linear projections like ``nn.Linear``."""
        if self.numerical_weight is not None and self.numerical_bias is not None:
            bound = 1 / 2**0.5
            nn.init.uniform_(self.numerical_weight, -bound, bound)
            nn.init.uniform_(self.numerical_bias, -bound, bound)

        for group_name, bucket_size in self._cat_group_specs:
            weight = getattr(self, f"{group_name}_weight")
            bias = getattr(self, f"{group_name}_bias")
            bound = 1 / (bucket_size + 1) ** 0.5
            nn.init.uniform_(weight, -bound, bound)
            nn.init.uniform_(bias, -bound, bound)

    def _register_categorical_groups(self) -> None:
        if self.n_cat_features == 0:
            return

        category_sizes = torch.tensor(self.category_sizes, dtype=torch.long)
        bucket_size = int(category_sizes.max())
        if bucket_size > 64:
            raise ValueError(
                "Transformer categorical embedding supports up to 64 classes per feature."
            )
        feature_indices = torch.arange(self.n_cat_features, dtype=torch.long)
        class_positions = torch.arange(bucket_size).unsqueeze(0)
        class_mask = class_positions < category_sizes.unsqueeze(1)
        group_name = "cat_group_all"
        self.register_buffer(f"{group_name}_feature_indices", feature_indices)
        self.register_buffer(f"{group_name}_class_mask", class_mask)
        self.register_parameter(
            f"{group_name}_weight",
            nn.Parameter(
                torch.empty(self.n_cat_features, self.d_model, bucket_size + 1)
            ),
        )
        self.register_parameter(
            f"{group_name}_bias",
            nn.Parameter(torch.empty(self.n_cat_features, self.d_model)),
        )
        self._cat_group_specs = ((group_name, bucket_size),)

    @staticmethod
    def _bucket_size(size: int) -> int:
        if size <= 4:
            return 4
        if size <= 8:
            return 8
        if size <= 16:
            return 16
        if size <= 32:
            return 32
        if size <= 64:
            return 64
        raise ValueError(
            "Transformer categorical embedding supports up to 64 classes per feature."
        )

    def _embed_numerical(
        self,
        num_features: Tensor | None,
        num_mask: Tensor | None,
    ) -> Tensor:
        num_features = self._validate_matrix(
            num_features,
            name="num_features",
            expected_features=self.n_num_features,
        ).to(dtype=torch.float32)
        num_mask = self._validate_matrix(
            num_mask,
            name="num_mask",
            expected_features=self.n_num_features,
        ).to(dtype=torch.float32)

        feature_input = torch.stack([num_features, num_mask], dim=2)
        return torch.einsum(
            "bnc,ndc->bnd",
            feature_input,
            self.numerical_weight,
        ) + self.numerical_bias.unsqueeze(0)

    def _embed_categorical(
        self,
        cat_features: Tensor | None,
        cat_mask: Tensor | None,
    ) -> Tensor:
        cat_features = self._validate_matrix(
            cat_features,
            name="cat_features",
            expected_features=self.n_cat_features,
        )
        cat_mask = self._validate_matrix(
            cat_mask,
            name="cat_mask",
            expected_features=self.n_cat_features,
        ).to(dtype=torch.float32)

        batch_size = int(cat_features.shape[0])
        tokens = torch.empty(
            (batch_size, self.n_cat_features, self.d_model),
            device=cat_features.device,
            dtype=torch.float32,
        )
        for group_name, bucket_size in self._cat_group_specs:
            feature_indices = getattr(self, f"{group_name}_feature_indices")
            class_mask = getattr(self, f"{group_name}_class_mask")
            weight = getattr(self, f"{group_name}_weight")
            bias = getattr(self, f"{group_name}_bias")

            values = cat_features.index_select(1, feature_indices).long()
            if torch.any(values < -1):
                raise ValueError("Categorical values must be -1 or non-negative class ids.")
            safe_values = values.clamp(min=0, max=bucket_size - 1)
            valid_values = values >= 0
            allowed = class_mask.unsqueeze(0).expand(batch_size, -1, -1).gather(
                2,
                safe_values.unsqueeze(2),
            ).squeeze(2)
            if torch.any(valid_values & ((values >= bucket_size) | ~allowed)):
                raise ValueError("Categorical values contain ids outside class ranges.")

            one_hot = F.one_hot(safe_values, num_classes=bucket_size).to(torch.float32)
            one_hot = one_hot * valid_values.unsqueeze(2).to(torch.float32)
            feature_mask = cat_mask.index_select(1, feature_indices).unsqueeze(2)
            feature_input = torch.cat([one_hot, feature_mask], dim=2)
            group_tokens = (
                torch.einsum("bgc,gdc->bgd", feature_input, weight)
                + bias.unsqueeze(0)
            )
            tokens[:, feature_indices] = group_tokens

        return tokens

    def _validate_matrix(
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
