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
    """Tokenize source and target tabular values for a batch-first transformer.

    Token order is ``source_num | target_num | source_cat | target_cat``. The
    output has shape ``(batch, n_tokens, d_model)``. Categorical embeddings share
    one padded table with shape ``(n_cat_features, max_n_classes + 1, d_model)``;
    each feature uses its cardinality as the missing-class index.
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

        if self.n_num_features > 0:
            self.numerical_value_projection = nn.Linear(1, self.d_model)
            self.numerical_feature_embedding = nn.Embedding(
                self.n_num_features,
                self.d_model,
            )
        else:
            self.numerical_value_projection = None
            self.numerical_feature_embedding = None

        if self.n_cat_features > 0:
            self.categorical_embedding = nn.Parameter(
                torch.empty(
                    self.n_cat_features,
                    self.categorical_table_size,
                    self.d_model,
                )
            )
        else:
            self.register_parameter("categorical_embedding", None)

        self.role_embedding = nn.Embedding(2, self.d_model)
        self.kind_embedding = nn.Embedding(2, self.d_model)
        self.mask_embedding = nn.Embedding(2, self.d_model)

        role_ids = (
            [0] * self.source_n_num_features
            + [1] * self.target_n_num_features
            + [0] * len(self.source_category_sizes)
            + [1] * len(self.target_category_sizes)
        )
        kind_ids = (
            [0] * self.source_n_num_features
            + [0] * self.target_n_num_features
            + [1] * len(self.source_category_sizes)
            + [1] * len(self.target_category_sizes)
        )
        self.register_buffer("token_role_ids", torch.tensor(role_ids, dtype=torch.long))
        self.register_buffer("token_kind_ids", torch.tensor(kind_ids, dtype=torch.long))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if (
            self.numerical_value_projection is not None
            and self.numerical_feature_embedding is not None
        ):
            self.numerical_value_projection.reset_parameters()
            nn.init.normal_(self.numerical_feature_embedding.weight, std=0.02)
        if self.categorical_embedding is not None:
            bound = 1 / self.d_model**0.5
            nn.init.uniform_(self.categorical_embedding, -bound, bound)
        nn.init.normal_(self.role_embedding.weight, std=0.02)
        nn.init.normal_(self.kind_embedding.weight, std=0.02)
        nn.init.normal_(self.mask_embedding.weight, std=0.02)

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
    ) -> Tensor:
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

        num_values, num_mask = self._concat_numerical(
            source_num,
            target_num,
            source_num_mask,
            target_num_mask,
            batch_size,
            device,
        )
        cat_values, cat_mask = self._concat_categorical(
            source_cat,
            target_cat,
            source_cat_mask,
            target_cat_mask,
            batch_size,
            device,
        )

        if self.n_num_features == 0:
            num_tokens = torch.empty(
                (batch_size, 0, self.d_model),
                device=device,
                dtype=torch.float32,
            )
            num_mask_values = torch.empty((batch_size, 0), device=device, dtype=torch.long)
        else:
            valid_num = num_mask.to(dtype=torch.float32).clamp(0.0, 1.0)
            num_tokens = self.numerical_value_projection(
                num_values.to(dtype=torch.float32).unsqueeze(2)
            )
            num_tokens = num_tokens * valid_num.unsqueeze(2)
            feature_ids = torch.arange(self.n_num_features, device=device)
            num_tokens = num_tokens + self.numerical_feature_embedding(
                feature_ids,
            ).unsqueeze(0)
            num_mask_values = num_mask.to(dtype=torch.long)

        if self.n_cat_features == 0:
            cat_tokens = torch.empty(
                (batch_size, 0, self.d_model),
                device=device,
                dtype=torch.float32,
            )
            cat_mask_values = torch.empty((batch_size, 0), device=device, dtype=torch.long)
        else:
            cat_values = cat_values.long()
            if torch.any(cat_values < -1):
                raise ValueError("Categorical values must be -1 or non-negative class ids.")
            missing_index = self.category_sizes_tensor.view(1, -1)
            safe_cat = torch.where(cat_values >= 0, cat_values, missing_index)
            valid_cat = cat_values >= 0
            allowed = safe_cat < self.category_sizes_tensor.view(1, -1)
            if torch.any(valid_cat & ~allowed):
                raise ValueError("Categorical values contain ids outside class ranges.")
            embedding_table = self.categorical_embedding.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
                -1,
            )
            gather_index = safe_cat.unsqueeze(2).unsqueeze(3).expand(
                -1,
                -1,
                1,
                self.d_model,
            )
            cat_tokens = embedding_table.gather(2, gather_index).squeeze(2)
            cat_mask_values = cat_mask.to(dtype=torch.long)

        n_source_cat = len(self.source_category_sizes)
        source_num_tokens = num_tokens[:, : self.source_n_num_features]
        target_num_tokens = num_tokens[:, self.source_n_num_features :]
        source_num_mask_values = num_mask_values[:, : self.source_n_num_features]
        target_num_mask_values = num_mask_values[:, self.source_n_num_features :]
        source_cat_tokens = cat_tokens[:, :n_source_cat]
        target_cat_tokens = cat_tokens[:, n_source_cat:]
        source_cat_mask_values = cat_mask_values[:, :n_source_cat]
        target_cat_mask_values = cat_mask_values[:, n_source_cat:]

        tokens = torch.cat(
            [source_num_tokens, target_num_tokens, source_cat_tokens, target_cat_tokens],
            dim=1,
        )
        mask_values = torch.cat(
            [
                source_num_mask_values,
                target_num_mask_values,
                source_cat_mask_values,
                target_cat_mask_values,
            ],
            dim=1,
        ).clamp(0, 1)
        tokens = tokens + self.role_embedding(self.token_role_ids).unsqueeze(0)
        tokens = tokens + self.kind_embedding(self.token_kind_ids).unsqueeze(0)
        tokens = tokens + self.mask_embedding(mask_values)
        return tokens

    def _concat_numerical(
        self,
        source_num: Tensor | None,
        target_num: Tensor | None,
        source_num_mask: Tensor | None,
        target_num_mask: Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        values = []
        masks = []
        if self.source_n_num_features > 0:
            values.append(
                _validate_optional_matrix(
                    source_num,
                    "source_num",
                    self.source_n_num_features,
                )
            )
            masks.append(
                _validate_optional_matrix(
                    source_num_mask,
                    "source_num_mask",
                    self.source_n_num_features,
                )
            )
        if self.target_n_num_features > 0:
            values.append(
                _validate_optional_matrix(
                    target_num,
                    "target_num",
                    self.target_n_num_features,
                )
            )
            masks.append(
                _validate_optional_matrix(
                    target_num_mask,
                    "target_num_mask",
                    self.target_n_num_features,
                )
            )
        if not values:
            empty = torch.empty((batch_size, 0), device=device)
            return empty, empty
        return torch.cat(values, dim=1), torch.cat(masks, dim=1)

    def _concat_categorical(
        self,
        source_cat: Tensor | None,
        target_cat: Tensor | None,
        source_cat_mask: Tensor | None,
        target_cat_mask: Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        values = []
        masks = []
        if self.source_category_sizes:
            values.append(
                _validate_optional_matrix(
                    source_cat,
                    "source_cat",
                    len(self.source_category_sizes),
                )
            )
            masks.append(
                _validate_optional_matrix(
                    source_cat_mask,
                    "source_cat_mask",
                    len(self.source_category_sizes),
                )
            )
        if self.target_category_sizes:
            values.append(
                _validate_optional_matrix(
                    target_cat,
                    "target_cat",
                    len(self.target_category_sizes),
                )
            )
            masks.append(
                _validate_optional_matrix(
                    target_cat_mask,
                    "target_cat_mask",
                    len(self.target_category_sizes),
                )
            )
        if not values:
            empty = torch.empty((batch_size, 0), device=device)
            return empty, empty
        return torch.cat(values, dim=1), torch.cat(masks, dim=1)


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
