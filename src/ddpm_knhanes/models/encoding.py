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

        self.numerical_embeddings = nn.ModuleList(
            nn.Linear(2, self.d_model) for _ in range(self.n_num_features)
        )
        self.categorical_encoders = nn.ModuleList(
            OneHotFeatureEncoder(size) for size in self.category_sizes
        )
        self.categorical_embeddings = nn.ModuleList(
            nn.Linear(size + 1, self.d_model) for size in self.category_sizes
        )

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

        tokens = []
        for index, embedding in enumerate(self.numerical_embeddings):
            feature_input = torch.stack(
                [num_features[:, index], num_mask[:, index]],
                dim=1,
            )
            tokens.append(embedding(feature_input).unsqueeze(1))
        return torch.cat(tokens, dim=1)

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

        tokens = []
        for index, (encoder, embedding) in enumerate(
            zip(self.categorical_encoders, self.categorical_embeddings)
        ):
            one_hot = encoder(cat_features[:, index])
            feature_input = torch.cat(
                [one_hot, cat_mask[:, index].unsqueeze(1)],
                dim=1,
            )
            tokens.append(embedding(feature_input).unsqueeze(1))
        return torch.cat(tokens, dim=1)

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
