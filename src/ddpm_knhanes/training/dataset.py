"""Dataset loading for conditional tabular diffusion training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


SplitName = Literal["train", "valid", "test"]


class ConditionalTabularDataset(Dataset):
    """Torch dataset containing optional source condition arrays and target arrays."""

    def __init__(
        self,
        *,
        source_num: Tensor | None,
        source_cat: Tensor | None,
        source_num_mask: Tensor | None,
        source_cat_mask: Tensor | None,
        target_num: Tensor,
        target_cat: Tensor,
        target_num_mask: Tensor,
        target_cat_mask: Tensor,
    ) -> None:
        self.source_num = source_num
        self.source_cat = source_cat
        self.source_num_mask = source_num_mask
        self.source_cat_mask = source_cat_mask
        self.target_num = target_num
        self.target_cat = target_cat
        self.target_num_mask = target_num_mask
        self.target_cat_mask = target_cat_mask
        self._validate_lengths()

    def __len__(self) -> int:
        return int(self.target_num.shape[0])

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        item = {
            "target_num": self.target_num[index],
            "target_cat": self.target_cat[index],
            "target_num_mask": self.target_num_mask[index],
            "target_cat_mask": self.target_cat_mask[index],
        }
        if self.source_num is not None:
            item["source_num"] = self.source_num[index]
        if self.source_cat is not None:
            item["source_cat"] = self.source_cat[index]
        if self.source_num_mask is not None:
            item["source_num_mask"] = self.source_num_mask[index]
        if self.source_cat_mask is not None:
            item["source_cat_mask"] = self.source_cat_mask[index]
        return item

    def _validate_lengths(self) -> None:
        lengths = {
            "target_num": len(self.target_num),
            "target_cat": len(self.target_cat),
            "target_num_mask": len(self.target_num_mask),
            "target_cat_mask": len(self.target_cat_mask),
        }
        if self.source_num is not None:
            lengths["source_num"] = len(self.source_num)
        if self.source_cat is not None:
            lengths["source_cat"] = len(self.source_cat)
        if self.source_num_mask is not None:
            lengths["source_num_mask"] = len(self.source_num_mask)
        if self.source_cat_mask is not None:
            lengths["source_cat_mask"] = len(self.source_cat_mask)
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Dataset arrays have inconsistent row counts: {lengths}")


def create_conditional_dataloader(
    config: dict[str, Any],
    *,
    split: SplitName,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """Create a DataLoader from train_mlp.yaml-style config."""
    dataset = load_conditional_tabular_dataset(config, split=split)
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def load_conditional_tabular_dataset(
    config: dict[str, Any],
    *,
    split: SplitName,
) -> ConditionalTabularDataset:
    """Load all source/target arrays for one split."""
    data_config = config["data"]
    if "dataset_root" in data_config:
        return _load_preprocessed_tabular_dataset(data_config, split=split)

    suffix = "valid" if split == "valid" else split

    condition = data_config.get("condition")
    target = data_config["target"]
    source_num = source_cat = source_num_mask = source_cat_mask = None
    if condition is not None:
        source_dir = _role_processed_dir(data_config, condition)
        source_num = _load_array(source_dir / condition[f"num_{suffix}"], torch.float32)
        source_cat = _load_array(source_dir / condition[f"cat_{suffix}"], torch.long)
        source_num_mask = _load_array(
            source_dir / condition[f"num_mask_{suffix}"],
            torch.float32,
        )
        source_cat_mask = _load_array(
            source_dir / condition[f"cat_mask_{suffix}"],
            torch.float32,
        )

    target_dir = _role_processed_dir(data_config, target)
    target_num = _load_array(target_dir / target[f"num_{suffix}"], torch.float32)
    target_cat = _load_array(target_dir / target[f"cat_{suffix}"], torch.long)
    target_num_mask = _load_array(
        target_dir / target[f"num_mask_{suffix}"],
        torch.float32,
    )
    target_cat_mask = _load_array(
        target_dir / target[f"cat_mask_{suffix}"],
        torch.float32,
    )

    if bool(data_config.get("require_complete_target", True)):
        keep_rows = _complete_target_rows(target_num_mask, target_cat_mask)
        source_num = _filter_optional_rows(source_num, keep_rows)
        source_cat = _filter_optional_rows(source_cat, keep_rows)
        source_num_mask = _filter_optional_rows(source_num_mask, keep_rows)
        source_cat_mask = _filter_optional_rows(source_cat_mask, keep_rows)
        target_num = target_num[keep_rows]
        target_cat = target_cat[keep_rows]
        target_num_mask = target_num_mask[keep_rows]
        target_cat_mask = target_cat_mask[keep_rows]
    max_rows = data_config.get("max_rows_per_split")
    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows <= 0:
            raise ValueError("data.max_rows_per_split must be positive when set.")
        source_num = _slice_optional_rows(source_num, max_rows)
        source_cat = _slice_optional_rows(source_cat, max_rows)
        source_num_mask = _slice_optional_rows(source_num_mask, max_rows)
        source_cat_mask = _slice_optional_rows(source_cat_mask, max_rows)
        target_num = target_num[:max_rows]
        target_cat = target_cat[:max_rows]
        target_num_mask = target_num_mask[:max_rows]
        target_cat_mask = target_cat_mask[:max_rows]

    return ConditionalTabularDataset(
        source_num=source_num,
        source_cat=source_cat,
        source_num_mask=source_num_mask,
        source_cat_mask=source_cat_mask,
        target_num=target_num,
        target_cat=target_cat,
        target_num_mask=target_num_mask,
        target_cat_mask=target_cat_mask,
    )


def _load_preprocessed_tabular_dataset(
    data_config: dict[str, Any],
    *,
    split: SplitName,
) -> ConditionalTabularDataset:
    dataset_root = Path(str(data_config["dataset_root"]))
    suffix = "valid" if split == "valid" else split

    condition = data_config.get("condition")
    source_num = source_cat = source_num_mask = source_cat_mask = None
    if condition is not None:
        source = _load_preprocessed_role(
            dataset_root=dataset_root,
            dataset_names=list(condition.get("datasets", [])),
            split=suffix,
            min_observed_rate=_optional_float(condition.get("min_observed_rate")),
        )
        source_num = source["num"]
        source_cat = source["cat"]
        source_num_mask = source["num_mask"]
        source_cat_mask = source["cat_mask"]

    target = data_config["target"]
    target_loaded = _load_preprocessed_role(
        dataset_root=dataset_root,
        dataset_names=[str(target["dataset"])],
        split=suffix,
    )
    target_num = target_loaded["num"]
    target_cat = target_loaded["cat"]
    target_num_mask = target_loaded["num_mask"]
    target_cat_mask = target_loaded["cat_mask"]

    if bool(data_config.get("require_complete_target", True)):
        keep_rows = _complete_target_rows(target_num_mask, target_cat_mask)
        source_num = _filter_optional_rows(source_num, keep_rows)
        source_cat = _filter_optional_rows(source_cat, keep_rows)
        source_num_mask = _filter_optional_rows(source_num_mask, keep_rows)
        source_cat_mask = _filter_optional_rows(source_cat_mask, keep_rows)
        target_num = target_num[keep_rows]
        target_cat = target_cat[keep_rows]
        target_num_mask = target_num_mask[keep_rows]
        target_cat_mask = target_cat_mask[keep_rows]
    max_rows = data_config.get("max_rows_per_split")
    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows <= 0:
            raise ValueError("data.max_rows_per_split must be positive when set.")
        source_num = _slice_optional_rows(source_num, max_rows)
        source_cat = _slice_optional_rows(source_cat, max_rows)
        source_num_mask = _slice_optional_rows(source_num_mask, max_rows)
        source_cat_mask = _slice_optional_rows(source_cat_mask, max_rows)
        target_num = target_num[:max_rows]
        target_cat = target_cat[:max_rows]
        target_num_mask = target_num_mask[:max_rows]
        target_cat_mask = target_cat_mask[:max_rows]

    return ConditionalTabularDataset(
        source_num=source_num,
        source_cat=source_cat,
        source_num_mask=source_num_mask,
        source_cat_mask=source_cat_mask,
        target_num=target_num,
        target_cat=target_cat,
        target_num_mask=target_num_mask,
        target_cat_mask=target_cat_mask,
    )


def _load_preprocessed_role(
    *,
    dataset_root: Path,
    dataset_names: list[str],
    split: str,
    min_observed_rate: float | None = None,
) -> dict[str, Tensor]:
    if not dataset_names:
        raise ValueError("At least one preprocessed dataset name is required.")

    num_parts = []
    cat_parts = []
    num_mask_parts = []
    cat_mask_parts = []
    row_count: int | None = None
    for dataset_name in dataset_names:
        dataset_dir = dataset_root / dataset_name
        info = _read_info(dataset_dir)
        values = pd.read_parquet(dataset_dir / f"{split}.parquet")
        mask = pd.read_parquet(dataset_dir / f"{split}_valid_value_mask.parquet")
        if row_count is None:
            row_count = int(len(values))
        elif row_count != len(values):
            raise ValueError(
                f"Preprocessed datasets have inconsistent rows for split={split}: "
                f"{row_count} != {len(values)} ({dataset_name})"
            )

        numerical_features = list(info.get("numerical_features", []))
        categorical_features = list(info.get("categorical_features", []))
        if min_observed_rate is not None:
            kept = _filter_features_by_min_observed_rate(
                dataset_dir,
                numerical_features=numerical_features,
                categorical_features=categorical_features,
                min_observed_rate=min_observed_rate,
            )
            numerical_features = kept["numerical_features"]
            categorical_features = kept["categorical_features"]
        num_parts.append(_frame_to_tensor(values, numerical_features, torch.float32))
        cat_parts.append(_frame_to_tensor(values, categorical_features, torch.long))
        num_mask_parts.append(_frame_to_tensor(mask, numerical_features, torch.float32))
        cat_mask_parts.append(_frame_to_tensor(mask, categorical_features, torch.float32))

    return {
        "num": _cat_columns(num_parts, torch.float32),
        "cat": _cat_columns(cat_parts, torch.long),
        "num_mask": _cat_columns(num_mask_parts, torch.float32),
        "cat_mask": _cat_columns(cat_mask_parts, torch.float32),
    }


def _filter_features_by_min_observed_rate(
    dataset_dir: Path,
    *,
    numerical_features: list[str],
    categorical_features: list[str],
    min_observed_rate: float,
) -> dict[str, list[str]]:
    if min_observed_rate < 0 or min_observed_rate > 1:
        raise ValueError("min_observed_rate must be in [0, 1].")
    if min_observed_rate <= 0:
        return {
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
        }
    mask_path = dataset_dir / "train_valid_value_mask.parquet"
    if not mask_path.exists():
        raise FileNotFoundError(f"Train mask not found: {mask_path}")
    train_mask = pd.read_parquet(mask_path)

    def keep(features: list[str]) -> list[str]:
        missing = [feature for feature in features if feature not in train_mask.columns]
        if missing:
            raise ValueError(f"Train mask is missing columns: {missing}")
        return [
            feature
            for feature in features
            if float(train_mask[feature].astype(bool).mean()) >= min_observed_rate
        ]

    return {
        "numerical_features": keep(numerical_features),
        "categorical_features": keep(categorical_features),
    }


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _read_info(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found: {info_path}")
    import json

    return json.loads(info_path.read_text(encoding="utf-8"))


def _frame_to_tensor(
    frame: pd.DataFrame,
    columns: list[str],
    dtype: torch.dtype,
) -> Tensor:
    if not columns:
        return torch.empty((len(frame), 0), dtype=dtype)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Preprocessed split is missing columns: {missing}")
    array = frame[columns].to_numpy(copy=True)
    tensor = torch.from_numpy(array)
    return tensor.to(dtype=dtype)


def _cat_columns(parts: list[Tensor], dtype: torch.dtype) -> Tensor:
    if not parts:
        return torch.empty((0, 0), dtype=dtype)
    if len(parts) == 1:
        return parts[0].to(dtype=dtype)
    return torch.cat([part.to(dtype=dtype) for part in parts], dim=1)


def _load_array(path: Path, dtype: torch.dtype) -> Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Dataset array not found: {path}")
    array = np.load(path)
    tensor = torch.from_numpy(array)
    return tensor.to(dtype=dtype)


def _role_processed_dir(
    data_config: dict[str, Any],
    role_config: dict[str, Any],
) -> Path:
    return Path(str(role_config.get("processed_dir", data_config["processed_dir"])))


def _complete_target_rows(target_num_mask: Tensor, target_cat_mask: Tensor) -> Tensor:
    if target_num_mask.ndim != 2:
        raise ValueError("target_num_mask must have shape (rows, features).")
    if target_cat_mask.ndim != 2:
        raise ValueError("target_cat_mask must have shape (rows, features).")
    if len(target_num_mask) != len(target_cat_mask):
        raise ValueError(
            "target_num_mask and target_cat_mask have different row counts: "
            f"{len(target_num_mask)} != {len(target_cat_mask)}"
        )
    keep_num = target_num_mask.to(dtype=torch.bool).all(dim=1)
    keep_cat = target_cat_mask.to(dtype=torch.bool).all(dim=1)
    return keep_num & keep_cat


def _filter_optional_rows(tensor: Tensor | None, keep_rows: Tensor) -> Tensor | None:
    if tensor is None:
        return None
    return tensor[keep_rows]


def _slice_optional_rows(tensor: Tensor | None, max_rows: int) -> Tensor | None:
    if tensor is None:
        return None
    return tensor[:max_rows]
