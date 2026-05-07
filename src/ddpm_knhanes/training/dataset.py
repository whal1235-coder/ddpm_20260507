"""Dataset loading for conditional tabular diffusion training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


SplitName = Literal["train", "valid"]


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
    processed_dir = Path(data_config["processed_dir"])
    suffix = "valid" if split == "valid" else "train"

    condition = data_config.get("condition")
    target = data_config["target"]
    source_num = source_cat = source_num_mask = source_cat_mask = None
    if condition is not None:
        source_num = _load_array(processed_dir / condition[f"num_{suffix}"], torch.float32)
        source_cat = _load_array(processed_dir / condition[f"cat_{suffix}"], torch.long)
        source_num_mask = _load_array(
            processed_dir / condition[f"num_mask_{suffix}"],
            torch.float32,
        )
        source_cat_mask = _load_array(
            processed_dir / condition[f"cat_mask_{suffix}"],
            torch.float32,
        )

    return ConditionalTabularDataset(
        source_num=source_num,
        source_cat=source_cat,
        source_num_mask=source_num_mask,
        source_cat_mask=source_cat_mask,
        target_num=_load_array(processed_dir / target[f"num_{suffix}"], torch.float32),
        target_cat=_load_array(processed_dir / target[f"cat_{suffix}"], torch.long),
        target_num_mask=_load_array(
            processed_dir / target[f"num_mask_{suffix}"],
            torch.float32,
        ),
        target_cat_mask=_load_array(
            processed_dir / target[f"cat_mask_{suffix}"],
            torch.float32,
        ),
    )


def _load_array(path: Path, dtype: torch.dtype) -> Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Dataset array not found: {path}")
    array = np.load(path)
    tensor = torch.from_numpy(array)
    return tensor.to(dtype=dtype)
