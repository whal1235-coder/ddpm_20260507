"""Split preprocessed data and apply Gaussian quantile transformation."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from ddpm_knhanes.data.splits import make_train_validation_split_indices


CORE_PREPROCESSED_FILES = {
    "identifiers": "identifiers.parquet",
    "numerical_feature_flag": "numerical_feature_flag.parquet",
    "numerical_feature_value": "numerical_feature_value.parquet",
    "categorical_feature": "categorical_feature.parquet",
}
LOSS_MASK_FILES = {
    "numerical_loss_mask": "numerical_loss_mask.parquet",
    "categorical_loss_mask": "categorical_loss_mask.parquet",
}
PREPROCESSED_FILES = {
    **CORE_PREPROCESSED_FILES,
    **LOSS_MASK_FILES,
}
SPLIT_DIR_NAMES = {"train": "train", "validation": "valid", "test": "test"}


@dataclass(frozen=True)
class PreprocessedDataset:
    root: Path
    identifiers: pd.DataFrame
    numerical_feature_flag: pd.DataFrame
    numerical_feature_value: pd.DataFrame
    numerical_loss_mask: pd.DataFrame
    categorical_feature: pd.DataFrame
    categorical_loss_mask: pd.DataFrame
    info: dict[str, Any]

    @property
    def n_rows(self) -> int:
        return int(self.info["n_rows"])


def split_and_transform_preprocessed_dataset(
    *,
    preprocessed_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write ``splits/`` and ``gaussian_transformed/`` outputs."""
    preprocessed_dir = Path(preprocessed_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_preprocessed_dataset(preprocessed_dir)
    split_indices = make_train_validation_split_indices(
        n_rows=dataset.n_rows,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    split_frames = build_split_frames(dataset, split_indices)
    splits_dir = output_dir / "splits"
    gaussian_dir = output_dir / "gaussian_transformed"
    write_split_frames(split_frames, splits_dir)
    split_info = _build_split_info(
        dataset=dataset,
        split_indices=split_indices,
        output_dir=splits_dir,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
    )
    _write_json(splits_dir / "info.json", split_info)

    transformed_frames, transform_info, transformers = gaussian_quantile_transform_splits(
        split_frames=split_frames,
        preprocessed_info=dataset.info,
        seed=seed,
    )
    write_split_frames(transformed_frames, gaussian_dir)
    transformer_path = gaussian_dir / "gaussian_quantile_transformers.joblib"
    joblib.dump(transformers, transformer_path)
    gaussian_info = _build_gaussian_info(
        dataset=dataset,
        split_info=split_info,
        transform_info=transform_info,
        transformer_path=transformer_path,
        output_dir=gaussian_dir,
    )
    _write_json(gaussian_dir / "info.json", gaussian_info)
    return {
        "splits_info_path": str(splits_dir / "info.json"),
        "gaussian_info_path": str(gaussian_dir / "info.json"),
        "transformer_path": str(transformer_path),
        "split_sizes": split_info["split_sizes"],
        "transformed_numerical_features": list(transform_info["features"].keys()),
    }


def load_preprocessed_dataset(preprocessed_dir: str | Path) -> PreprocessedDataset:
    root = Path(preprocessed_dir)
    info_path = root / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Preprocessed info.json not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if "n_rows" not in info:
        raise ValueError(f"Preprocessed info.json is missing n_rows: {info_path}")
    n_rows = int(info["n_rows"])
    frames = {
        key: _read_preprocessed_frame(root / filename, n_rows=n_rows)
        for key, filename in CORE_PREPROCESSED_FILES.items()
    }
    frames["numerical_loss_mask"] = _read_or_build_numerical_loss_mask(
        root / LOSS_MASK_FILES["numerical_loss_mask"],
        numerical_feature_flag=frames["numerical_feature_flag"],
        info=info,
        n_rows=n_rows,
    )
    frames["categorical_loss_mask"] = _read_or_build_categorical_loss_mask(
        root / LOSS_MASK_FILES["categorical_loss_mask"],
        categorical_feature=frames["categorical_feature"],
        n_rows=n_rows,
    )
    _validate_preprocessed_frames(frames, n_rows=n_rows)
    return PreprocessedDataset(root=root, info=info, **frames)


def build_split_frames(
    dataset: PreprocessedDataset,
    split_indices: dict[str, Any],
) -> dict[str, dict[str, pd.DataFrame]]:
    split_frames: dict[str, dict[str, pd.DataFrame]] = {}
    frames = {
        "identifiers": dataset.identifiers,
        "numerical_feature_flag": dataset.numerical_feature_flag,
        "numerical_feature_value": dataset.numerical_feature_value,
        "numerical_loss_mask": dataset.numerical_loss_mask,
        "categorical_feature": dataset.categorical_feature,
        "categorical_loss_mask": dataset.categorical_loss_mask,
    }
    for split_name, indices in split_indices.items():
        output_name = SPLIT_DIR_NAMES[split_name]
        split_frames[output_name] = {
            key: _take_rows(frame, indices) for key, frame in frames.items()
        }
    return split_frames


def write_split_frames(
    split_frames: dict[str, dict[str, pd.DataFrame]],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frames in split_frames.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for key, frame in frames.items():
            frame.to_parquet(split_dir / PREPROCESSED_FILES[key], index=False)


def gaussian_quantile_transform_splits(
    *,
    split_frames: dict[str, dict[str, pd.DataFrame]],
    preprocessed_info: dict[str, Any],
    seed: int,
) -> tuple[
    dict[str, dict[str, pd.DataFrame]],
    dict[str, Any],
    dict[str, QuantileTransformer],
]:
    numerical_features = list(preprocessed_info.get("numerical_features", []))
    numerical_info = dict(preprocessed_info.get("numerical", {}))
    transformed = {
        split_name: {
            key: frame.copy()
            for key, frame in frames.items()
        }
        for split_name, frames in split_frames.items()
    }
    transformers: dict[str, QuantileTransformer] = {}
    feature_info: dict[str, dict[str, Any]] = {}
    if "train" not in split_frames:
        raise ValueError("Split frames must include train split.")

    for feature in numerical_features:
        if feature not in split_frames["train"]["numerical_feature_value"].columns:
            raise ValueError(f"Missing numerical feature value column: {feature}")
        if feature not in split_frames["train"]["numerical_feature_flag"].columns:
            raise ValueError(f"Missing numerical feature flag column: {feature}")
        valid_value_flag = int(numerical_info[feature]["valid_value_flag"])
        train_values = split_frames["train"]["numerical_feature_value"][feature]
        train_flags = split_frames["train"]["numerical_feature_flag"][feature]
        train_valid_mask = train_flags.eq(valid_value_flag)
        fit_values = train_values.loc[train_valid_mask].astype("float32")
        n_train_valid = int(len(fit_values))
        if n_train_valid == 0:
            for split_name in transformed:
                transformed[split_name]["numerical_feature_value"][feature] = 0.0
            feature_info[feature] = {
                "status": "no_train_valid_values",
                "valid_value_flag": valid_value_flag,
                "n_train_valid": 0,
            }
            continue

        transformer = QuantileTransformer(
            n_quantiles=min(1000, n_train_valid),
            output_distribution="normal",
            random_state=seed,
            subsample=None,
        )
        transformer.fit(fit_values.to_numpy().reshape(-1, 1))
        transformers[feature] = transformer

        for split_name, frames in transformed.items():
            values = split_frames[split_name]["numerical_feature_value"][feature]
            flags = split_frames[split_name]["numerical_feature_flag"][feature]
            valid_mask = flags.eq(valid_value_flag)
            output = pd.Series(0.0, index=values.index, dtype="float32")
            if valid_mask.any():
                output.loc[valid_mask] = transformer.transform(
                    values.loc[valid_mask].astype("float32").to_numpy().reshape(-1, 1)
                ).reshape(-1).astype("float32")
            frames["numerical_feature_value"][feature] = output

        feature_info[feature] = {
            "status": "ok",
            "valid_value_flag": valid_value_flag,
            "n_train_valid": n_train_valid,
            "n_quantiles": min(1000, n_train_valid),
        }

    transform_info = {
        "type": "gaussian_quantile",
        "fit_split": "train",
        "fit_rule": (
            "fit each numerical feature using train rows whose "
            "numerical_feature_flag equals that feature's valid_value_flag"
        ),
        "zero_imputation_rule": (
            "rows with missing or non-valid flags keep numerical_feature_value=0"
        ),
        "features": feature_info,
    }
    return transformed, transform_info, transformers


def _read_preprocessed_frame(path: Path, *, n_rows: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {path}")
    frame = pd.read_parquet(path)
    if frame.empty and len(frame.columns) == 0:
        return pd.DataFrame(index=range(n_rows))
    return frame


def _read_or_build_numerical_loss_mask(
    path: Path,
    *,
    numerical_feature_flag: pd.DataFrame,
    info: dict[str, Any],
    n_rows: int,
) -> pd.DataFrame:
    if path.exists():
        return _read_preprocessed_frame(path, n_rows=n_rows)
    if numerical_feature_flag.empty and len(numerical_feature_flag.columns) == 0:
        return pd.DataFrame(index=range(n_rows))

    numerical_info = dict(info.get("numerical", {}))
    columns = {}
    for feature in numerical_feature_flag.columns:
        if feature not in numerical_info:
            raise ValueError(
                "Cannot derive numerical_loss_mask because info.numerical is "
                f"missing feature metadata: {feature}"
            )
        valid_value_flag = int(numerical_info[feature]["valid_value_flag"])
        columns[feature] = numerical_feature_flag[feature].eq(valid_value_flag).astype("int64")
    return pd.DataFrame(columns).reset_index(drop=True)


def _read_or_build_categorical_loss_mask(
    path: Path,
    *,
    categorical_feature: pd.DataFrame,
    n_rows: int,
) -> pd.DataFrame:
    if path.exists():
        return _read_preprocessed_frame(path, n_rows=n_rows)
    if categorical_feature.empty and len(categorical_feature.columns) == 0:
        return pd.DataFrame(index=range(n_rows))
    return categorical_feature.ne(0).astype("int64").reset_index(drop=True)


def _validate_preprocessed_frames(
    frames: dict[str, pd.DataFrame],
    *,
    n_rows: int,
) -> None:
    for name, frame in frames.items():
        if len(frame) != n_rows:
            raise ValueError(
                f"Preprocessed frame row count does not match info n_rows: "
                f"{name} len={len(frame)} n_rows={n_rows}"
            )
    if list(frames["numerical_feature_flag"].columns) != list(
        frames["numerical_feature_value"].columns
    ):
        raise ValueError(
            "numerical_feature_flag and numerical_feature_value columns must match."
        )
    if list(frames["numerical_feature_flag"].columns) != list(
        frames["numerical_loss_mask"].columns
    ):
        raise ValueError(
            "numerical_feature_flag and numerical_loss_mask columns must match."
        )
    if list(frames["categorical_feature"].columns) != list(
        frames["categorical_loss_mask"].columns
    ):
        raise ValueError(
            "categorical_feature and categorical_loss_mask columns must match."
        )


def _take_rows(frame: pd.DataFrame, indices: Any) -> pd.DataFrame:
    return frame.iloc[indices].reset_index(drop=True)


def _build_split_info(
    *,
    dataset: PreprocessedDataset,
    split_indices: dict[str, Any],
    output_dir: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> dict[str, Any]:
    split_sizes = {
        SPLIT_DIR_NAMES[name]: int(len(indices))
        for name, indices in split_indices.items()
    }
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_preprocessed_dir": str(dataset.root),
        "source_preprocessed_info": dataset.info,
        "output_dir": str(output_dir),
        "seed": int(seed),
        "split_ratio": {
            "train": float(train_ratio),
            "valid": float(validation_ratio),
            "test": float(test_ratio),
        },
        "split_sizes": split_sizes,
        "row_order_policy": (
            "Within each split, identifiers, numerical_feature_flag, "
            "numerical_feature_value, numerical_loss_mask, categorical_feature, "
            "and categorical_loss_mask share the same row order."
        ),
        "files": _split_file_map(split_sizes),
    }


def _build_gaussian_info(
    *,
    dataset: PreprocessedDataset,
    split_info: dict[str, Any],
    transform_info: dict[str, Any],
    transformer_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_preprocessed_dir": str(dataset.root),
        "source_preprocessed_info": dataset.info,
        "source_split_info": split_info,
        "output_dir": str(output_dir),
        "transformer_path": str(transformer_path),
        "transform": {
            **transform_info,
            "transformer_path": str(transformer_path),
        },
        "split_sizes": split_info["split_sizes"],
        "row_order_policy": split_info["row_order_policy"],
        "files": _split_file_map(split_info["split_sizes"]),
    }


def _split_file_map(split_sizes: dict[str, int]) -> dict[str, dict[str, str]]:
    return {
        split_name: dict(PREPROCESSED_FILES)
        for split_name in split_sizes
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
