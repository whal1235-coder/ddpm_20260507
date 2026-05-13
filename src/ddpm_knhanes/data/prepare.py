"""Dataset preparation entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from ddpm_knhanes.data.splits import make_train_validation_split_indices


def prepare_variable_group_dataset(
    variable_group_name: str,
    values: pd.DataFrame,
    valid_value_mask: pd.DataFrame,
    metadata: pd.DataFrame,
    output_dir: str | Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float = 0.0,
) -> dict[str, pd.DataFrame]:
    """Shuffle, split, transform numerical columns, and save model-ready data."""
    if values.shape != valid_value_mask.shape:
        raise ValueError(
            f"Values and mask must have the same shape: "
            f"{values.shape} != {valid_value_mask.shape}"
        )
    if list(values.columns) != list(valid_value_mask.columns):
        raise ValueError("Values and mask must have identical columns.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    numerical_features = _selected_features(values, metadata, "numerical")
    categorical_features = _selected_features(values, metadata, "categorical")
    split_indices = make_train_validation_split_indices(
        n_rows=len(values),
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
        test_ratio=test_ratio,
    )

    transformed_values = values.copy()
    transform_info = _gaussian_quantile_transform_numerical(
        transformed_values,
        valid_value_mask,
        numerical_features,
        split_indices["train"],
        seed,
    )
    transformer_path = output_dir / f"{variable_group_name}_gaussian_quantile_transformers.joblib"
    joblib.dump(transform_info["transformers"], transformer_path)

    split_outputs: dict[str, pd.DataFrame] = {}
    for split_name, indices in split_indices.items():
        split_values = transformed_values.iloc[indices].reset_index(drop=True)
        split_mask = valid_value_mask.iloc[indices].reset_index(drop=True)
        split_values.to_parquet(
            output_dir / f"{variable_group_name}_{split_name}.parquet",
            index=False,
        )
        split_mask.to_parquet(
            output_dir / f"{variable_group_name}_{split_name}_valid_value_mask.parquet",
            index=False,
        )
        split_outputs[split_name] = split_values

    _write_prepare_info(
        output_dir / f"{variable_group_name}_prepare_info.json",
        variable_group_name,
        values,
        split_indices,
        numerical_features,
        categorical_features,
        transform_info["features"],
        transformer_path,
        seed,
        train_ratio,
        validation_ratio,
        test_ratio,
    )
    return split_outputs


def _selected_features(
    values: pd.DataFrame,
    metadata: pd.DataFrame,
    variable_type: str,
) -> list[str]:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    return [
        column
        for column in values.columns
        if column != "year"
        if column in metadata_by_name.index
        and str(metadata_by_name.loc[column, "type"]) == variable_type
    ]


def _gaussian_quantile_transform_numerical(
    values: pd.DataFrame,
    valid_value_mask: pd.DataFrame,
    numerical_features: list[str],
    train_indices: Any,
    seed: int,
) -> dict[str, Any]:
    feature_info: dict[str, dict[str, int | str]] = {}
    transformers: dict[str, QuantileTransformer] = {}
    for column in numerical_features:
        train_valid_mask = valid_value_mask.iloc[train_indices][column].astype(bool)
        train_values = values.iloc[train_indices].loc[train_valid_mask, column]
        n_train_valid = int(len(train_values))
        if n_train_valid == 0:
            values[column] = 0.0
            feature_info[column] = {"status": "no_train_valid_values", "n_train_valid": 0}
            continue

        n_quantiles = min(1000, n_train_valid)
        transformer = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            random_state=seed,
            subsample=None,
        )
        transformer.fit(train_values.to_numpy().reshape(-1, 1))
        transformers[column] = transformer

        valid_mask = valid_value_mask[column].astype(bool)
        transformed = pd.Series(0.0, index=values.index, dtype="float32")
        transformed.loc[valid_mask] = transformer.transform(
            values.loc[valid_mask, column].to_numpy().reshape(-1, 1)
        ).reshape(-1).astype("float32")
        values[column] = transformed
        feature_info[column] = {
            "status": "ok",
            "n_train_valid": n_train_valid,
            "n_quantiles": n_quantiles,
        }
    return {"features": feature_info, "transformers": transformers}


def _write_prepare_info(
    path: Path,
    variable_group_name: str,
    values: pd.DataFrame,
    split_indices: dict[str, Any],
    numerical_features: list[str],
    categorical_features: list[str],
    transform_info: dict[str, dict[str, int | str]],
    transformer_path: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> None:
    info = {
        "variable_group_name": variable_group_name,
        "n_rows": int(len(values)),
        "n_columns": int(len(values.columns)),
        "seed": seed,
        "train_ratio": train_ratio,
        "validation_ratio": validation_ratio,
        "test_ratio": test_ratio,
        "train_size": int(len(split_indices["train"])),
        "validation_size": int(len(split_indices["validation"])),
        "test_size": int(len(split_indices.get("test", []))),
        "numerical_transform": "gaussian_quantile",
        "numerical_transform_fit": "train_valid_values_only",
        "numerical_transformer_path": str(transformer_path),
        "numerical_missing_value_after_transform": 0.0,
        "categorical_features": categorical_features,
        "numerical_features": numerical_features,
        "numerical_transform_info": transform_info,
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)
        file.write("\n")
