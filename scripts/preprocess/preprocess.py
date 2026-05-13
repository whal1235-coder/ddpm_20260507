"""Preprocess raw KNHANES variables into split dataset folders."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ddpm_knhanes.config import load_config
from ddpm_knhanes.data.prepare import (
    _gaussian_quantile_transform_numerical,
    _selected_features,
)
from ddpm_knhanes.data.splits import make_train_validation_split_indices
from ddpm_knhanes.preprocessing.pipeline import (
    load_raw_datasets,
    preprocess_variable_group,
)
from ddpm_knhanes.preprocessing.variables import (
    load_metadata,
    load_skip_years,
    load_variable_names,
    split_codes,
)


def main() -> None:
    args = _parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    settings = _parse_config(config, config_path.resolve().parent)

    metadata = load_metadata(settings["metadata_path"])
    skip_years = load_skip_years(settings["skip_years_path"])
    raw_data = load_raw_datasets(
        settings["datasets"],
        sas_encoding=settings["sas_encoding"],
    )

    for dataset_spec in settings["dataset_specs"]:
        variable_names = _load_dataset_variables(dataset_spec["variable_paths"])
        output_dir = settings["output_root"] / dataset_spec["name"]
        result = preprocess_dataset(
            name=dataset_spec["name"],
            variable_names=variable_names,
            variable_paths=dataset_spec["variable_paths"],
            metadata=metadata,
            raw_data=raw_data,
            skip_years=skip_years,
            output_dir=output_dir,
            seed=settings["seed"],
            train_ratio=settings["train_ratio"],
            validation_ratio=settings["validation_ratio"],
            test_ratio=settings["test_ratio"],
            gaussian_quantile=settings["gaussian_quantile"],
            overwrite=settings["overwrite"],
        )
        print(
            f"{dataset_spec['name']}: "
            f"rows={result['n_rows']} cols={result['n_columns']} "
            f"train={result['split_sizes']['train']} "
            f"valid={result['split_sizes']['validation']} "
            f"test={result['split_sizes'].get('test', 0)} "
            f"gqt={settings['gaussian_quantile']}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/preprocess/all_plain.yaml",
        help="Path to preprocessing config YAML.",
    )
    return parser.parse_args()


def preprocess_dataset(
    *,
    name: str,
    variable_names: list[str],
    variable_paths: list[Path],
    metadata: pd.DataFrame,
    raw_data: list[Any],
    skip_years: dict[str, set[int]],
    output_dir: Path,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    gaussian_quantile: bool,
    overwrite: bool,
) -> dict[str, Any]:
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    values, valid_value_mask = preprocess_variable_group(
        variable_group_name=name,
        variable_list=variable_names,
        metadata=metadata,
        raw_data=raw_data,
        output_dir=None,
        skip_years=skip_years,
    )
    split_indices = make_train_validation_split_indices(
        n_rows=len(values),
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    numerical_features = _selected_features(values, metadata, "numerical")
    categorical_features = _selected_features(values, metadata, "categorical")
    prepared_values = values.copy()
    transform_info: dict[str, Any] = {
        "enabled": bool(gaussian_quantile),
        "type": "none",
    }
    if gaussian_quantile:
        gqt_info = _gaussian_quantile_transform_numerical(
            prepared_values,
            valid_value_mask,
            numerical_features,
            split_indices["train"],
            seed,
        )
        transformer_path = output_dir / "gaussian_quantile_transformers.joblib"
        joblib.dump(gqt_info["transformers"], transformer_path)
        transform_info = {
            "enabled": True,
            "type": "gaussian_quantile",
            "fit": "train_valid_values_only",
            "transformer_path": str(transformer_path),
            "numerical_missing_value_after_transform": 0.0,
            "features": gqt_info["features"],
        }

    split_files: dict[str, dict[str, str]] = {}
    split_sizes: dict[str, int] = {}
    for split_name, indices in split_indices.items():
        split_alias = "valid" if split_name == "validation" else split_name
        split_values = prepared_values.iloc[indices].reset_index(drop=True)
        split_mask = valid_value_mask.iloc[indices].reset_index(drop=True)
        value_path = output_dir / f"{split_alias}.parquet"
        mask_path = output_dir / f"{split_alias}_valid_value_mask.parquet"
        split_values.to_parquet(value_path, index=False)
        split_mask.to_parquet(mask_path, index=False)
        split_files[split_name] = {
            "values": value_path.name,
            "valid_value_mask": mask_path.name,
        }
        split_sizes[split_name] = int(len(split_values))

    variables_path = output_dir / "variables.txt"
    variables_path.write_text(
        "\n".join(variable_names) + "\n",
        encoding="utf-8",
    )
    info = _build_info(
        name=name,
        values=values,
        valid_value_mask=valid_value_mask,
        metadata=metadata,
        variable_names=variable_names,
        variable_paths=variable_paths,
        raw_data=raw_data,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        split_sizes=split_sizes,
        split_files=split_files,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        transform_info=transform_info,
    )
    with (output_dir / "info.json").open("w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return info


def _build_info(
    *,
    name: str,
    values: pd.DataFrame,
    valid_value_mask: pd.DataFrame,
    metadata: pd.DataFrame,
    variable_names: list[str],
    variable_paths: list[Path],
    raw_data: list[Any],
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    split_sizes: dict[str, int],
    split_files: dict[str, dict[str, str]],
    numerical_features: list[str],
    categorical_features: list[str],
    transform_info: dict[str, Any],
) -> dict[str, Any]:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    categorical_cardinalities = {
        feature: len(split_codes(metadata_by_name.loc[feature, "classes"]))
        for feature in categorical_features
    }
    return {
        "name": name,
        "n_rows": int(len(values)),
        "n_columns": int(len(values.columns)),
        "mask_n_rows": int(len(valid_value_mask)),
        "mask_n_columns": int(len(valid_value_mask.columns)),
        "variables_path": "variables.txt",
        "source_variable_paths": [str(path) for path in variable_paths],
        "variables": variable_names,
        "datasets": [
            {"year": dataset.year, "path": str(dataset.path)}
            for dataset in raw_data
        ],
        "seed": int(seed),
        "train_ratio": float(train_ratio),
        "validation_ratio": float(validation_ratio),
        "test_ratio": float(test_ratio),
        "split_sizes": split_sizes,
        "files": split_files,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "category_sizes": [
            categorical_cardinalities[feature] for feature in categorical_features
        ],
        "categorical_cardinalities": categorical_cardinalities,
        "categorical_missing_value": -1,
        "numerical_missing_value": 0.0,
        "valid_value_mask_valid": 1,
        "valid_value_mask_missing": 0,
        "transform": transform_info,
    }


def _parse_config(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    datasets_config = config.get("datasets")
    variables_config = config.get("variables")
    split_config = config.get("split") or {}
    output_config = config.get("output") or {}
    transform_config = config.get("transform") or {}
    if not isinstance(datasets_config, dict):
        raise ValueError("Config must define datasets as a mapping.")
    if not isinstance(variables_config, dict):
        raise ValueError("Config must define variables as a mapping.")

    years = datasets_config.get("years")
    data_path_template = datasets_config.get("data_path_template")
    metadata_path = datasets_config.get("metadata_path")
    if not years or not data_path_template or not metadata_path:
        raise ValueError("datasets must define years, data_path_template, and metadata_path.")

    train_ratio = float(split_config.get("train_ratio", 0.9))
    validation_ratio = float(split_config.get("validation_ratio", 0.05))
    test_ratio = float(split_config.get("test_ratio", 0.05))

    return {
        "datasets": [
            {
                "year": int(year),
                "path": _resolve_path(
                    _format_template(data_path_template, year=int(year)),
                    base_dir,
                ),
            }
            for year in years
        ],
        "metadata_path": _resolve_path(metadata_path, base_dir),
        "skip_years_path": _resolve_optional_path(
            datasets_config.get("skip_years_path"),
            base_dir,
        ),
        "dataset_specs": _dataset_specs(variables_config, base_dir),
        "output_root": _resolve_path(
            output_config.get("root_dir", "datasets/preprocessed"),
            base_dir,
        ),
        "overwrite": bool(output_config.get("overwrite", True)),
        "seed": int(split_config.get("seed", 42)),
        "train_ratio": train_ratio,
        "validation_ratio": validation_ratio,
        "test_ratio": test_ratio,
        "gaussian_quantile": _gaussian_quantile_enabled(transform_config),
        "sas_encoding": config.get("sas_encoding"),
    }


def _dataset_specs(variables_config: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    variables_path_template = variables_config.get(
        "variables_path_template",
        "datasets/raw/{variable}_variables.txt",
    )
    explicit_datasets = variables_config.get("datasets")
    if explicit_datasets:
        specs = []
        for item in explicit_datasets:
            if not isinstance(item, dict):
                raise ValueError("variables.datasets entries must be mappings.")
            name = str(item["name"])
            paths = _variable_paths_for_item(item, variables_path_template, base_dir)
            specs.append({"name": name, "variable_paths": paths})
        return specs

    variable_groups = variables_config.get("variable_groups")
    if not variable_groups:
        raise ValueError("variables must define datasets or variable_groups.")
    return [
        {
            "name": str(group),
            "variable_paths": [
                _resolve_path(
                    _format_template(variables_path_template, variable=str(group)),
                    base_dir,
                )
            ],
        }
        for group in variable_groups
    ]


def _variable_paths_for_item(
    item: dict[str, Any],
    variables_path_template: str,
    base_dir: Path,
) -> list[Path]:
    if "variables_path" in item:
        return [_resolve_path(item["variables_path"], base_dir)]
    if "variables_paths" in item:
        return [_resolve_path(path, base_dir) for path in item["variables_paths"]]
    groups = item.get("groups") or item.get("variable_groups")
    if groups:
        return [
            _resolve_path(
                _format_template(variables_path_template, variable=str(group)),
                base_dir,
            )
            for group in groups
        ]
    raise ValueError(f"Dataset spec is missing variables_path(s) or groups: {item}")


def _load_dataset_variables(paths: list[Path]) -> list[str]:
    variables: list[str] = []
    seen = set()
    for path in paths:
        for variable in load_variable_names(path):
            if variable in seen:
                continue
            seen.add(variable)
            variables.append(variable)
    return variables


def _gaussian_quantile_enabled(transform_config: dict[str, Any]) -> bool:
    if "gaussian_quantile" in transform_config:
        return bool(transform_config["gaussian_quantile"])
    numerical = transform_config.get("numerical")
    return str(numerical).lower() == "gaussian_quantile"


def _resolve_path(path: str | Path | None, base_dir: Path) -> Path:
    if path is None:
        raise ValueError("Path must not be None.")
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    candidate = base_dir / resolved
    if candidate.exists():
        return candidate
    return Path.cwd() / resolved


def _resolve_optional_path(path: str | Path | None, base_dir: Path) -> Path | None:
    if not path:
        return None
    return _resolve_path(path, base_dir)


def _format_template(template: str | Path, **values: Any) -> str:
    year = values.get("year")
    if year is not None:
        values = {
            **values,
            "year_short": f"{int(year) % 100:02d}",
        }
    return str(template).format(**values)


if __name__ == "__main__":
    main()
