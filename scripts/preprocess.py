"""Run KNHANES preprocessing from a YAML config."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ddpm_knhanes.data.prepare import prepare_variable_group_dataset
from ddpm_knhanes.config import load_config
from ddpm_knhanes.preprocessing.pipeline import (
    load_raw_datasets,
    preprocess_variable_group,
)
from ddpm_knhanes.preprocessing.variables import (
    load_metadata,
    load_skip_years,
    load_variable_names,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/preprocess.yaml",
        help="Path to preprocessing config YAML.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    base_dir = config_path.resolve().parent
    settings = _parse_config(config, base_dir)

    metadata = load_metadata(settings["metadata_path"])
    skip_years = load_skip_years(settings["skip_years_path"])
    raw_data = load_raw_datasets(
        settings["datasets"],
        sas_encoding=settings["sas_encoding"],
    )

    for variable_group in settings["variable_groups"]:
        variable_list = load_variable_names(variable_group["path"])
        data, mask = preprocess_variable_group(
            variable_group_name=variable_group["name"],
            variable_list=variable_list,
            metadata=metadata,
            raw_data=raw_data,
            output_dir=settings["output_dir"],
            skip_years=skip_years,
        )
        prepared = prepare_variable_group_dataset(
            variable_group_name=variable_group["name"],
            values=data,
            valid_value_mask=mask,
            metadata=metadata,
            output_dir=settings["processed_dir"],
            seed=settings["split_seed"],
            train_ratio=settings["train_ratio"],
            validation_ratio=settings["validation_ratio"],
            test_ratio=settings["test_ratio"],
        )
        print(
            f"{variable_group['name']}: shape={data.shape}, "
            f"nulls={int(data.isna().sum().sum())}, "
            f"train={prepared['train'].shape}, "
            f"validation={prepared['validation'].shape}"
        )

    gather_source_target_datasets(
        processed_dir=settings["processed_dir"],
        roles=settings["roles"],
        metadata=metadata,
        seed=settings["split_seed"],
        train_ratio=settings["train_ratio"],
        validation_ratio=settings["validation_ratio"],
        test_ratio=settings["test_ratio"],
    )
    cleanup_variable_group_processed_files(
        processed_dir=settings["processed_dir"],
        group_names=[group["name"] for group in settings["variable_groups"]],
    )
    if settings["output_dir"] is not None and not settings["keep_intermediate"]:
        cleanup_intermediate_preprocessed_files(settings["output_dir"])


def _parse_config(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    datasets_config = config.get("datasets")
    variables_config = config.get("variables")
    output_config = config.get("output") or {}
    split_config = config.get("split") or {}
    transform_config = config.get("transform") or {}

    if not isinstance(datasets_config, dict):
        raise ValueError("Config must define datasets as a mapping.")
    if not isinstance(variables_config, dict):
        raise ValueError("Config must define variables as a mapping.")

    years = datasets_config.get("years")
    data_path_template = datasets_config.get("data_path_template")
    metadata_path = datasets_config.get("metadata_path")
    if not years or not data_path_template or not metadata_path:
        raise ValueError(
            "datasets must define years, data_path_template, and metadata_path."
        )

    variable_groups = variables_config.get("variable_groups")
    variables_path_template = variables_config.get("variables_path_template")
    roles = variables_config.get("roles")
    if not variable_groups or not variables_path_template:
        raise ValueError(
            "variables must define variable_groups and variables_path_template."
        )
    if not isinstance(roles, dict) or not roles:
        raise ValueError("variables.roles must define at least one role.")
    _validate_roles(roles, variable_groups)
    if transform_config.get("numerical", "gaussian_quantile") != "gaussian_quantile":
        raise ValueError("Only transform.numerical=gaussian_quantile is supported.")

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
        "variable_groups": [
            {
                "name": str(group),
                "path": _resolve_path(
                    _format_template(variables_path_template, variable=str(group)),
                    base_dir,
                ),
            }
            for group in variable_groups
        ],
        "roles": _normalize_roles(roles),
        "output_dir": _resolve_optional_path(
            output_config.get("output_dir"),
            base_dir,
        ),
        "processed_dir": _resolve_path(
            output_config.get("processed_dir", "datasets/processed"),
            base_dir,
        ),
        "keep_intermediate": bool(output_config.get("keep_intermediate", False)),
        "split_seed": int(split_config.get("seed", 42)),
        "train_ratio": float(split_config.get("train_ratio", 0.9)),
        "validation_ratio": float(split_config.get("validation_ratio", 0.1)),
        "test_ratio": float(split_config.get("test_ratio", 0.0)),
        "sas_encoding": config.get("sas_encoding"),
    }


def gather_source_target_datasets(
    processed_dir: Path,
    roles: dict[str, list[str]],
    metadata: pd.DataFrame,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> None:
    """Gather variable-group train/validation files into source/target files."""
    info = {
        "seed": seed,
        "train_ratio": train_ratio,
        "validation_ratio": validation_ratio,
        "test_ratio": test_ratio,
        "splits": {},
        "roles": {},
    }
    _remove_old_final_outputs(processed_dir)
    for role_name, group_names in roles.items():
        role_info = {
            "groups": group_names,
            "files": {
                "gaussian_quantile_transformers": (
                    f"{role_name}_gaussian_quantile_transformers.joblib"
                ),
            },
            "features": {},
            "numerical_features": [],
            "categorical_features": [],
            "category_sizes": [],
            "categorical_cardinalities": {},
        }
        split_names = ["train", "validation"]
        if test_ratio > 0:
            split_names.append("test")
        for split_name in split_names:
            values = _concat_group_split_files(
                processed_dir,
                group_names,
                split_name,
                mask=False,
            )
            mask = _concat_group_split_files(
                processed_dir,
                group_names,
                split_name,
                mask=True,
            )
            split_alias = "valid" if split_name == "validation" else split_name
            split_info = _write_role_split_arrays(
                processed_dir=processed_dir,
                role_name=role_name,
                split_name=split_alias,
                values=values,
                valid_value_mask=mask,
                metadata=metadata,
            )
            print(
                f"{role_name}_{split_alias}: "
                f"num={split_info['num_shape']}, cat={split_info['cat_shape']}"
            )
            info["splits"][split_name] = int(len(values))
            role_info["files"][split_alias] = split_info["files"]
            if split_name == "train":
                role_info.update(_build_role_feature_info(values, metadata))

        _gather_transformers(processed_dir, role_name, group_names)
        info["roles"][role_name] = role_info

    with (processed_dir / "info.json").open("w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _write_role_split_arrays(
    processed_dir: Path,
    role_name: str,
    split_name: str,
    values: pd.DataFrame,
    valid_value_mask: pd.DataFrame,
    metadata: pd.DataFrame,
) -> dict[str, Any]:
    feature_info = _build_role_feature_info(values, metadata)
    numerical_features = feature_info["numerical_features"]
    categorical_features = feature_info["categorical_features"]

    arrays = {
        "num": values[numerical_features].to_numpy(dtype=np.float32, copy=True),
        "cat": values[categorical_features].to_numpy(dtype=np.int64, copy=True),
        "num_mask": valid_value_mask[numerical_features].to_numpy(
            dtype=np.uint8,
            copy=True,
        ),
        "cat_mask": valid_value_mask[categorical_features].to_numpy(
            dtype=np.uint8,
            copy=True,
        ),
    }
    files = {name: f"{role_name}_{name}_{split_name}.npy" for name in arrays}
    for name, array in arrays.items():
        np.save(processed_dir / files[name], array)

    return {
        "files": files,
        "num_shape": list(arrays["num"].shape),
        "cat_shape": list(arrays["cat"].shape),
        "num_mask_shape": list(arrays["num_mask"].shape),
        "cat_mask_shape": list(arrays["cat_mask"].shape),
    }


def _build_role_feature_info(
    values: pd.DataFrame,
    metadata: pd.DataFrame,
) -> dict[str, Any]:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    features = {}
    numerical_features = []
    categorical_features = []
    categorical_cardinalities = {}

    for column in values.columns:
        _, raw_name = column.split("__", 1)
        if raw_name not in metadata_by_name.index:
            raise ValueError(f"Missing metadata for gathered column: {column}")

        row = metadata_by_name.loc[raw_name]
        variable_type = str(row["type"])
        features[column] = {"type": variable_type}
        if variable_type == "categorical":
            n_classes = len([part for part in str(row["classes"]).split(",") if part.strip()])
            features[column]["n_classes"] = n_classes
            categorical_features.append(column)
            categorical_cardinalities[column] = n_classes
        elif variable_type == "numerical":
            numerical_features.append(column)
        else:
            raise ValueError(f"Unsupported gathered variable type: {column}={variable_type}")

    return {
        "features": features,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "category_sizes": [
            categorical_cardinalities[column] for column in categorical_features
        ],
        "categorical_cardinalities": categorical_cardinalities,
    }


def _remove_old_final_outputs(processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    for pattern in [
        "source_*.parquet",
        "target_*.parquet",
        "source_*.npy",
        "target_*.npy",
    ]:
        for path in processed_dir.glob(pattern):
            path.unlink()


def cleanup_variable_group_processed_files(
    processed_dir: Path,
    group_names: list[str],
) -> None:
    """Remove intermediate group-level processed files after final gather."""
    for group_name in group_names:
        for split_name in ["train", "validation", "test"]:
            for suffix in ["", "_valid_value_mask"]:
                path = processed_dir / f"{group_name}_{split_name}{suffix}.parquet"
                if path.exists():
                    path.unlink()

        info_path = processed_dir / f"{group_name}_prepare_info.json"
        if info_path.exists():
            info_path.unlink()

        transformer_path = processed_dir / f"{group_name}_gaussian_quantile_transformers.joblib"
        if transformer_path.exists():
            transformer_path.unlink()

def cleanup_intermediate_preprocessed_files(output_dir: Path) -> None:
    """Remove group-level preprocessing outputs after final files are built."""
    output_dir = output_dir.resolve()
    cwd = Path.cwd().resolve()
    if cwd not in [output_dir, *output_dir.parents]:
        raise ValueError(f"Refusing to remove path outside workspace: {output_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)


def _gather_transformers(
    processed_dir: Path,
    role_name: str,
    group_names: list[str],
) -> None:
    transformers = {}
    for group_name in group_names:
        path = processed_dir / f"{group_name}_gaussian_quantile_transformers.joblib"
        group_transformers = joblib.load(path)
        for column, transformer in group_transformers.items():
            transformers[f"{group_name}__{column}"] = transformer

    joblib.dump(
        transformers,
        processed_dir / f"{role_name}_gaussian_quantile_transformers.joblib",
    )


def _concat_group_split_files(
    processed_dir: Path,
    group_names: list[str],
    split_name: str,
    mask: bool,
) -> pd.DataFrame:
    frames = []
    for group_name in group_names:
        suffix = "_valid_value_mask" if mask else ""
        path = processed_dir / f"{group_name}_{split_name}{suffix}.parquet"
        frame = pd.read_parquet(path)
        frame = frame.drop(columns=["year"], errors="ignore")
        frame = frame.add_prefix(f"{group_name}__")
        frames.append(frame)

    if not frames:
        raise ValueError("At least one group is required for gathering.")

    row_counts = {len(frame) for frame in frames}
    if len(row_counts) != 1:
        raise ValueError(f"Group split files have inconsistent row counts: {row_counts}")

    return pd.concat(frames, axis=1)


def _validate_roles(roles: dict[str, Any], variable_groups: list[Any]) -> None:
    known_groups = {str(group) for group in variable_groups}
    for role_name, groups in roles.items():
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"variables.roles.{role_name} must be a non-empty list.")

        unknown = [str(group) for group in groups if str(group) not in known_groups]
        if unknown:
            raise ValueError(f"Unknown groups in variables.roles.{role_name}: {unknown}")


def _normalize_roles(roles: dict[str, Any]) -> dict[str, list[str]]:
    return {
        str(role_name): [str(group) for group in groups]
        for role_name, groups in roles.items()
        if groups
    }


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
