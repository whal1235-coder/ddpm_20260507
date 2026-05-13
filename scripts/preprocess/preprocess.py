"""Preprocess harmonized data according to PREPROCESS.md."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ddpm_knhanes.config import load_config
from ddpm_knhanes.preprocessing.harmonized import preprocess_harmonized_dataset


def main() -> None:
    args = _parse_args()
    settings = _settings_from_args(args)
    for spec in settings["dataset_specs"]:
        output_dir = (
            settings["output_root"] / spec["name"]
            if spec["name"] is not None
            else settings["output_root"]
        )
        info = preprocess_harmonized_dataset(
            data_path=settings["data_path"],
            variable_list_paths=spec["variable_paths"],
            variable_dictionary_path=settings["variable_dictionary_path"],
            value_dictionary_path=settings["value_dictionary_path"],
            output_dir=output_dir,
            overwrite=settings["overwrite"],
        )
        label = spec["name"] if spec["name"] is not None else output_dir.name
        print(
            f"{label}: rows={info['n_rows']} "
            f"identifier={len(info['identifier_features'])} "
            f"numerical={len(info['numerical_features'])} "
            f"categorical={len(info['categorical_features'])} "
            f"output={output_dir}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=None,
        help="Path to preprocessing config YAML. Direct CLI paths are used if omitted.",
    )
    parser.add_argument(
        "--data-path",
        default="datasets/harmonized/knhanes/harmonized_data.parquet",
        help="Path to harmonized_data.parquet.",
    )
    parser.add_argument(
        "--variable-dictionary-path",
        default="datasets/harmonized/knhanes/variable_dictionary.csv",
    )
    parser.add_argument(
        "--value-dictionary-path",
        default="datasets/harmonized/knhanes/value_dictionary.csv",
    )
    parser.add_argument(
        "--variable-list-path",
        action="append",
        dest="variable_list_paths",
        help="Path to a variable list. May be passed multiple times.",
    )
    parser.add_argument("--output-dir", default="datasets/preprocessed/default")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _settings_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.config:
        config_path = Path(args.config)
        return _parse_config(load_config(config_path), config_path.resolve().parent)

    variable_paths = [Path(path) for path in (args.variable_list_paths or [])]
    if not variable_paths:
        raise ValueError("Pass --variable-list-path at least once, or use --config.")
    return {
        "data_path": Path(args.data_path),
        "variable_dictionary_path": Path(args.variable_dictionary_path),
        "value_dictionary_path": Path(args.value_dictionary_path),
        "output_root": Path(args.output_dir),
        "overwrite": bool(args.overwrite),
        "dataset_specs": [{"name": None, "variable_paths": variable_paths}],
    }


def _parse_config(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    input_config = config.get("input")
    variables_config = config.get("variables")
    output_config = config.get("output") or {}
    if not isinstance(input_config, dict):
        raise ValueError("Config must define input as a mapping.")
    if not isinstance(variables_config, dict):
        raise ValueError("Config must define variables as a mapping.")

    data_path = input_config.get("data_path") or input_config.get("harmonized_data_path")
    variable_dictionary_path = input_config.get("variable_dictionary_path")
    value_dictionary_path = input_config.get("value_dictionary_path")
    if not data_path or not variable_dictionary_path or not value_dictionary_path:
        raise ValueError(
            "input must define data_path, variable_dictionary_path, and "
            "value_dictionary_path."
        )

    return {
        "data_path": _resolve_path(data_path, base_dir),
        "variable_dictionary_path": _resolve_path(variable_dictionary_path, base_dir),
        "value_dictionary_path": _resolve_path(value_dictionary_path, base_dir),
        "output_root": _resolve_path(
            output_config.get("root_dir", "datasets/preprocessed"),
            base_dir,
        ),
        "overwrite": bool(output_config.get("overwrite", True)),
        "dataset_specs": _dataset_specs(variables_config, base_dir),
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

    if "variable_list_path" in variables_config:
        return [
            {
                "name": None,
                "variable_paths": [
                    _resolve_path(variables_config["variable_list_path"], base_dir)
                ],
            }
        ]
    if "variable_list_paths" in variables_config:
        return [
            {
                "name": None,
                "variable_paths": [
                    _resolve_path(path, base_dir)
                    for path in variables_config["variable_list_paths"]
                ],
            }
        ]

    variable_groups = variables_config.get("variable_groups")
    if not variable_groups:
        raise ValueError(
            "variables must define datasets, variable_list_path(s), or variable_groups."
        )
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
    if "variable_list_path" in item:
        return [_resolve_path(item["variable_list_path"], base_dir)]
    if "variable_list_paths" in item:
        return [_resolve_path(path, base_dir) for path in item["variable_list_paths"]]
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
    raise ValueError(f"Dataset spec is missing variable list path(s) or groups: {item}")


def _resolve_path(path: str | Path, base_dir: Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    candidate = base_dir / resolved
    if candidate.exists():
        return candidate
    return Path.cwd() / resolved


def _format_template(template: str | Path, **values: Any) -> str:
    return str(template).format(**values)


if __name__ == "__main__":
    main()
