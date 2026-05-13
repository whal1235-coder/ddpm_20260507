"""Split preprocessed data and apply Gaussian quantile transformation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ddpm_knhanes.config import load_config
from ddpm_knhanes.preprocessing.split_gqt import split_and_transform_preprocessed_dataset


def main() -> None:
    args = _parse_args()
    settings = _settings_from_args(args)
    result = split_and_transform_preprocessed_dataset(
        preprocessed_dir=settings["preprocessed_dir"],
        output_dir=settings["output_dir"],
        seed=settings["seed"],
        train_ratio=settings["train_ratio"],
        validation_ratio=settings["validation_ratio"],
        test_ratio=settings["test_ratio"],
        overwrite=settings["overwrite"],
    )
    print(
        f"saved splits: {result['splits_info_path']} "
        f"sizes={result['split_sizes']}"
    )
    print(f"saved gaussian transformed: {result['gaussian_info_path']}")
    print(f"saved transformers: {result['transformer_path']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--preprocessed-dir", default="datasets/preprocessed/anemia")
    parser.add_argument("--output-dir", default="datasets/inputs/anemia")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--valid-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _settings_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.config:
        config_path = Path(args.config)
        return _parse_config(load_config(config_path), config_path.resolve().parent)
    return {
        "preprocessed_dir": Path(args.preprocessed_dir),
        "output_dir": Path(args.output_dir),
        "seed": int(args.seed),
        "train_ratio": float(args.train_ratio),
        "validation_ratio": float(args.valid_ratio),
        "test_ratio": float(args.test_ratio),
        "overwrite": bool(args.overwrite),
    }


def _parse_config(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    input_config = config.get("input") or {}
    output_config = config.get("output") or {}
    split_config = config.get("split") or {}
    if not isinstance(input_config, dict):
        raise ValueError("Config input must be a mapping.")
    if not isinstance(output_config, dict):
        raise ValueError("Config output must be a mapping.")
    if not isinstance(split_config, dict):
        raise ValueError("Config split must be a mapping.")

    preprocessed_dir = input_config.get("preprocessed_dir")
    output_dir = output_config.get("root_dir") or output_config.get("output_dir")
    if not preprocessed_dir or not output_dir:
        raise ValueError("Config must define input.preprocessed_dir and output.root_dir.")
    return {
        "preprocessed_dir": _resolve_path(preprocessed_dir, base_dir),
        "output_dir": _resolve_path(output_dir, base_dir),
        "seed": int(split_config.get("seed", 42)),
        "train_ratio": float(split_config.get("train_ratio", 0.9)),
        "validation_ratio": float(split_config.get("validation_ratio", 0.05)),
        "test_ratio": float(split_config.get("test_ratio", 0.05)),
        "overwrite": bool(output_config.get("overwrite", True)),
    }


def _resolve_path(path: str | Path, base_dir: Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    candidate = base_dir / resolved
    if candidate.exists():
        return candidate
    return Path.cwd() / resolved


if __name__ == "__main__":
    main()
