"""Prepare CatBoost data for predicting disease-rule measurement indicators."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ddpm_knhanes.preprocessing.pipeline import load_raw_datasets
from ddpm_knhanes.preprocessing.variables import (
    load_metadata,
    load_skip_years,
    normalize_code,
    split_codes,
)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from scripts.preprocess.prepare_disease_catboost import (
    DEFAULT_YEARS,
    DEFAULT_SOURCE_GROUPS,
    _build_source_frame,
    _make_train_validation_test_split_indices,
)


INDICATOR_TARGETS = (
    "HE_glu",
    "HE_HbA1c",
    "HE_sbp",
    "HE_dbp",
    "HE_chol",
    "HE_TG",
    "HE_HDL_st2",
    "HE_ast",
    "HE_alt",
    "HE_hepaB",
    "HE_hepaC",
    "HE_crea",
    "HE_Upro",
    "HE_HB",
)
HELPER_COLUMNS = ("age", "sex")


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.metadata_path)
    skip_years = load_skip_years(args.skip_years_path)
    raw_data = load_raw_datasets(
        [
            {
                "year": year,
                "path": Path(args.data_path_template.format(
                    year=year,
                    year_short=str(year)[-2:],
                )),
            }
            for year in args.years
        ],
        sas_encoding=args.sas_encoding,
    )

    source, feature_info = _build_source_frame(
        raw_data=raw_data,
        metadata=metadata,
        skip_years=skip_years,
        source_groups=args.source_groups,
        variables_path_template=args.variables_path_template,
        allow_morbidity_features=args.allow_morbidity_features,
    )
    targets, target_info = _build_target_frame(raw_data, metadata, skip_years)
    helpers = _build_helper_frame(raw_data, metadata, skip_years)
    dataset = pd.concat([source, targets, helpers], axis=1)

    split_indices = _make_train_validation_test_split_indices(
        n_rows=len(dataset),
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    train = dataset.iloc[split_indices["train"]].reset_index(drop=True)
    valid = dataset.iloc[split_indices["validation"]].reset_index(drop=True)
    test = dataset.iloc[split_indices["test"]].reset_index(drop=True)

    train.to_parquet(output_dir / "train.parquet", index=False)
    valid.to_parquet(output_dir / "valid.parquet", index=False)
    test.to_parquet(output_dir / "test.parquet", index=False)

    info = {
        **feature_info,
        **target_info,
        "n_rows": int(len(dataset)),
        "train_size": int(len(train)),
        "valid_size": int(len(valid)),
        "test_size": int(len(test)),
        "seed": int(args.seed),
        "train_ratio": float(args.train_ratio),
        "validation_ratio": float(args.validation_ratio),
        "test_ratio": float(args.test_ratio),
        "helper_columns": [f"helper__{column}" for column in HELPER_COLUMNS],
    }
    with (output_dir / "feature_info.json").open("w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"saved train: {output_dir / 'train.parquet'} shape={train.shape}")
    print(f"saved valid: {output_dir / 'valid.parquet'} shape={valid.shape}")
    print(f"saved test: {output_dir / 'test.parquet'} shape={test.shape}")
    print(f"saved feature info: {output_dir / 'feature_info.json'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    parser.add_argument(
        "--data-path-template",
        default="datasets/raw/hn{year_short}_all.sas7bdat",
    )
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument(
        "--variables-path-template",
        default="datasets/raw/{variable}_variables.txt",
    )
    parser.add_argument("--output-dir", default="datasets/preprocessed/indicators")
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--source-groups", nargs="+", default=list(DEFAULT_SOURCE_GROUPS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument(
        "--allow-morbidity-features",
        action="store_true",
        help="Keep D-prefixed morbidity questionnaire features in the source.",
    )
    return parser.parse_args()


def _build_target_frame(
    raw_data: list[Any],
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    frames = []
    numerical_targets = []
    categorical_targets = []
    category_values = {}
    for target in INDICATOR_TARGETS:
        if target not in metadata_by_name.index:
            raise ValueError(f"Missing target metadata: {target}")
        row = metadata_by_name.loc[target]
        series = pd.concat(
            [
                _clean_target_variable(
                    raw=dataset.data,
                    year=dataset.year,
                    metadata_row=row,
                    skip_years=skip_years,
                )
                for dataset in raw_data
            ],
            ignore_index=True,
        )
        frames.append(series.rename(target))
        if row["type"] == "numerical":
            numerical_targets.append(target)
        elif row["type"] == "categorical":
            categorical_targets.append(target)
            category_values[target] = split_codes(row["classes"])
        else:
            raise ValueError(f"Unsupported target type: {target}={row['type']}")

    return pd.concat(frames, axis=1), {
        "indicator_targets": list(INDICATOR_TARGETS),
        "indicator_target_first8": list(INDICATOR_TARGETS[:8]),
        "indicator_target_last6": list(INDICATOR_TARGETS[8:]),
        "numerical_targets": numerical_targets,
        "categorical_targets": categorical_targets,
        "target_category_values": category_values,
    }


def _build_helper_frame(
    raw_data: list[Any],
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
) -> pd.DataFrame:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    frames = []
    for helper in HELPER_COLUMNS:
        if helper not in metadata_by_name.index:
            raise ValueError(f"Missing helper metadata: {helper}")
        row = metadata_by_name.loc[helper]
        series = pd.concat(
            [
                _clean_target_variable(
                    raw=dataset.data,
                    year=dataset.year,
                    metadata_row=row,
                    skip_years=skip_years,
                )
                for dataset in raw_data
            ],
            ignore_index=True,
        )
        frames.append(series.rename(f"helper__{helper}"))
    return pd.concat(frames, axis=1)


def _clean_target_variable(
    raw: pd.DataFrame,
    year: int,
    metadata_row: pd.Series,
    skip_years: dict[str, set[int]],
) -> pd.Series:
    name = str(metadata_row["variable_name"])
    raw_lookup = {str(column).lower(): column for column in raw.columns}
    raw_column = raw_lookup.get(name.lower())
    if raw_column is None or year in skip_years.get(name, set()):
        series = pd.Series(pd.NA, index=raw.index)
    else:
        series = raw[raw_column]

    flags = {
        code
        for flag in split_codes(metadata_row["flags"])
        if (code := normalize_code(flag)) is not None
    }
    normalized = series.map(normalize_code)
    observed = ~(normalized.isna() | normalized.isin(flags))
    if metadata_row["type"] == "numerical":
        values = pd.to_numeric(series, errors="coerce").astype("float32")
        return values.where(observed)

    values = normalized.map(_code_to_string)
    return values.where(observed)


def _code_to_string(code: object) -> str | None:
    if code is None or not isinstance(code, tuple) or len(code) != 2:
        return None
    return str(code[1])


if __name__ == "__main__":
    main()
