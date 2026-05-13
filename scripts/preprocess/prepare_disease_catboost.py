"""Prepare raw-cleaned questionnaire/dietary data for CatBoost disease prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ddpm_knhanes.preprocessing.pipeline import load_raw_datasets
from ddpm_knhanes.preprocessing.variables import (
    load_metadata,
    load_skip_years,
    load_variable_names,
    normalize_code,
    split_codes,
)


DEFAULT_YEARS = tuple(range(2013, 2025))
DEFAULT_SOURCE_GROUPS = ("questionnaire", "dietary")
TARGET_COLUMNS = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)
MORBIDITY_LEAKAGE_FEATURES = {
    "DC01",
    "DC01_ag",
    "DC01_dg",
    "DC01_tp1",
    "DE1_dg",
    "DE1_ag",
    "DE1_pr",
    "DE1_pt",
    "DE1_3",
    "DE1_31",
    "DE1_32",
    "DE1_33",
    "DE1_34",
    "DE1_35",
    "DE1_4",
    "DI2_dg",
    "DI1_2",
    "DI1_ag",
    "DI1_dg",
    "DI1_pr",
    "DI1_pt",
    "DI2_2",
    "DI2_ag",
    "DI2_pr",
    "DI2_pt",
    "DI3_2",
    "DI3_ag",
    "DI3_dg",
    "DI4_dg",
    "DI5_ag",
    "DI5_dg",
    "DI6_ag",
    "DI6_dg",
    "DJ2_ag",
    "DJ2_dg",
    "DJ4_3",
    "DJ4_ag",
    "DJ4_dg",
    "DJ8_ag",
    "DJ8_dg",
    "DL1_ag",
    "DL1_dg",
    "DM4_ag",
    "DM4_dg",
    "DM4_pt",
    "DN1_dg",
    "DN1_pt",
}
CATEGORICAL_MISSING_VALUE = "__MISSING__"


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
    labels = _load_labels(args.labels_path, len(source))
    dataset = pd.concat([source, labels[list(TARGET_COLUMNS)]], axis=1)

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
    _write_feature_info(
        output_dir / "feature_info.json",
        source=source,
        feature_info=feature_info,
        args=args,
        train_size=len(train),
        valid_size=len(valid),
        test_size=len(test),
    )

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
        help="Template can use {year} and {year_short}.",
    )
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument(
        "--variables-path-template",
        default="datasets/raw/{variable}_variables.txt",
    )
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--output-dir", default="datasets/preprocessed/disease")
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--source-groups", nargs="+", default=list(DEFAULT_SOURCE_GROUPS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument(
        "--allow-morbidity-features",
        "--allow-diagnosis-features",
        dest="allow_morbidity_features",
        action="store_true",
        help="Keep D-prefixed morbidity questionnaire features in the source.",
    )
    return parser.parse_args()


def _make_train_validation_test_split_indices(
    n_rows: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, Any]:
    if n_rows < 0:
        raise ValueError("n_rows must not be negative.")
    if train_ratio <= 0 or validation_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Split ratios must be positive.")
    total = train_ratio + validation_ratio + test_ratio
    if abs(total - 1.0) > 1e-8:
        raise ValueError(
            "train_ratio + validation_ratio + test_ratio must be 1.0: "
            f"{total}"
        )

    import numpy as np

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_rows)
    train_size = int(n_rows * train_ratio)
    valid_size = int(n_rows * validation_ratio)
    return {
        "train": shuffled[:train_size],
        "validation": shuffled[train_size : train_size + valid_size],
        "test": shuffled[train_size + valid_size :],
    }


def _build_source_frame(
    raw_data: list[Any],
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
    source_groups: list[str],
    variables_path_template: str,
    allow_morbidity_features: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    frames = []
    categorical_features: list[str] = []
    numerical_features: list[str] = []
    skipped_features: dict[str, str] = {}

    for group in source_groups:
        variables = load_variable_names(
            variables_path_template.format(variable=group)
        )
        for variable in variables:
            if variable not in metadata_by_name.index:
                skipped_features[f"{group}__{variable}"] = "missing_metadata"
                continue
            row = metadata_by_name.loc[variable]
            if row["type"] not in {"categorical", "numerical"}:
                skipped_features[f"{group}__{variable}"] = f"unsupported_type:{row['type']}"
                continue
            if (
                not allow_morbidity_features
                and group == "questionnaire"
                and _is_morbidity_leakage_feature(variable)
            ):
                skipped_features[f"{group}__{variable}"] = "morbidity_leakage_feature"
                continue

            column = f"{group}__{variable}"
            series = pd.concat(
                [
                    _clean_year_variable(
                        raw=dataset.data,
                        year=dataset.year,
                        metadata_row=row,
                        skip_years=skip_years,
                    )
                    for dataset in raw_data
                ],
                ignore_index=True,
            )
            frames.append(series.rename(column))
            if row["type"] == "categorical":
                categorical_features.append(column)
            else:
                numerical_features.append(column)

    if not frames:
        raise ValueError("No source features were prepared.")

    year = pd.concat(
        [
            pd.Series(dataset.year, index=dataset.data.index, dtype="int64")
            for dataset in raw_data
        ],
        ignore_index=True,
    ).rename("year")
    source = pd.concat([year, *frames], axis=1)
    return source, {
        "source_groups": source_groups,
        "features": [*categorical_features, *numerical_features],
        "categorical_features": categorical_features,
        "numerical_features": numerical_features,
        "targets": list(TARGET_COLUMNS),
        "categorical_missing_value": CATEGORICAL_MISSING_VALUE,
        "skipped_features": skipped_features,
    }


def _is_morbidity_leakage_feature(variable: str) -> bool:
    return variable.startswith("D") or variable in MORBIDITY_LEAKAGE_FEATURES


def _clean_year_variable(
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

    values = normalized.map(_code_to_catboost_value)
    return values.where(observed, CATEGORICAL_MISSING_VALUE).astype(str)


def _code_to_catboost_value(code: object) -> str:
    if code is None or not isinstance(code, tuple) or len(code) != 2:
        return CATEGORICAL_MISSING_VALUE
    return str(code[1])


def _load_labels(labels_path: str | Path, expected_rows: int) -> pd.DataFrame:
    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Disease label file not found: {labels_path}. "
            "Run `PYTHONPATH=src uv run python scripts/preprocess/label_diseases.py` first."
        )
    labels = pd.read_parquet(labels_path)
    missing = [column for column in TARGET_COLUMNS if column not in labels.columns]
    if missing:
        raise ValueError(f"Disease label file is missing target columns: {missing}")
    if len(labels) != expected_rows:
        raise ValueError(
            f"Source and label row counts differ: {expected_rows} != {len(labels)}"
        )
    return labels.reset_index(drop=True)


def _write_feature_info(
    path: Path,
    source: pd.DataFrame,
    feature_info: dict[str, Any],
    args: argparse.Namespace,
    train_size: int,
    valid_size: int,
    test_size: int,
) -> None:
    info = {
        "n_rows": int(len(source)),
        "n_source_columns": int(source.shape[1]),
        "train_size": int(train_size),
        "valid_size": int(valid_size),
        "test_size": int(test_size),
        "seed": int(args.seed),
        "train_ratio": float(args.train_ratio),
        "validation_ratio": float(args.validation_ratio),
        "test_ratio": float(args.test_ratio),
        "labels_path": str(args.labels_path),
        "allow_morbidity_features": bool(args.allow_morbidity_features),
        "excluded_morbidity_features": (
            [] if args.allow_morbidity_features else sorted(MORBIDITY_LEAKAGE_FEATURES)
        ),
        **feature_info,
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
