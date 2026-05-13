"""Preprocessing pipeline primitives."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from ddpm_knhanes.preprocessing.variables import (
    decode_value,
    filter_supported_metadata,
    normalize_code,
    split_codes,
)


DEFAULT_SAS_ENCODINGS = (None, "cp949", "euc-kr", "utf-8")
CAT_MISSING_VALUE = 0
NUM_MISSING_VALUE = 0.0


@dataclass(frozen=True)
class RawDataset:
    """One year of raw KNHANES data."""

    year: int
    path: Path
    data: pd.DataFrame


def load_raw_dataset(
    year: int,
    path: str | Path,
    sas_encoding: str | None = None,
) -> RawDataset:
    """Load one raw SAS dataset."""
    path = Path(path)
    raw = _load_sas(path, sas_encoding)
    return RawDataset(
        year=int(year),
        path=path,
        data=_with_case_insensitive_columns(raw),
    )


def load_raw_datasets(
    datasets: Iterable[dict[str, object]],
    sas_encoding: str | None = None,
) -> list[RawDataset]:
    """Load multiple raw SAS datasets."""
    return [
        load_raw_dataset(
            year=int(dataset["year"]),
            path=Path(str(dataset["path"])),
            sas_encoding=sas_encoding,
        )
        for dataset in datasets
    ]


def preprocess_variable_group(
    variable_group_name: str,
    variable_list: list[str],
    metadata: pd.DataFrame,
    raw_data: list[RawDataset],
    output_dir: str | Path | None,
    skip_years: dict[str, set[int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preprocess one variable group and save it as a group-specific parquet."""
    selected_metadata = filter_supported_metadata(metadata, _deduplicate(variable_list))
    skip_years = skip_years or {}

    preprocessed_years = [
        _preprocess_year(dataset.data, dataset.year, selected_metadata, skip_years)
        for dataset in raw_data
    ]
    value_frames = [values for values, _ in preprocessed_years]
    mask_frames = [mask for _, mask in preprocessed_years]
    merged = pd.concat(value_frames, ignore_index=True, sort=False)
    valid_value_mask = pd.concat(mask_frames, ignore_index=True, sort=False)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{variable_group_name}_preprocessed.parquet"
        mask_output_path = output_dir / f"{variable_group_name}_valid_value_mask.parquet"
        merged.to_parquet(output_path, index=False)
        valid_value_mask.to_parquet(mask_output_path, index=False)
        _write_group_info(
            output_dir / f"{variable_group_name}_preprocessing_info.json",
            variable_group_name,
            merged,
            valid_value_mask,
            selected_metadata,
            output_path,
            mask_output_path,
            raw_data,
        )

    return merged, valid_value_mask


def _deduplicate(values: list[str]) -> list[str]:
    seen = set()
    deduplicated = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduplicated.append(value)
    return deduplicated


def _load_sas(path: Path, encoding: str | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"SAS7BDAT file not found: {path}")

    encodings = _candidate_encodings(encoding)
    last_error: Exception | None = None
    for candidate in encodings:
        try:
            return pd.read_sas(path, format="sas7bdat", encoding=candidate)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to load SAS7BDAT file: {path}") from last_error


def _candidate_encodings(preferred: str | None) -> tuple[str | None, ...]:
    if not preferred:
        return DEFAULT_SAS_ENCODINGS

    return tuple(dict.fromkeys([preferred, *DEFAULT_SAS_ENCODINGS]))


def _with_case_insensitive_columns(data: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    seen = set()
    for column in data.columns:
        normalized = str(column).strip()
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        rename_map[column] = normalized
    return data.rename(columns=rename_map)


def _preprocess_year(
    raw: pd.DataFrame,
    year: int,
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns: dict[str, pd.Series] = {
        "year": pd.Series(year, index=raw.index, dtype="int64")
    }
    mask_columns: dict[str, pd.Series] = {
        "year": pd.Series(1, index=raw.index, dtype="int64")
    }
    raw_lookup = {column.lower(): column for column in raw.columns}

    for row in metadata.itertuples(index=False):
        name = str(row.variable_name)
        raw_name = raw_lookup.get(name.lower())
        skipped = year in skip_years.get(name, set())
        series = (
            raw[raw_name]
            if raw_name and not skipped
            else pd.Series(pd.NA, index=raw.index)
        )

        if row.type == "categorical":
            values, mask = _encode_categorical(
                series,
                split_codes(row.classes),
                split_codes(row.flags),
                variable_name=name,
                year=year,
            )
            columns[name] = values
            mask_columns[name] = mask
        elif row.type == "numerical":
            values, mask = _impute_numerical(series, split_codes(row.flags))
            columns[name] = values
            mask_columns[name] = mask
        else:
            raise ValueError(f"Unsupported variable type after filtering: {name}={row.type}")

    return pd.DataFrame(columns), pd.DataFrame(mask_columns)


def _encode_categorical(
    series: pd.Series,
    classes: list[str],
    flags: list[str],
    variable_name: str,
    year: int,
) -> tuple[pd.Series, pd.Series]:
    if not classes:
        raise ValueError("Categorical variables must define classes.")

    class_codes = [normalize_code(value) for value in classes]
    if any(code is None for code in class_codes):
        raise ValueError(f"Categorical classes contain a blank value: {classes}")
    if len(set(class_codes)) != len(class_codes):
        raise ValueError(f"Categorical classes contain duplicate values: {classes}")

    class_to_index = {code: index + 1 for index, code in enumerate(class_codes)}
    flag_codes = {
        code
        for flag in flags
        if (code := normalize_code(flag)) is not None
    }
    normalized = series.map(normalize_code)
    class_indices = normalized.map(class_to_index)
    missing_or_flag_mask = normalized.isna() | normalized.isin(flag_codes)
    unknown_value_mask = ~missing_or_flag_mask & class_indices.isna()
    if unknown_value_mask.any():
        unknown_values = _format_observed_values(series.loc[unknown_value_mask])
        raise ValueError(
            f"Categorical variable contains values outside classes/flags: "
            f"year={year}, variable={variable_name}, values={unknown_values}"
        )

    invalid_mask = missing_or_flag_mask
    encoded = class_indices.fillna(CAT_MISSING_VALUE).astype("int64")
    encoded.loc[invalid_mask] = CAT_MISSING_VALUE
    valid_value_mask = (~invalid_mask).astype("int64")
    return encoded, valid_value_mask


def _format_observed_values(series: pd.Series, limit: int = 20) -> list[object]:
    values = []
    for value in series.dropna().drop_duplicates().head(limit).tolist():
        value = decode_value(value)
        if hasattr(value, "item"):
            value = value.item()
        values.append(value)
    return values


def _impute_numerical(series: pd.Series, flags: list[str]) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(series, errors="coerce").astype("float32")
    normalized = series.map(normalize_code)
    flag_codes = {
        code
        for flag in flags
        if (code := normalize_code(flag)) is not None
    }
    invalid_mask = normalized.isna() | numeric.isna()
    if flag_codes:
        flag_mask = normalized.isin(flag_codes)
        invalid_mask = invalid_mask | flag_mask
        numeric.loc[flag_mask] = pd.NA

    values = numeric.fillna(NUM_MISSING_VALUE).astype("float32")
    valid_value_mask = (~invalid_mask).astype("int64")
    return values, valid_value_mask


def _write_group_info(
    path: Path,
    variable_group_name: str,
    data: pd.DataFrame,
    valid_value_mask: pd.DataFrame,
    metadata: pd.DataFrame,
    output_path: Path,
    mask_output_path: Path,
    raw_data: list[RawDataset],
) -> None:
    categorical = metadata[metadata["type"] == "categorical"]
    numerical = metadata[metadata["type"] == "numerical"]
    info = {
        "variable_group_name": variable_group_name,
        "output_path": str(output_path),
        "valid_value_mask_path": str(mask_output_path),
        "n_rows": int(len(data)),
        "n_columns": int(len(data.columns)),
        "mask_n_rows": int(len(valid_value_mask)),
        "mask_n_columns": int(len(valid_value_mask.columns)),
        "categorical_missing_value": CAT_MISSING_VALUE,
        "categorical_encoding": (
            "0 encodes missing/flagged/skipped values; positive ids 1..n_class "
            "encode observed metadata classes. categorical_cardinalities excludes "
            "the missing class."
        ),
        "numerical_missing_value": NUM_MISSING_VALUE,
        "valid_value_mask_valid": 1,
        "valid_value_mask_missing": 0,
        "datasets": [
            {"year": dataset.year, "path": str(dataset.path)}
            for dataset in raw_data
        ],
        "numerical_features": numerical["variable_name"].tolist(),
        "categorical_features": categorical["variable_name"].tolist(),
        "categorical_cardinalities": {
            row.variable_name: len(split_codes(row.classes))
            for row in categorical.itertuples(index=False)
        },
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)
        file.write("\n")
