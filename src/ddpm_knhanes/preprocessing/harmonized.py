"""Preprocess harmonized tabular data using dictionary CSV files."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ddpm_knhanes.preprocessing.variables import (
    decode_value,
    load_variable_names,
    normalize_code,
)


SUPPORTED_VARIABLE_TYPES = {"identifier", "numerical", "categorical"}
MISSING_FLAG = 0
ZERO_IMPUTED_NUMERICAL_VALUE = 0.0


@dataclass(frozen=True)
class VariableSpec:
    name: str
    variable_type: str


@dataclass(frozen=True)
class NumericalEncoding:
    flag_by_code: dict[tuple[str, str], int]
    missing_codes: set[tuple[str, str]]
    bottom: float | None
    top: float | None
    valid_value_flag: int
    max_flag: int
    flag_values: dict[int, Any]


@dataclass(frozen=True)
class CategoricalEncoding:
    class_by_code: dict[tuple[str, str], int]
    missing_codes: set[tuple[str, str]]
    n_class: int
    class_values: dict[int, Any]


@dataclass(frozen=True)
class HarmonizedPreprocessResult:
    identifiers: pd.DataFrame
    numerical_feature_flag: pd.DataFrame
    numerical_feature_value: pd.DataFrame
    numerical_loss_mask: pd.DataFrame
    categorical_feature: pd.DataFrame
    categorical_loss_mask: pd.DataFrame
    info: dict[str, Any]


def preprocess_harmonized_dataset(
    *,
    data_path: str | Path,
    variable_list_paths: list[str | Path],
    variable_dictionary_path: str | Path,
    value_dictionary_path: str | Path,
    output_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Preprocess one harmonized dataset and write PREPROCESS.md outputs."""
    data_path = Path(data_path)
    variable_dictionary_path = Path(variable_dictionary_path)
    value_dictionary_path = Path(value_dictionary_path)
    output_dir = Path(output_dir)

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    harmonized = pd.read_parquet(data_path)
    variable_dictionary = load_variable_dictionary(variable_dictionary_path)
    value_dictionary = load_value_dictionary(value_dictionary_path)
    variable_names = load_variable_list_paths(variable_list_paths)

    result = preprocess_harmonized_frame(
        harmonized=harmonized,
        variable_names=variable_names,
        variable_dictionary=variable_dictionary,
        value_dictionary=value_dictionary,
        source_paths={
            "harmonized_data_path": str(data_path),
            "variable_dictionary_path": str(variable_dictionary_path),
            "value_dictionary_path": str(value_dictionary_path),
            "variable_list_paths": [str(path) for path in variable_list_paths],
        },
    )
    output_paths = write_preprocessed_outputs(result, output_dir)
    info = {
        **result.info,
        "output_dir": str(output_dir),
        "outputs": output_paths,
    }
    (output_dir / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return info


def preprocess_harmonized_frame(
    *,
    harmonized: pd.DataFrame,
    variable_names: list[str],
    variable_dictionary: pd.DataFrame,
    value_dictionary: pd.DataFrame,
    source_paths: dict[str, Any] | None = None,
) -> HarmonizedPreprocessResult:
    """Apply PREPROCESS.md rules to an in-memory harmonized DataFrame."""
    variable_names = _deduplicate(variable_names)
    specs = _validate_and_select_variables(
        variable_names=variable_names,
        variable_dictionary=variable_dictionary,
        value_dictionary=value_dictionary,
        harmonized=harmonized,
    )

    value_rows_by_name = _value_rows_by_variable(value_dictionary)
    identifiers: dict[str, pd.Series] = {}
    numerical_flags: dict[str, pd.Series] = {}
    numerical_values: dict[str, pd.Series] = {}
    numerical_loss_masks: dict[str, pd.Series] = {}
    categorical_values: dict[str, pd.Series] = {}
    categorical_loss_masks: dict[str, pd.Series] = {}
    numerical_info: dict[str, Any] = {}
    categorical_info: dict[str, Any] = {}

    for spec in specs:
        series = harmonized[spec.name]
        if spec.variable_type == "identifier":
            identifiers[spec.name] = series.map(decode_value)
            continue

        rows = value_rows_by_name.get(spec.name, pd.DataFrame(columns=value_dictionary.columns))
        if spec.variable_type == "numerical":
            encoding = build_numerical_encoding(spec.name, rows)
            flags, values = encode_numerical(series, encoding, variable_name=spec.name)
            numerical_flags[spec.name] = flags
            numerical_values[spec.name] = values
            numerical_loss_masks[spec.name] = flags.eq(
                encoding.valid_value_flag
            ).astype("int64")
            numerical_info[spec.name] = {
                "max_flag": int(encoding.max_flag),
                "valid_value_flag": int(encoding.valid_value_flag),
                "flag_values": _json_safe_mapping(encoding.flag_values),
                "bottom": encoding.bottom,
                "top": encoding.top,
            }
            continue

        if spec.variable_type == "categorical":
            encoding = build_categorical_encoding(spec.name, rows)
            encoded = encode_categorical(
                series,
                encoding,
                variable_name=spec.name,
            )
            categorical_values[spec.name] = encoded
            categorical_loss_masks[spec.name] = encoded.ne(MISSING_FLAG).astype("int64")
            categorical_info[spec.name] = {
                "n_class": int(encoding.n_class),
                "class_values": _json_safe_mapping(encoding.class_values),
            }
            continue

        raise ValueError(f"Unsupported variable type: {spec.name}={spec.variable_type}")

    n_rows = int(len(harmonized))
    identifier_frame = _frame_from_columns(identifiers, index=harmonized.index)
    numerical_flag_frame = _frame_from_columns(numerical_flags, index=harmonized.index)
    numerical_value_frame = _frame_from_columns(numerical_values, index=harmonized.index)
    numerical_loss_mask_frame = _frame_from_columns(
        numerical_loss_masks,
        index=harmonized.index,
    )
    categorical_frame = _frame_from_columns(categorical_values, index=harmonized.index)
    categorical_loss_mask_frame = _frame_from_columns(
        categorical_loss_masks,
        index=harmonized.index,
    )
    info = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": n_rows,
        "variables": variable_names,
        "identifier_features": [
            spec.name for spec in specs if spec.variable_type == "identifier"
        ],
        "numerical_features": [
            spec.name for spec in specs if spec.variable_type == "numerical"
        ],
        "categorical_features": [
            spec.name for spec in specs if spec.variable_type == "categorical"
        ],
        "files": {
            "identifiers": "identifiers.parquet",
            "numerical_feature_flag": "numerical_feature_flag.parquet",
            "numerical_feature_value": "numerical_feature_value.parquet",
            "numerical_loss_mask": "numerical_loss_mask.parquet",
            "categorical_feature": "categorical_feature.parquet",
            "categorical_loss_mask": "categorical_loss_mask.parquet",
            "info": "info.json",
        },
        "dtypes": {
            "numerical_feature_flag": "int64",
            "numerical_feature_value": "float32",
            "numerical_loss_mask": "int64",
            "categorical_feature": "int64",
            "categorical_loss_mask": "int64",
        },
        "loss_mask_rules": {
            "mask_valid": 1,
            "mask_missing": 0,
            "numerical": "1 when numerical_feature_flag equals valid_value_flag, else 0",
            "categorical": "1 when categorical_feature is not 0, else 0",
        },
        "missing_rules": {
            "missing_flag": MISSING_FLAG,
            "pd_na_is_missing": True,
            "value_description_rule": (
                "substring contains 모름 or 무응답 and does not contain 비해당"
            ),
        },
        "value_dictionary_order": "csv_row_order_after_filtering_by_variable_name",
        "numerical": numerical_info,
        "categorical": categorical_info,
        "source_paths": source_paths or {},
    }
    return HarmonizedPreprocessResult(
        identifiers=identifier_frame,
        numerical_feature_flag=numerical_flag_frame,
        numerical_feature_value=numerical_value_frame,
        numerical_loss_mask=numerical_loss_mask_frame,
        categorical_feature=categorical_frame,
        categorical_loss_mask=categorical_loss_mask_frame,
        info=info,
    )


def write_preprocessed_outputs(
    result: HarmonizedPreprocessResult,
    output_dir: str | Path,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    outputs = {
        "identifiers": output_dir / "identifiers.parquet",
        "numerical_feature_flag": output_dir / "numerical_feature_flag.parquet",
        "numerical_feature_value": output_dir / "numerical_feature_value.parquet",
        "numerical_loss_mask": output_dir / "numerical_loss_mask.parquet",
        "categorical_feature": output_dir / "categorical_feature.parquet",
        "categorical_loss_mask": output_dir / "categorical_loss_mask.parquet",
    }
    result.identifiers.to_parquet(outputs["identifiers"], index=False)
    result.numerical_feature_flag.to_parquet(
        outputs["numerical_feature_flag"],
        index=False,
    )
    result.numerical_feature_value.to_parquet(
        outputs["numerical_feature_value"],
        index=False,
    )
    result.numerical_loss_mask.to_parquet(
        outputs["numerical_loss_mask"],
        index=False,
    )
    result.categorical_feature.to_parquet(outputs["categorical_feature"], index=False)
    result.categorical_loss_mask.to_parquet(
        outputs["categorical_loss_mask"],
        index=False,
    )
    return {key: path.name for key, path in outputs.items()}


def load_variable_list_paths(paths: list[str | Path]) -> list[str]:
    variables: list[str] = []
    for path in paths:
        variables.extend(load_variable_names(path))
    return _deduplicate(variables)


def load_variable_dictionary(path: str | Path) -> pd.DataFrame:
    frame = _read_dictionary(path)
    required = {"variable_name", "variable_type"}
    _require_columns(frame, required, path)
    frame = frame.copy()
    frame["variable_name"] = frame["variable_name"].astype(str).str.strip()
    frame["variable_type"] = frame["variable_type"].astype(str).str.strip()
    return frame


def load_value_dictionary(path: str | Path) -> pd.DataFrame:
    frame = _read_dictionary(path)
    required = {"variable_name", "variable_type", "value", "value_description"}
    _require_columns(frame, required, path)
    frame = frame.copy()
    frame["variable_name"] = frame["variable_name"].astype(str).str.strip()
    frame["variable_type"] = frame["variable_type"].astype(str).str.strip()
    frame["value_description"] = frame["value_description"].astype(str)
    return frame


def build_numerical_encoding(
    variable_name: str,
    value_rows: pd.DataFrame,
) -> NumericalEncoding:
    missing_codes: set[tuple[str, str]] = set()
    flag_by_code: dict[tuple[str, str], int] = {}
    flag_values: dict[int, Any] = {}
    bottom_values: list[float] = []
    top_values: list[float] = []

    for row in value_rows.itertuples(index=False):
        value = getattr(row, "value")
        description = str(getattr(row, "value_description"))
        code = normalize_code(value)
        if code is None:
            continue

        if _is_missing_description(description):
            missing_codes.add(code)
            continue
        if _is_bottom_description(description):
            bottom_values.append(_as_float_bound(value, variable_name, "bottom"))
            continue
        if _is_top_description(description):
            top_values.append(_as_float_bound(value, variable_name, "top"))
            continue

        if code in flag_by_code:
            raise ValueError(
                f"Numerical value_dictionary has duplicate flag values: "
                f"variable={variable_name}, value={value!r}"
            )
        flag = len(flag_by_code) + 1
        flag_by_code[code] = flag
        flag_values[flag] = _json_safe_value(value)

    if len(bottom_values) > 1:
        raise ValueError(f"Numerical variable has multiple bottom bounds: {variable_name}")
    if len(top_values) > 1:
        raise ValueError(f"Numerical variable has multiple top bounds: {variable_name}")

    valid_value_flag = len(flag_by_code) + 1
    return NumericalEncoding(
        flag_by_code=flag_by_code,
        missing_codes=missing_codes,
        bottom=bottom_values[0] if bottom_values else None,
        top=top_values[0] if top_values else None,
        valid_value_flag=valid_value_flag,
        max_flag=valid_value_flag,
        flag_values=flag_values,
    )


def encode_numerical(
    series: pd.Series,
    encoding: NumericalEncoding,
    *,
    variable_name: str,
) -> tuple[pd.Series, pd.Series]:
    normalized = series.map(normalize_code)
    missing_mask = normalized.isna() | normalized.isin(encoding.missing_codes)
    flag_indices = normalized.map(encoding.flag_by_code)
    flag_mask = ~missing_mask & flag_indices.notna()
    valid_mask = ~missing_mask & ~flag_mask

    numeric = pd.to_numeric(series.map(decode_value), errors="coerce")
    invalid_numeric_mask = valid_mask & numeric.isna()
    if invalid_numeric_mask.any():
        values = _format_observed_values(series.loc[invalid_numeric_mask])
        raise ValueError(
            f"Numerical variable contains non-numeric observed values: "
            f"variable={variable_name}, values={values}"
        )

    clipped = numeric.astype("float32")
    if encoding.bottom is not None:
        clipped = clipped.clip(lower=encoding.bottom)
    if encoding.top is not None:
        clipped = clipped.clip(upper=encoding.top)

    flags = pd.Series(MISSING_FLAG, index=series.index, dtype="int64")
    values = pd.Series(ZERO_IMPUTED_NUMERICAL_VALUE, index=series.index, dtype="float32")
    flags.loc[flag_mask] = flag_indices.loc[flag_mask].astype("int64")
    flags.loc[valid_mask] = int(encoding.valid_value_flag)
    values.loc[valid_mask] = clipped.loc[valid_mask].astype("float32")
    return flags, values


def build_categorical_encoding(
    variable_name: str,
    value_rows: pd.DataFrame,
) -> CategoricalEncoding:
    if value_rows.empty:
        raise ValueError(f"Categorical variable is missing value_dictionary rows: {variable_name}")

    missing_codes: set[tuple[str, str]] = set()
    class_by_code: dict[tuple[str, str], int] = {}
    class_values: dict[int, Any] = {}
    for row in value_rows.itertuples(index=False):
        value = getattr(row, "value")
        description = str(getattr(row, "value_description"))
        code = normalize_code(value)
        if code is None:
            continue

        if _is_missing_description(description):
            missing_codes.add(code)
            continue

        if code in class_by_code:
            raise ValueError(
                f"Categorical value_dictionary has duplicate class values: "
                f"variable={variable_name}, value={value!r}"
            )
        class_id = len(class_by_code) + 1
        class_by_code[code] = class_id
        class_values[class_id] = _json_safe_value(value)

    if not class_by_code:
        raise ValueError(f"Categorical variable has no non-missing classes: {variable_name}")
    return CategoricalEncoding(
        class_by_code=class_by_code,
        missing_codes=missing_codes,
        n_class=len(class_by_code),
        class_values=class_values,
    )


def encode_categorical(
    series: pd.Series,
    encoding: CategoricalEncoding,
    *,
    variable_name: str,
) -> pd.Series:
    normalized = series.map(normalize_code)
    missing_mask = normalized.isna() | normalized.isin(encoding.missing_codes)
    class_indices = normalized.map(encoding.class_by_code)
    unknown_mask = ~missing_mask & class_indices.isna()
    if unknown_mask.any():
        values = _format_observed_values(series.loc[unknown_mask])
        raise ValueError(
            f"Categorical variable contains values outside value_dictionary: "
            f"variable={variable_name}, values={values}"
        )

    encoded = class_indices.fillna(MISSING_FLAG).astype("int64")
    encoded.loc[missing_mask] = MISSING_FLAG
    return encoded


def _validate_and_select_variables(
    *,
    variable_names: list[str],
    variable_dictionary: pd.DataFrame,
    value_dictionary: pd.DataFrame,
    harmonized: pd.DataFrame,
) -> list[VariableSpec]:
    duplicate_names = variable_dictionary.loc[
        variable_dictionary["variable_name"].duplicated(),
        "variable_name",
    ].tolist()
    if duplicate_names:
        raise ValueError(f"variable_dictionary has duplicate variable_name values: {duplicate_names}")

    dictionary_by_name = variable_dictionary.set_index("variable_name", drop=False)
    missing_from_dictionary = [
        variable for variable in variable_names if variable not in dictionary_by_name.index
    ]
    if missing_from_dictionary:
        raise ValueError(
            "variable_list contains variables missing from variable_dictionary: "
            f"{missing_from_dictionary}"
        )

    missing_from_data = [variable for variable in variable_names if variable not in harmonized.columns]
    if missing_from_data:
        raise ValueError(
            "variable_list contains variables missing from harmonized data: "
            f"{missing_from_data}"
        )

    categorical_with_values = set(value_dictionary["variable_name"])
    specs: list[VariableSpec] = []
    invalid_types: dict[str, str] = {}
    missing_categorical_values: list[str] = []
    for variable in variable_names:
        variable_type = str(dictionary_by_name.loc[variable, "variable_type"]).strip()
        if variable_type not in SUPPORTED_VARIABLE_TYPES:
            invalid_types[variable] = variable_type
            continue
        if variable_type == "categorical" and variable not in categorical_with_values:
            missing_categorical_values.append(variable)
            continue
        specs.append(VariableSpec(name=variable, variable_type=variable_type))

    if invalid_types:
        raise ValueError(
            "variable_dictionary contains unsupported variable_type values: "
            f"{invalid_types}"
        )
    if missing_categorical_values:
        raise ValueError(
            "Categorical variables are missing from value_dictionary: "
            f"{missing_categorical_values}"
        )
    return specs


def _value_rows_by_variable(value_dictionary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        str(variable): rows.copy()
        for variable, rows in value_dictionary.groupby("variable_name", sort=False)
    }


def _read_dictionary(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dictionary file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, keep_default_na=False)
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def _require_columns(frame: pd.DataFrame, columns: set[str], path: str | Path) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"Dictionary file is missing columns: {missing} ({path})")


def _frame_from_columns(columns: dict[str, pd.Series], index: pd.Index) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=index).reset_index(drop=True)
    return pd.DataFrame(columns).reset_index(drop=True)


def _deduplicate(values: list[str]) -> list[str]:
    seen = set()
    deduplicated = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduplicated.append(value)
    return deduplicated


def _is_missing_description(description: str) -> bool:
    return ("모름" in description or "무응답" in description) and "비해당" not in description


def _is_top_description(description: str) -> bool:
    return description.strip().lower() == "top"


def _is_bottom_description(description: str) -> bool:
    return description.strip().lower() == "bottom"


def _as_float_bound(value: Any, variable_name: str, bound_name: str) -> float:
    decoded = decode_value(value)
    numeric = pd.to_numeric(pd.Series([decoded]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        raise ValueError(
            f"Numerical variable has non-numeric {bound_name} bound: "
            f"variable={variable_name}, value={value!r}"
        )
    return float(numeric)


def _format_observed_values(series: pd.Series, limit: int = 20) -> list[Any]:
    values = []
    for value in series.dropna().drop_duplicates().head(limit).tolist():
        values.append(_json_safe_value(decode_value(value)))
    return values


def _json_safe_mapping(mapping: dict[int, Any]) -> dict[str, Any]:
    return {str(key): _json_safe_value(value) for key, value in mapping.items()}


def _json_safe_value(value: Any) -> Any:
    value = decode_value(value)
    if hasattr(value, "item"):
        value = value.item()
    if pd.isna(value):
        return None
    return value
