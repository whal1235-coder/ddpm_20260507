"""Create a KNHANES-only harmonized raw table.

The current harmonization contract is intentionally narrow:

* add common harmonization indicator columns;
* create a cross-source identifier column;
* concatenate every supplied KNHANES raw SAS file;
* apply ``skip_years.csv`` by marking skipped variable-year cells as missing.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ddpm_knhanes.preprocessing.pipeline import RawDataset, load_raw_dataset
from ddpm_knhanes.preprocessing.variables import (
    decode_value,
    load_skip_years,
)


KNHANES_FILE_RE = re.compile(r"^hn(?P<year_short>\d{2})_all\.sas7\.?bdat$", re.IGNORECASE)

HARMONIZATION_IS_NHANES = "harmonization_is_nhanes"
HARMONIZATION_KNHANES_YEAR = "harmonization_knhanes_year"
HARMONIZATION_NHANES_YEAR = "harmonization_nhanes_year"
HARMONIZATION_IDENTIFIER = "harmonization_identifier"
HARMONIZATION_COLUMNS = [
    HARMONIZATION_IS_NHANES,
    HARMONIZATION_KNHANES_YEAR,
    HARMONIZATION_NHANES_YEAR,
    HARMONIZATION_IDENTIFIER,
]


@dataclass(frozen=True)
class KnhanesRawFile:
    year: int
    path: Path


def main() -> None:
    args = _parse_args()
    result = harmonize_knhanes(
        raw_dir=Path(args.raw_dir),
        variable_dictionary_path=Path(args.variable_dictionary_path),
        value_dictionary_path=Path(args.value_dictionary_path),
        skip_years_path=Path(args.skip_years_path),
        output_dir=Path(args.output_dir),
        output_name=args.output_name,
        sas_encoding=args.sas_encoding,
        overwrite=args.overwrite,
    )
    print(f"saved harmonized data: {result['data_path']} shape={result['shape']}")
    print(f"saved variable dictionary: {result['variable_dictionary_path']}")
    print(f"saved value dictionary: {result['value_dictionary_path']}")
    print(f"saved info: {result['info_path']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="datasets/raw")
    parser.add_argument(
        "--variable-dictionary-path",
        default="datasets/raw/variable_dictionary.xlsx",
    )
    parser.add_argument(
        "--value-dictionary-path",
        default="datasets/raw/value_dictionary.xlsx",
    )
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--output-dir", default="datasets/harmonized/knhanes")
    parser.add_argument("--output-name", default="harmonized_data.parquet")
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing harmonized outputs.",
    )
    return parser.parse_args()


def harmonize_knhanes(
    *,
    raw_dir: Path,
    variable_dictionary_path: Path,
    value_dictionary_path: Path,
    skip_years_path: Path,
    output_dir: Path,
    output_name: str,
    sas_encoding: str | None,
    overwrite: bool,
) -> dict[str, Any]:
    raw_files = discover_knhanes_raw_files(raw_dir)
    if not raw_files:
        raise FileNotFoundError(f"No KNHANES raw SAS files found in: {raw_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / output_name
    variable_dictionary_output_path = output_dir / "variable_dictionary.csv"
    value_dictionary_output_path = output_dir / "value_dictionary.csv"
    info_path = output_dir / "info.json"
    output_paths = [
        data_path,
        variable_dictionary_output_path,
        value_dictionary_output_path,
        info_path,
    ]
    if not overwrite:
        existing = [str(path) for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Output already exists. Pass --overwrite to replace: "
                + ", ".join(existing)
            )

    skip_years = load_skip_years(skip_years_path)
    raw_datasets = [
        load_raw_dataset(raw_file.year, raw_file.path, sas_encoding=sas_encoding)
        for raw_file in raw_files
    ]
    canonical_by_lower = _build_canonical_names(raw_datasets)

    frames = []
    skip_reports: list[dict[str, Any]] = []
    for raw_dataset in raw_datasets:
        frame = _canonicalize_columns(raw_dataset.data, canonical_by_lower)
        frame = _decode_object_columns(frame)
        _add_harmonization_columns(frame, raw_dataset.year)
        skip_reports.extend(
            _apply_skip_years(
                frame,
                year=raw_dataset.year,
                skip_years=skip_years,
            )
        )
        frames.append(frame)

    harmonized = pd.concat(frames, ignore_index=True, sort=False)
    _validate_identifier_column(harmonized)
    ordered_columns = [
        *HARMONIZATION_COLUMNS,
        *[column for column in harmonized.columns if column not in HARMONIZATION_COLUMNS],
    ]
    harmonized = harmonized.loc[:, ordered_columns]

    harmonized.to_parquet(data_path, index=False)
    skip_report = pd.DataFrame(skip_reports)
    variable_dictionary = load_variable_dictionary(variable_dictionary_path)
    value_dictionary = load_value_dictionary(value_dictionary_path)
    harmonized_variable_dictionary = _harmonized_variable_dictionary(variable_dictionary)
    harmonized_value_dictionary = _harmonized_value_dictionary(
        value_dictionary,
        [raw_file.year for raw_file in raw_files],
    )
    harmonized_variable_dictionary.to_csv(
        variable_dictionary_output_path,
        index=False,
        encoding="utf-8-sig",
    )
    harmonized_value_dictionary.to_csv(
        value_dictionary_output_path,
        index=False,
        encoding="utf-8-sig",
    )
    info = _build_info(
        harmonized=harmonized,
        raw_files=raw_files,
        raw_datasets=raw_datasets,
        variable_dictionary_path=variable_dictionary_path,
        value_dictionary_path=value_dictionary_path,
        skip_years_path=skip_years_path,
        data_path=data_path,
        info_path=info_path,
        variable_dictionary_output_path=variable_dictionary_output_path,
        value_dictionary_output_path=value_dictionary_output_path,
        skip_report=skip_report,
    )
    info_path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "data_path": str(data_path),
        "variable_dictionary_path": str(variable_dictionary_output_path),
        "value_dictionary_path": str(value_dictionary_output_path),
        "info_path": str(info_path),
        "shape": tuple(harmonized.shape),
    }


def discover_knhanes_raw_files(raw_dir: Path) -> list[KnhanesRawFile]:
    files: dict[Path, KnhanesRawFile] = {}
    for pattern in ("hn*_all.sas7bdat", "hn*_all.sas7.bdat"):
        for path in raw_dir.glob(pattern):
            match = KNHANES_FILE_RE.match(path.name)
            if match is None:
                continue
            year = 2000 + int(match.group("year_short"))
            files[path] = KnhanesRawFile(year=year, path=path)
    return sorted(files.values(), key=lambda item: (item.year, item.path.name))


def load_variable_dictionary(path: Path) -> pd.DataFrame:
    return _read_dictionary(path, required_columns=["variable_name", "variable_type"])


def load_value_dictionary(path: Path) -> pd.DataFrame:
    return _read_dictionary(
        path,
        required_columns=[
            "variable_name",
            "variable_type",
            "value",
            "value_description",
        ],
    )


def _read_dictionary(path: Path, *, required_columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dictionary file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path, keep_default_na=False)
    else:
        frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Dictionary file is missing columns: {missing} ({path})")
    frame = frame.copy()
    frame["variable_name"] = frame["variable_name"].astype(str).str.strip()
    frame["variable_type"] = frame["variable_type"].astype(str).str.strip()
    return frame


def _build_canonical_names(raw_datasets: list[RawDataset]) -> dict[str, str]:
    observations: dict[str, list[tuple[int, str]]] = {}
    for dataset in raw_datasets:
        for column in dataset.data.columns:
            name = str(column).strip()
            observations.setdefault(name.lower(), []).append((dataset.year, name))

    canonical = {}
    for key, seen in observations.items():
        latest = sorted(seen, key=lambda item: (item[0], item[1]), reverse=True)[0]
        latest_era = [item for item in seen if item[0] >= 2022]
        if latest_era:
            latest = sorted(latest_era, key=lambda item: (item[0], item[1]), reverse=True)[0]
        canonical[key] = latest[1]
    return canonical


def _canonicalize_columns(
    frame: pd.DataFrame,
    canonical_by_lower: dict[str, str],
) -> pd.DataFrame:
    rename_map = {
        column: canonical_by_lower.get(str(column).strip().lower(), str(column).strip())
        for column in frame.columns
    }
    renamed = frame.rename(columns=rename_map)
    duplicates = renamed.columns[renamed.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"Canonicalized columns are duplicated: {duplicates}")
    return renamed


def _decode_object_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in frame.columns:
        if frame[column].dtype != object:
            continue
        series = frame[column]
        if series.map(lambda value: isinstance(value, bytes)).any():
            frame[column] = series.map(decode_value)
    return frame


def _add_harmonization_columns(frame: pd.DataFrame, year: int) -> None:
    if "ID" not in frame.columns:
        raise ValueError(f"KNHANES raw data for year={year} is missing ID column.")
    frame[HARMONIZATION_IS_NHANES] = 2
    frame[HARMONIZATION_KNHANES_YEAR] = int(year)
    frame[HARMONIZATION_NHANES_YEAR] = 8888
    frame[HARMONIZATION_IDENTIFIER] = frame["ID"].map(
        lambda value: f"knhanes-{year}-{_format_identifier_component(value)}"
    )


def _format_identifier_component(value: Any) -> str:
    value = decode_value(value)
    if pd.isna(value):
        raise ValueError("KNHANES ID contains missing values.")
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _validate_identifier_column(harmonized: pd.DataFrame) -> None:
    if harmonized[HARMONIZATION_IDENTIFIER].isna().any():
        raise ValueError(f"{HARMONIZATION_IDENTIFIER} contains missing values.")
    duplicates = harmonized.loc[
        harmonized[HARMONIZATION_IDENTIFIER].duplicated(),
        HARMONIZATION_IDENTIFIER,
    ]
    if not duplicates.empty:
        sample = duplicates.head(10).tolist()
        raise ValueError(f"{HARMONIZATION_IDENTIFIER} contains duplicates: {sample}")


def _apply_skip_years(
    frame: pd.DataFrame,
    *,
    year: int,
    skip_years: dict[str, set[int]],
) -> list[dict[str, Any]]:
    reports = []
    for variable, years in skip_years.items():
        if year not in years:
            continue
        source_column_present = variable in frame.columns
        if not source_column_present:
            frame[variable] = pd.NA
        frame[variable] = pd.Series(pd.NA, index=frame.index, dtype="object")
        reports.append(
            {
                "variable": variable,
                "year": int(year),
                "action": "set_missing",
                "n_rows": int(len(frame)),
                "source_column_present": bool(source_column_present),
            }
        )
    return reports


def _harmonized_variable_dictionary(variable_dictionary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variable_name, description, variable_type in [
        (HARMONIZATION_IS_NHANES, "NHANES 데이터 여부", "categorical"),
        (HARMONIZATION_KNHANES_YEAR, "KNHANES 조사연도", "categorical"),
        (HARMONIZATION_NHANES_YEAR, "NHANES 조사주기", "categorical"),
        (HARMONIZATION_IDENTIFIER, "harmonized 통합 개인 식별자", "identifier"),
    ]:
        row = {column: "" for column in variable_dictionary.columns}
        row.update(
            {
                "variable_name": variable_name,
                "group": "0. Harmonization",
                "questionnaire_number": "",
                "variable_description": description,
                "variable_type": variable_type,
            }
        )
        rows.append(row)
    return pd.concat([pd.DataFrame(rows), variable_dictionary], ignore_index=True, sort=False)


def _harmonized_value_dictionary(
    value_dictionary: pd.DataFrame,
    years: list[int],
) -> pd.DataFrame:
    rows = []
    for variable_name, variable_type, value, description in [
        (HARMONIZATION_IS_NHANES, "categorical", 1, "예"),
        (HARMONIZATION_IS_NHANES, "categorical", 2, "아니오"),
        (HARMONIZATION_IS_NHANES, "categorical", 9, "모름, 무응답"),
        *[
            (HARMONIZATION_KNHANES_YEAR, "categorical", int(year), str(year))
            for year in sorted(set(years))
        ],
        (HARMONIZATION_KNHANES_YEAR, "categorical", 8888, "비해당 (nhanes 데이터)"),
        (HARMONIZATION_KNHANES_YEAR, "categorical", 9999, "모름, 무응답"),
        (
            HARMONIZATION_NHANES_YEAR,
            "categorical",
            "2017-2020_prepandemic",
            "2017-2020_prepandemic",
        ),
        (HARMONIZATION_NHANES_YEAR, "categorical", 2023, "2021-2023"),
        (HARMONIZATION_NHANES_YEAR, "categorical", 8888, "비해당 (knhanes 데이터)"),
        (HARMONIZATION_NHANES_YEAR, "categorical", 9999, "모름, 무응답"),
    ]:
        row = {column: "" for column in value_dictionary.columns}
        row.update(
            {
                "variable_name": variable_name,
                "variable_type": variable_type,
                "value": value,
                "value_description": description,
            }
        )
        rows.append(row)
    return pd.concat([pd.DataFrame(rows), value_dictionary], ignore_index=True, sort=False)


def _build_info(
    *,
    harmonized: pd.DataFrame,
    raw_files: list[KnhanesRawFile],
    raw_datasets: list[RawDataset],
    variable_dictionary_path: Path,
    value_dictionary_path: Path,
    skip_years_path: Path,
    data_path: Path,
    info_path: Path,
    variable_dictionary_output_path: Path,
    value_dictionary_output_path: Path,
    skip_report: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "harmonization_scope": "knhanes_only",
        "harmonization_basis": "latest_knhanes_2022_2024_column_names_when_available",
        "data_path": str(data_path),
        "variable_dictionary_path": str(variable_dictionary_output_path),
        "value_dictionary_path": str(value_dictionary_output_path),
        "source_variable_dictionary_path": str(variable_dictionary_path),
        "source_value_dictionary_path": str(value_dictionary_path),
        "source_skip_years_path": str(skip_years_path),
        "outputs": [
            str(data_path),
            str(info_path),
            str(variable_dictionary_output_path),
            str(value_dictionary_output_path),
        ],
        "n_rows": int(len(harmonized)),
        "n_columns": int(len(harmonized.columns)),
        "harmonization_columns": {
            HARMONIZATION_IS_NHANES: {
                "value_for_knhanes": 2,
                "classes": {"1": "yes", "2": "no", "9": "unknown_no_response"},
            },
            HARMONIZATION_KNHANES_YEAR: {
                "classes": [int(raw_file.year) for raw_file in raw_files] + [8888, 9999],
                "not_applicable_nhanes": 8888,
                "unknown_no_response": 9999,
            },
            HARMONIZATION_NHANES_YEAR: {
                "value_for_knhanes": 8888,
                "classes": {
                    "2020_pre_pandemic": "2017-2020_prepandemic",
                    "2023": "2021-2023",
                    "8888": "not_applicable_knhanes",
                    "9999": "unknown_no_response",
                },
            },
            HARMONIZATION_IDENTIFIER: {
                "format_for_knhanes": "knhanes-{year}-{ID}",
                "format_for_nhanes": "nhanes-{year}-{SEQN}",
            },
        },
        "n_unique_identifiers": int(harmonized[HARMONIZATION_IDENTIFIER].nunique()),
        "raw_files": [
            {
                "year": int(raw_file.year),
                "path": str(raw_file.path),
                "n_rows": int(dataset.data.shape[0]),
                "n_columns": int(dataset.data.shape[1]),
            }
            for raw_file, dataset in zip(raw_files, raw_datasets, strict=True)
        ],
        "skip_years_applied_rows": int(len(skip_report)),
        "skip_years_applied_cells": int(skip_report["n_rows"].sum()) if not skip_report.empty else 0,
        "skip_years_applied": (
            skip_report.to_dict(orient="records") if not skip_report.empty else []
        ),
        "skip_years_policy": "set_missing",
    }


if __name__ == "__main__":
    main()
