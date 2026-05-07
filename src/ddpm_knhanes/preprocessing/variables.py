"""Variable selection and metadata helpers."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_TYPES = {"categorical", "numerical"}
KOREAN_WEEKDAY_ALIASES = {
    "월": "월요일",
    "화": "화요일",
    "수": "수요일",
    "목": "목요일",
    "금": "금요일",
    "토": "토요일",
    "일": "일요일",
}


def load_variable_names(path: str | Path) -> list[str]:
    """Load variable names from a plain-text variable list."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Variable list file not found: {path}")

    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def load_metadata(path: str | Path) -> pd.DataFrame:
    """Load preprocessing metadata."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    metadata = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required_columns = ["variable_name", "type", "classes", "flags", "bottom", "top"]
    missing = [column for column in required_columns if column not in metadata.columns]
    if missing:
        raise ValueError(f"Metadata file is missing columns: {missing}")

    metadata["variable_name"] = metadata["variable_name"].astype(str).str.strip()
    metadata["type"] = metadata["type"].astype(str).str.strip()
    return metadata


def load_skip_years(path: str | Path | None) -> dict[str, set[int]]:
    """Load skip-year rules as ``{variable_name: {year, ...}}``."""
    if path is None:
        return {}

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Skip years file not found: {path}")

    skip_years = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required_columns = ["column", "years"]
    missing = [column for column in required_columns if column not in skip_years.columns]
    if missing:
        raise ValueError(f"Skip years file is missing columns: {missing}")

    rules: dict[str, set[int]] = {}
    for row in skip_years.itertuples(index=False):
        column = str(row.column).strip()
        if not column:
            continue

        years = {
            int(year.strip())
            for year in str(row.years).split(",")
            if year.strip()
        }
        rules[column] = years

    return rules


def filter_supported_metadata(
    metadata: pd.DataFrame,
    variables: list[str],
) -> pd.DataFrame:
    """Return metadata for requested numerical/categorical variables in order."""
    duplicate_names = metadata.loc[
        metadata["variable_name"].duplicated(),
        "variable_name",
    ].tolist()
    if duplicate_names:
        raise ValueError(f"Metadata contains duplicate variables: {duplicate_names}")

    metadata_by_name = metadata.set_index("variable_name", drop=False)
    missing = [variable for variable in variables if variable not in metadata_by_name.index]
    if missing:
        raise ValueError(f"Metadata is missing requested variables: {missing}")

    rows = []
    for variable in variables:
        row = metadata_by_name.loc[variable]
        if str(row["type"]) in SUPPORTED_TYPES:
            rows.append(row)

    if not rows:
        return metadata.iloc[0:0].copy()

    return pd.DataFrame(rows).reset_index(drop=True)


def split_codes(value: Any) -> list[str]:
    """Split a comma-separated code list."""
    return [part.strip() for part in str(value or "").split(",") if part.strip()]


def normalize_code(value: Any) -> tuple[str, str] | None:
    """Normalize raw metadata/data codes so ``1`` and ``1.0`` compare equal."""
    value = decode_value(value)
    if isinstance(value, str):
        value = KOREAN_WEEKDAY_ALIASES.get(value.strip(), value)
    if pd.isna(value) or str(value).strip() == "":
        return None

    value = str(value).strip()
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return ("str", value)

    if parsed == parsed.to_integral_value():
        return ("num", str(parsed.to_integral_value()))
    return ("num", format(parsed.normalize(), "f").rstrip("0").rstrip("."))


def decode_value(value: Any) -> Any:
    """Decode SAS byte strings while leaving normal Python values unchanged."""
    if isinstance(value, bytes):
        for encoding in ("cp949", "euc-kr", "utf-8"):
            try:
                return value.decode(encoding)
            except UnicodeDecodeError:
                continue
        return value.decode("latin1")
    return value
