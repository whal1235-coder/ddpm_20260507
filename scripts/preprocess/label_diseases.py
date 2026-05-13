"""Create disease labels from KNHANES raw measurements."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ddpm_knhanes.preprocessing.pipeline import load_raw_datasets
from ddpm_knhanes.preprocessing.variables import (
    load_metadata,
    load_skip_years,
    normalize_code,
    split_codes,
)


DEFAULT_YEARS = tuple(range(2013, 2025))
DISEASE_COLUMNS = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)


@dataclass(frozen=True)
class Variable:
    values: pd.Series
    observed: pd.Series


@dataclass(frozen=True)
class Criterion:
    values: pd.Series
    observed: pd.Series


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
    metadata = load_metadata(args.metadata_path)
    skip_years = load_skip_years(args.skip_years_path)

    yearly_labels = [
        _label_year(
            raw=dataset.data,
            year=dataset.year,
            metadata=metadata,
            skip_years=skip_years,
            egfr_equation=args.egfr_equation,
            negative_policy=args.negative_policy,
        )
        for dataset in raw_data
    ]
    labels = pd.concat(yearly_labels, ignore_index=True, sort=False)

    output_path = output_dir / "disease_labels.parquet"
    summary_path = output_dir / "disease_label_summary.csv"
    labels.to_parquet(output_path, index=False)
    _summarize(labels).to_csv(summary_path, index=False)

    print(f"saved labels: {output_path} shape={labels.shape}")
    print(f"saved summary: {summary_path}")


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
    parser.add_argument("--output-dir", default="datasets/derived")
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument(
        "--negative-policy",
        choices=["complete", "any-observed"],
        default="any-observed",
        help=(
            "any-observed: label 0 when at least one criterion is observed and none is positive. "
            "complete: label 0 only when every criterion for that disease is observed."
        ),
    )
    parser.add_argument(
        "--egfr-equation",
        choices=["ckd-epi-2021", "ckd-epi-2009"],
        default="ckd-epi-2021",
    )
    return parser.parse_args()


def _label_year(
    raw: pd.DataFrame,
    year: int,
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
    egfr_equation: str,
    negative_policy: str,
) -> pd.DataFrame:
    variables = {
        name: _clean_variable(raw, year, metadata, skip_years, name)
        for name in _required_variables()
    }

    labels = pd.DataFrame(
        {
            "year": pd.Series(year, index=raw.index, dtype="int64"),
        }
    )
    egfr = _egfr(
        creatinine=variables["HE_crea"],
        age=variables["age"],
        sex=variables["sex"],
        equation=egfr_equation,
    )
    labels["egfr"] = egfr.values
    labels["egfr_observed"] = egfr.observed.astype("int64")

    disease_criteria = {
        "diabetes": [
            _ge(variables["HE_glu"], 126.0),
            _ge(variables["HE_HbA1c"], 6.5),
        ],
        "hypertension": [
            _ge(variables["HE_sbp"], 140.0),
            _ge(variables["HE_dbp"], 90.0),
        ],
        "dyslipidemia": [
            _ge(variables["HE_chol"], 240.0),
            _ge(variables["HE_TG"], 200.0),
            _low_hdl(variables["HE_HDL_st2"], variables["sex"]),
        ],
        "liver_disease": [
            _ge(variables["HE_ast"], 40.0),
            _ge(variables["HE_alt"], 40.0),
        ],
        "hepatitis_b": [
            _eq_code(variables["HE_hepaB"], "1"),
        ],
        "hepatitis_c": [
            _eq_code(variables["HE_hepaC"], "1"),
        ],
        "kidney_disease": [
            Criterion(values=egfr.values < 60.0, observed=egfr.observed),
            _ge_code(variables["HE_Upro"], "3"),
        ],
        "anemia": [
            _anemia(variables["HE_HB"], variables["sex"]),
        ],
    }

    for disease, criteria in disease_criteria.items():
        label, observed_count = _combine_or_criteria(criteria, negative_policy)
        labels[disease] = label
        labels[f"{disease}_observed_criteria"] = observed_count

    return labels.reset_index(drop=True)


def _required_variables() -> list[str]:
    return [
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
        "age",
        "sex",
    ]


def _clean_variable(
    raw: pd.DataFrame,
    year: int,
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
    variable_name: str,
) -> Variable:
    metadata_by_name = metadata.set_index("variable_name", drop=False)
    if variable_name not in metadata_by_name.index:
        raise ValueError(f"Missing metadata for variable: {variable_name}")

    row = metadata_by_name.loc[variable_name]
    raw_lookup = {str(column).lower(): column for column in raw.columns}
    raw_column = raw_lookup.get(variable_name.lower())
    skipped = year in skip_years.get(variable_name, set())
    if raw_column is None or skipped:
        series = pd.Series(pd.NA, index=raw.index)
    else:
        series = raw[raw_column]

    flags = {
        code
        for flag in split_codes(row["flags"])
        if (code := normalize_code(flag)) is not None
    }
    normalized = series.map(normalize_code)
    observed = ~(normalized.isna() | normalized.isin(flags))

    if row["type"] == "numerical":
        values = pd.to_numeric(series, errors="coerce")
        observed = observed & values.notna()
        return Variable(values=values.where(observed), observed=observed)
    if row["type"] == "categorical":
        values = normalized.where(observed)
        return Variable(values=values, observed=observed)

    raise ValueError(f"Unsupported variable type: {variable_name}={row['type']}")


def _ge(variable: Variable, threshold: float) -> Criterion:
    return Criterion(values=variable.values >= threshold, observed=variable.observed)


def _eq_code(variable: Variable, code: str) -> Criterion:
    target = normalize_code(code)
    return Criterion(values=variable.values == target, observed=variable.observed)


def _ge_code(variable: Variable, code: str) -> Criterion:
    threshold = normalize_code(code)
    if threshold is None or threshold[0] != "num":
        raise ValueError(f"Expected numeric categorical threshold: {code}")
    values = variable.values.map(_code_to_float) >= float(threshold[1])
    return Criterion(values=values, observed=variable.observed)


def _code_to_float(code: object) -> float:
    if not isinstance(code, tuple) or len(code) != 2 or code[0] != "num":
        return np.nan
    return float(code[1])


def _low_hdl(hdl: Variable, sex: Variable) -> Criterion:
    male = sex.values == normalize_code("1")
    female = sex.values == normalize_code("2")
    observed = hdl.observed & sex.observed & (male | female)
    values = ((male & (hdl.values < 40.0)) | (female & (hdl.values < 50.0)))
    return Criterion(values=values, observed=observed)


def _anemia(hemoglobin: Variable, sex: Variable) -> Criterion:
    male = sex.values == normalize_code("1")
    female = sex.values == normalize_code("2")
    observed = hemoglobin.observed & sex.observed & (male | female)
    values = ((male & (hemoglobin.values < 13.0)) | (female & (hemoglobin.values < 12.0)))
    return Criterion(values=values, observed=observed)


def _egfr(
    creatinine: Variable,
    age: Variable,
    sex: Variable,
    equation: str,
) -> Variable:
    male = sex.values == normalize_code("1")
    female = sex.values == normalize_code("2")
    observed = creatinine.observed & age.observed & sex.observed & (male | female)
    scr = creatinine.values.astype("float64")
    age_values = age.values.astype("float64")

    if equation == "ckd-epi-2021":
        kappa = pd.Series(np.where(female, 0.7, 0.9), index=scr.index)
        alpha = pd.Series(np.where(female, -0.241, -0.302), index=scr.index)
        sex_factor = pd.Series(np.where(female, 1.012, 1.0), index=scr.index)
        values = (
            142.0
            * np.minimum(scr / kappa, 1.0) ** alpha
            * np.maximum(scr / kappa, 1.0) ** -1.200
            * 0.9938 ** age_values
            * sex_factor
        )
    elif equation == "ckd-epi-2009":
        kappa = pd.Series(np.where(female, 0.7, 0.9), index=scr.index)
        alpha = pd.Series(np.where(female, -0.329, -0.411), index=scr.index)
        sex_factor = pd.Series(np.where(female, 1.018, 1.0), index=scr.index)
        values = (
            141.0
            * np.minimum(scr / kappa, 1.0) ** alpha
            * np.maximum(scr / kappa, 1.0) ** -1.209
            * 0.993 ** age_values
            * sex_factor
        )
    else:
        raise ValueError(f"Unsupported eGFR equation: {equation}")

    return Variable(values=values.where(observed), observed=observed)


def _combine_or_criteria(
    criteria: list[Criterion],
    negative_policy: str,
) -> tuple[pd.Series, pd.Series]:
    values = pd.concat([criterion.values.fillna(False) for criterion in criteria], axis=1)
    observed = pd.concat([criterion.observed for criterion in criteria], axis=1)
    positive = values.any(axis=1)
    observed_count = observed.sum(axis=1).astype("int64")

    if negative_policy == "complete":
        negative = (~positive) & observed.all(axis=1)
    elif negative_policy == "any-observed":
        negative = (~positive) & observed.any(axis=1)
    else:
        raise ValueError(f"Unsupported negative policy: {negative_policy}")

    labels = pd.Series(pd.NA, index=positive.index, dtype="Int64")
    labels.loc[positive] = 1
    labels.loc[negative] = 0
    return labels, observed_count


def _summarize(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for disease in DISEASE_COLUMNS:
        series = labels[disease]
        known = series.notna()
        positive = series.eq(1)
        rows.append(
            {
                "disease": disease,
                "n_total": int(len(series)),
                "n_known": int(known.sum()),
                "n_positive": int(positive.sum()),
                "positive_rate_among_known": (
                    float(positive.sum() / known.sum()) if known.any() else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
