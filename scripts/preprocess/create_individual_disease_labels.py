"""Create per-individual disease labels with strict complete-rule observability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ddpm_knhanes.preprocessing.pipeline import load_raw_datasets
from ddpm_knhanes.preprocessing.variables import load_metadata, load_skip_years

sys.path.append(str(Path(__file__).resolve().parents[2]))
from scripts.preprocess.label_diseases import (  # noqa: E402
    DEFAULT_YEARS,
    DISEASE_COLUMNS,
    Criterion,
    _anemia,
    _clean_variable,
    _egfr,
    _eq_code,
    _ge,
    _ge_code,
    _low_hdl,
    _required_variables,
    _summarize,
)


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_data = load_raw_datasets(
        [
            {
                "year": year,
                "path": Path(
                    args.data_path_template.format(
                        year=year,
                        year_short=str(year)[-2:],
                    )
                ),
            }
            for year in args.years
        ],
        sas_encoding=args.sas_encoding,
    )
    metadata = load_metadata(args.metadata_path)
    skip_years = load_skip_years(args.skip_years_path)

    frames = [
        _label_year_strict(
            raw=dataset.data,
            year=dataset.year,
            metadata=metadata,
            skip_years=skip_years,
            egfr_equation=args.egfr_equation,
            id_column=args.id_column,
        )
        for dataset in raw_data
    ]
    labels = pd.concat(frames, ignore_index=True, sort=False)

    parquet_path = output_dir / "individual_disease_labels.parquet"
    csv_path = output_dir / "individual_disease_labels.csv"
    summary_path = output_dir / "individual_disease_label_summary.csv"
    labels.to_parquet(parquet_path, index=False)
    labels.to_csv(csv_path, index=False)
    _summarize(labels).to_csv(summary_path, index=False)

    print(f"saved labels parquet: {parquet_path} shape={labels.shape}")
    print(f"saved labels csv: {csv_path}")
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
    parser.add_argument("--id-column", default="ID")
    parser.add_argument(
        "--egfr-equation",
        choices=["ckd-epi-2021", "ckd-epi-2009"],
        default="ckd-epi-2021",
    )
    return parser.parse_args()


def _label_year_strict(
    raw: pd.DataFrame,
    year: int,
    metadata: pd.DataFrame,
    skip_years: dict[str, set[int]],
    egfr_equation: str,
    id_column: str,
) -> pd.DataFrame:
    variables = {
        name: _clean_variable(raw, year, metadata, skip_years, name)
        for name in _required_variables()
    }
    labels = pd.DataFrame(
        {
            "year": pd.Series(year, index=raw.index, dtype="int64"),
            "individual_id": _read_id(raw, id_column),
        }
    )

    egfr = _egfr(
        creatinine=variables["HE_crea"],
        age=variables["age"],
        sex=variables["sex"],
        equation=egfr_equation,
    )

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
        label, observed_count = _combine_or_criteria_strict(criteria)
        labels[disease] = label
        labels[f"{disease}_observed_criteria"] = observed_count

    return labels.reset_index(drop=True)


def _read_id(raw: pd.DataFrame, id_column: str) -> pd.Series:
    lookup = {str(column).lower(): column for column in raw.columns}
    raw_column = lookup.get(id_column.lower())
    if raw_column is None:
        raise ValueError(f"Raw data is missing individual id column: {id_column}")
    return raw[raw_column].astype(str)


def _combine_or_criteria_strict(
    criteria: list[Criterion],
) -> tuple[pd.Series, pd.Series]:
    values = pd.concat([criterion.values.fillna(False) for criterion in criteria], axis=1)
    observed = pd.concat([criterion.observed for criterion in criteria], axis=1)
    observed_all = observed.all(axis=1)
    observed_count = observed.sum(axis=1).astype("int64")

    labels = pd.Series(pd.NA, index=values.index, dtype="Int64")
    labels.loc[observed_all & values.any(axis=1)] = 1
    labels.loc[observed_all & ~values.any(axis=1)] = 0
    return labels, observed_count


if __name__ == "__main__":
    main()
