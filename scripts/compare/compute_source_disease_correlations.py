"""Compute source-variable correlations with disease indicator labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ddpm_knhanes.data.splits import make_train_validation_split_indices


DEFAULT_DISEASES = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = _load_metadata(Path(args.metadata_path))
    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    source = _load_source_bundle(
        dataset_root=Path(args.dataset_root),
        source_datasets=args.source_datasets,
        split=args.split,
        target_dataset=args.target_dataset,
    )
    details = _compute_correlations(
        source=source,
        labels=labels,
        metadata=metadata,
        diseases=args.diseases,
        method=args.method,
        categorical_metric=args.categorical_metric,
        min_valid=args.min_valid,
        min_category_count=args.min_category_count,
    )
    if details.empty:
        raise ValueError("No source-variable correlations were computed.")

    stem = (
        f"source_disease_correlations_{args.split}_{args.method}"
        f"_cat_{args.categorical_metric}"
    )
    details_path = output_dir / f"{stem}_long.csv"
    signed_path = output_dir / f"{stem}_signed.csv"
    abs_path = output_dir / f"{stem}_abs.csv"

    details.to_csv(details_path, index=False)
    _wide(details, value_column="signed_correlation", diseases=args.diseases).to_csv(
        signed_path,
        index=False,
    )
    _wide(details, value_column="abs_correlation", diseases=args.diseases).to_csv(
        abs_path,
        index=False,
    )

    print(f"source rows: {len(source.values)}")
    print(f"source variables: {len(source.variable_info)}")
    print(f"diseases: {','.join(args.diseases)}")
    print(f"saved details: {details_path}")
    print(f"saved signed matrix: {signed_path}")
    print(f"saved abs matrix: {abs_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--dataset-root", default="datasets/preprocessed/plain")
    parser.add_argument("--source-datasets", nargs="+", default=["questionnaire", "dietary"])
    parser.add_argument("--target-dataset", default="disease_indicator")
    parser.add_argument("--split", choices=["train", "valid", "test", "all"], default="train")
    parser.add_argument("--diseases", nargs="+", default=list(DEFAULT_DISEASES))
    parser.add_argument("--method", choices=["pearson", "spearman"], default="pearson")
    parser.add_argument(
        "--categorical-metric",
        choices=["cramers_v", "max_abs_category_dummy_pearson"],
        default="cramers_v",
        help=(
            "Association metric for categorical source variables. Cramer's V is "
            "unsigned and uses the whole contingency table."
        ),
    )
    parser.add_argument("--min-valid", type=int, default=30)
    parser.add_argument("--min-category-count", type=int, default=30)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


class SourceBundle:
    def __init__(
        self,
        *,
        values: pd.DataFrame,
        masks: pd.DataFrame,
        row_ids: np.ndarray,
        variable_info: pd.DataFrame,
    ) -> None:
        self.values = values
        self.masks = masks
        self.row_ids = row_ids
        self.variable_info = variable_info


def _load_source_bundle(
    *,
    dataset_root: Path,
    source_datasets: list[str],
    split: str,
    target_dataset: str,
) -> SourceBundle:
    splits = ["train", "valid", "test"] if split == "all" else [split]
    value_frames = []
    mask_frames = []
    row_ids = []
    variable_info = _source_variable_info(dataset_root, source_datasets)
    keep_columns = variable_info["variable"].tolist()
    for split_name in splits:
        value_frames.append(
            _load_source_frames(
                dataset_root=dataset_root,
                source_datasets=source_datasets,
                split=split_name,
                suffix=".parquet",
                keep_columns=keep_columns,
            )
        )
        mask_frames.append(
            _load_source_frames(
                dataset_root=dataset_root,
                source_datasets=source_datasets,
                split=split_name,
                suffix="_valid_value_mask.parquet",
                keep_columns=keep_columns,
            )
        )
        row_ids.append(
            _split_row_ids(
                dataset_root=dataset_root,
                target_dataset=target_dataset,
                split=split_name,
            )
        )
    values = pd.concat(value_frames, ignore_index=True)
    masks = pd.concat(mask_frames, ignore_index=True)
    combined_row_ids = np.concatenate(row_ids)
    if len(values) != len(masks) or len(values) != len(combined_row_ids):
        raise ValueError("Source values, masks, and row_ids have inconsistent lengths.")
    return SourceBundle(
        values=values,
        masks=masks,
        row_ids=combined_row_ids,
        variable_info=variable_info,
    )


def _source_variable_info(dataset_root: Path, source_datasets: list[str]) -> pd.DataFrame:
    rows = []
    seen = set()
    for dataset in source_datasets:
        info_path = dataset_root / dataset / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"info.json not found: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for variable in info.get("numerical_features", []):
            if variable in seen:
                continue
            seen.add(variable)
            rows.append(
                {
                    "variable": variable,
                    "source_dataset": dataset,
                    "variable_type": "numerical",
                }
            )
        for variable in info.get("categorical_features", []):
            if variable in seen:
                continue
            seen.add(variable)
            rows.append(
                {
                    "variable": variable,
                    "source_dataset": dataset,
                    "variable_type": "categorical",
                }
            )
    return pd.DataFrame(rows)


def _load_source_frames(
    *,
    dataset_root: Path,
    source_datasets: list[str],
    split: str,
    suffix: str,
    keep_columns: list[str],
) -> pd.DataFrame:
    frames = []
    row_count: int | None = None
    used_columns: set[str] = set()
    for dataset in source_datasets:
        path = dataset_root / dataset / f"{split}{suffix}"
        if not path.exists():
            raise FileNotFoundError(f"Source file not found: {path}")
        frame = pd.read_parquet(path).reset_index(drop=True)
        if row_count is None:
            row_count = len(frame)
        elif len(frame) != row_count:
            raise ValueError(f"Source datasets have inconsistent rows at {path}.")
        columns = [
            column
            for column in keep_columns
            if column in frame.columns and column not in used_columns
        ]
        used_columns.update(columns)
        frames.append(frame[columns])
    return pd.concat(frames, axis=1)


def _split_row_ids(*, dataset_root: Path, target_dataset: str, split: str) -> np.ndarray:
    info_path = dataset_root / target_dataset / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    indices = make_train_validation_split_indices(
        n_rows=int(info["n_rows"]),
        train_ratio=float(info["train_ratio"]),
        validation_ratio=float(info["validation_ratio"]),
        test_ratio=float(info["test_ratio"]),
        seed=int(info["seed"]),
    )
    return indices["validation" if split == "valid" else split]


def _load_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "variable_name" not in frame.columns:
        raise ValueError(f"{path} is missing variable_name column.")
    return frame.set_index("variable_name", drop=False)


def _compute_correlations(
    *,
    source: SourceBundle,
    labels: pd.DataFrame,
    metadata: pd.DataFrame,
    diseases: list[str],
    method: str,
    categorical_metric: str,
    min_valid: int,
    min_category_count: int,
) -> pd.DataFrame:
    rows = []
    for variable_record in source.variable_info.to_dict("records"):
        variable = str(variable_record["variable"])
        description = _description(metadata, variable)
        values = source.values[variable]
        mask = source.masks[variable].astype(bool) & values.notna()
        for disease in diseases:
            if disease not in labels.columns:
                raise ValueError(f"{disease!r} not found in labels file.")
            y = labels.iloc[source.row_ids][disease].reset_index(drop=True)
            valid = mask & y.notna()
            x_valid = values.loc[valid]
            y_valid = y.loc[valid].astype(float)
            if str(variable_record["variable_type"]) == "numerical":
                result = _numerical_correlation(x_valid, y_valid, method=method)
            else:
                result = _categorical_correlation(
                    x_valid,
                    y_valid,
                    metric=categorical_metric,
                    min_category_count=min_category_count,
                )
            n_valid = int(len(y_valid))
            signed = result["signed_correlation"] if n_valid >= min_valid else np.nan
            rows.append(
                {
                    "variable": variable,
                    "source_dataset": variable_record["source_dataset"],
                    "variable_type": variable_record["variable_type"],
                    "description": description,
                    "disease": disease,
                    "method": result["method"] if n_valid >= min_valid else method,
                    "n_valid": n_valid,
                    "n_positive": int(y_valid.sum()) if n_valid else 0,
                    "positive_rate": float(y_valid.mean()) if n_valid else np.nan,
                    "signed_correlation": signed,
                    "abs_correlation": abs(signed) if pd.notna(signed) else np.nan,
                    "best_category": result.get("best_category", ""),
                    "best_category_count": result.get("best_category_count", np.nan),
                }
            )
    details = pd.DataFrame(rows)
    return details.sort_values(["variable", "disease"]).reset_index(drop=True)


def _numerical_correlation(
    x: pd.Series,
    y: pd.Series,
    *,
    method: str,
) -> dict[str, Any]:
    x_float = pd.to_numeric(x, errors="coerce")
    valid = x_float.notna() & y.notna()
    corr = _safe_corr(x_float.loc[valid], y.loc[valid], method=method)
    return {"signed_correlation": corr, "method": method}


def _categorical_correlation(
    x: pd.Series,
    y: pd.Series,
    *,
    metric: str,
    min_category_count: int,
) -> dict[str, Any]:
    if metric == "cramers_v":
        return _categorical_cramers_v(
            x,
            y,
            min_category_count=min_category_count,
        )
    if metric != "max_abs_category_dummy_pearson":
        raise ValueError(f"Unsupported categorical metric: {metric}")
    return _categorical_max_abs_dummy_corr(
        x,
        y,
        min_category_count=min_category_count,
    )


def _categorical_max_abs_dummy_corr(
    x: pd.Series,
    y: pd.Series,
    *,
    min_category_count: int,
) -> dict[str, Any]:
    best_corr = np.nan
    best_category = ""
    best_count = np.nan
    for category, count in x.value_counts(dropna=True).items():
        if int(count) < min_category_count:
            continue
        indicator = (x == category).astype(float)
        corr = _safe_corr(indicator, y, method="pearson")
        if pd.isna(corr):
            continue
        if pd.isna(best_corr) or abs(corr) > abs(best_corr):
            best_corr = corr
            best_category = str(category)
            best_count = int(count)
    return {
        "signed_correlation": best_corr,
        "method": "max_abs_category_dummy_pearson",
        "best_category": best_category,
        "best_category_count": best_count,
    }


def _categorical_cramers_v(
    x: pd.Series,
    y: pd.Series,
    *,
    min_category_count: int,
) -> dict[str, Any]:
    counts = x.value_counts(dropna=True)
    kept_categories = counts[counts >= min_category_count].index
    kept = x.isin(kept_categories) & y.notna()
    filtered_x = x.loc[kept]
    filtered_y = y.loc[kept].astype(int)
    if filtered_x.nunique(dropna=True) < 2 or filtered_y.nunique(dropna=True) < 2:
        value = np.nan
    else:
        table = pd.crosstab(filtered_x, filtered_y)
        observed = table.to_numpy(dtype=np.float64)
        n = observed.sum()
        if n <= 0:
            value = np.nan
        else:
            row_sums = observed.sum(axis=1, keepdims=True)
            col_sums = observed.sum(axis=0, keepdims=True)
            expected = row_sums @ col_sums / n
            valid_expected = expected > 0
            chi2 = np.sum(
                ((observed[valid_expected] - expected[valid_expected]) ** 2)
                / expected[valid_expected]
            )
            dof_scale = min(observed.shape[0] - 1, observed.shape[1] - 1)
            value = np.sqrt(chi2 / (n * dof_scale)) if dof_scale > 0 else np.nan
    return {
        "signed_correlation": float(value) if pd.notna(value) else np.nan,
        "method": "cramers_v",
        "best_category": "",
        "best_category_count": np.nan,
    }


def _safe_corr(x: pd.Series, y: pd.Series, *, method: str) -> float:
    if len(x) < 2:
        return np.nan
    if x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
        return np.nan
    if method == "spearman":
        x = x.rank(method="average")
        y = y.rank(method="average")
    return float(np.corrcoef(x.astype(float), y.astype(float))[0, 1])


def _description(metadata: pd.DataFrame, variable: str) -> str:
    if variable not in metadata.index:
        return ""
    for column in ("description", "variable_description", "label", "name"):
        if column in metadata.columns and pd.notna(metadata.loc[variable, column]):
            return str(metadata.loc[variable, column])
    return ""


def _wide(details: pd.DataFrame, *, value_column: str, diseases: list[str]) -> pd.DataFrame:
    index_columns = ["variable", "source_dataset", "variable_type", "description"]
    base = details[index_columns].drop_duplicates()
    pivot = details.pivot_table(
        index=index_columns,
        columns="disease",
        values=value_column,
        aggfunc="first",
    ).reset_index()
    wide = base.merge(pivot, on=index_columns, how="left")
    for disease in diseases:
        if disease not in wide.columns:
            wide[disease] = np.nan
    return wide[index_columns + diseases].sort_values(index_columns).reset_index(drop=True)


if __name__ == "__main__":
    main()
