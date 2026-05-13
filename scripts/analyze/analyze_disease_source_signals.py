"""Rank questionnaire/dietary source signals for disease labels.

Numerical features are ranked by absolute Pearson correlation by default.
Categorical features are ranked by Cramer's V against the binary disease label.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_TARGETS = (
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

    feature_info = _load_feature_info(args.feature_info_path)
    data = _load_split(args.dataset_dir, args.split)
    targets = args.targets or list(feature_info.get("targets", DEFAULT_TARGETS))
    numerical_features = list(feature_info["numerical_features"])
    categorical_features = list(feature_info["categorical_features"])

    summary_rows: list[dict[str, Any]] = []
    for target in targets:
        if target not in data.columns:
            raise ValueError(f"Target column not found in dataset: {target}")
        numerical = _rank_numerical_features(
            data=data,
            target=target,
            features=numerical_features,
            correlation=args.correlation,
            min_pairs=args.min_pairs,
        )
        categorical = _rank_categorical_features(
            data=data,
            target=target,
            features=categorical_features,
            min_pairs=args.min_pairs,
            min_category_count=args.min_category_count,
            missing_value=str(feature_info.get("categorical_missing_value", "__MISSING__")),
        )

        numerical_path = output_dir / f"{target}_numerical_signals.csv"
        categorical_path = output_dir / f"{target}_categorical_signals.csv"
        numerical.to_csv(numerical_path, index=False)
        categorical.to_csv(categorical_path, index=False)

        top_num = _top_row(numerical)
        top_cat = _top_row(categorical)
        summary_rows.append(
            {
                "target": target,
                "n_label": int(data[target].notna().sum()),
                "n_positive": int((data[target] == 1).sum()),
                "positive_rate": float((data[target] == 1).mean()),
                "top_numerical_feature": top_num.get("feature"),
                "top_numerical_score": top_num.get("abs_correlation"),
                "top_numerical_correlation": top_num.get("correlation"),
                "top_categorical_feature": top_cat.get("feature"),
                "top_categorical_score": top_cat.get("cramers_v"),
                "top_categorical_rate_gap": top_cat.get("max_rate_gap"),
                "top_categorical_high_category": top_cat.get("high_category"),
                "top_categorical_high_rate": top_cat.get("high_positive_rate"),
                "top_categorical_low_category": top_cat.get("low_category"),
                "top_categorical_low_rate": top_cat.get("low_positive_rate"),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"saved summary: {summary_path}")
    print(f"saved per-target rankings: {output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="datasets/preprocessed/disease")
    parser.add_argument("--feature-info-path", default="datasets/preprocessed/disease/feature_info.json")
    parser.add_argument(
        "--split",
        choices=["train", "valid", "test", "all"],
        default="train",
        help="Use train by default to avoid looking at held-out evaluation data.",
    )
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--output-dir", default="outputs/disease_source_signals")
    parser.add_argument("--correlation", choices=["pearson", "spearman"], default="pearson")
    parser.add_argument("--min-pairs", type=int, default=100)
    parser.add_argument(
        "--min-category-count",
        type=int,
        default=50,
        help="Categories below this support are collapsed into __RARE__ for Cramer's V.",
    )
    return parser.parse_args()


def _load_feature_info(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def _load_split(dataset_dir: str | Path, split: str) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    if split == "all":
        return pd.concat(
            [pd.read_parquet(dataset_dir / f"{name}.parquet") for name in ("train", "valid", "test")],
            ignore_index=True,
            sort=False,
        )
    return pd.read_parquet(dataset_dir / f"{split}.parquet")


def _rank_numerical_features(
    data: pd.DataFrame,
    target: str,
    features: list[str],
    correlation: str,
    min_pairs: int,
) -> pd.DataFrame:
    y = pd.to_numeric(data[target], errors="coerce")
    rows = []
    for feature in features:
        x = pd.to_numeric(data[feature], errors="coerce")
        valid = x.notna() & y.notna()
        n = int(valid.sum())
        if n < min_pairs:
            continue
        corr = x[valid].corr(y[valid], method=correlation)
        if pd.isna(corr):
            continue
        rows.append(
            {
                "target": target,
                "feature": feature,
                "correlation": float(corr),
                "abs_correlation": float(abs(corr)),
                "n_pairs": n,
                "feature_mean": float(x[valid].mean()),
                "feature_std": float(x[valid].std()),
                "positive_rate": float(y[valid].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["abs_correlation", "n_pairs"], ascending=[False, False]
    )


def _rank_categorical_features(
    data: pd.DataFrame,
    target: str,
    features: list[str],
    min_pairs: int,
    min_category_count: int,
    missing_value: str,
) -> pd.DataFrame:
    y = pd.to_numeric(data[target], errors="coerce")
    rows = []
    for feature in features:
        valid = y.notna()
        n = int(valid.sum())
        if n < min_pairs:
            continue
        x = data.loc[valid, feature].astype(str).fillna(missing_value)
        yv = y.loc[valid].astype(int)
        x_grouped = _collapse_rare_categories(x, min_category_count=min_category_count)
        cramers_v = _cramers_v(x_grouped, yv)
        category_stats = _category_rate_stats(x_grouped, yv)
        if category_stats.empty:
            continue
        high = category_stats.iloc[0]
        low = category_stats.sort_values(
            ["positive_rate", "n"], ascending=[True, False]
        ).iloc[0]
        base_rate = float(yv.mean())
        max_rate_gap = float(
            max(abs(float(high["positive_rate"]) - base_rate), abs(float(low["positive_rate"]) - base_rate))
        )
        rows.append(
            {
                "target": target,
                "feature": feature,
                "cramers_v": float(cramers_v),
                "max_rate_gap": max_rate_gap,
                "n_pairs": n,
                "n_categories": int(x.nunique(dropna=False)),
                "n_categories_after_rare_collapse": int(x_grouped.nunique(dropna=False)),
                "positive_rate": base_rate,
                "high_category": high["category"],
                "high_category_n": int(high["n"]),
                "high_positive_rate": float(high["positive_rate"]),
                "low_category": low["category"],
                "low_category_n": int(low["n"]),
                "low_positive_rate": float(low["positive_rate"]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cramers_v", "max_rate_gap", "n_pairs"], ascending=[False, False, False]
    )


def _collapse_rare_categories(x: pd.Series, min_category_count: int) -> pd.Series:
    if min_category_count <= 1:
        return x
    counts = x.value_counts(dropna=False)
    rare = set(counts[counts < min_category_count].index)
    return x.where(~x.isin(rare), "__RARE__")


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    observed = table.to_numpy(dtype=float)
    n = observed.sum()
    row_sum = observed.sum(axis=1, keepdims=True)
    col_sum = observed.sum(axis=0, keepdims=True)
    expected = row_sum @ col_sum / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((observed - expected) ** 2 / expected)
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    if denominator <= 0:
        return 0.0
    return float(np.sqrt(chi2 / denominator))


def _category_rate_stats(x: pd.Series, y: pd.Series) -> pd.DataFrame:
    stats = (
        pd.DataFrame({"category": x.astype(str), "target": y.astype(int)})
        .groupby("category", dropna=False)["target"]
        .agg(n="size", positive="sum", positive_rate="mean")
        .reset_index()
        .sort_values(["positive_rate", "n"], ascending=[False, False])
    )
    return stats


def _top_row(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {}
    return frame.iloc[0].to_dict()


if __name__ == "__main__":
    main()
