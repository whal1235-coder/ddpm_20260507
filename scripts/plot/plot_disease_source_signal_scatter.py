"""Plot top source-signal disease-rate panels for disease labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SIGNALS = {
    "diabetes": ("questionnaire__BS6_2_1", "dietary__N_DIET_WHY"),
    "hypertension": ("questionnaire__LW_ms_a", "questionnaire__fam_rela"),
    "dyslipidemia": ("questionnaire__AC3_1_02", "questionnaire__BO1"),
    "liver_disease": ("questionnaire__BS10_3", "questionnaire__BO1"),
    "hepatitis_b": ("questionnaire__LW_wh_a", "questionnaire__fam_rela"),
    "hepatitis_c": ("questionnaire__LW_wh_a", "questionnaire__fam_rela"),
    "kidney_disease": ("questionnaire__LW_br_ch", "questionnaire__npins"),
    "anemia": ("questionnaire__LQ_LF_S", "questionnaire__LW_ms"),
}


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_split(args.dataset_dir, args.split)

    for disease, (num_feature, cat_feature) in SIGNALS.items():
        plot_data = data[[disease, num_feature, cat_feature]].copy()
        plot_data[disease] = pd.to_numeric(plot_data[disease], errors="coerce")
        plot_data[num_feature] = pd.to_numeric(plot_data[num_feature], errors="coerce")
        plot_data = plot_data.dropna(subset=[disease, num_feature])
        if args.max_points and len(plot_data) > args.max_points:
            plot_data = plot_data.sample(args.max_points, random_state=args.seed)

        path = output_dir / f"{disease}_rate_by_signal.png"
        _plot_one(
            data=plot_data,
            disease=disease,
            num_feature=num_feature,
            cat_feature=cat_feature,
            n_bins=args.n_bins,
            output_path=path,
        )
        print(f"saved {path} n={len(plot_data)}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="datasets/preprocessed/disease")
    parser.add_argument(
        "--split",
        choices=["train", "valid", "test", "all"],
        default="train",
    )
    parser.add_argument("--output-dir", default="outputs/disease_source_signals/scatter")
    parser.add_argument("--max-points", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bins", type=int, default=12)
    return parser.parse_args()


def _load_split(dataset_dir: str | Path, split: str) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    if split == "all":
        return pd.concat(
            [pd.read_parquet(dataset_dir / f"{name}.parquet") for name in ("train", "valid", "test")],
            ignore_index=True,
            sort=False,
        )
    return pd.read_parquet(dataset_dir / f"{split}.parquet")


def _plot_one(
    data: pd.DataFrame,
    disease: str,
    num_feature: str,
    cat_feature: str,
    n_bins: int,
    output_path: Path,
) -> None:
    data = data.copy()
    data["_plot_category"] = _collapsed_categories(data[cat_feature])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
        dpi=180,
        gridspec_kw={"width_ratios": [1.2, 1.0]},
    )
    _plot_numerical_rate(
        ax=axes[0],
        data=data,
        disease=disease,
        num_feature=num_feature,
        n_bins=n_bins,
    )
    _plot_categorical_rate(
        ax=axes[1],
        data=data,
        disease=disease,
        cat_feature=cat_feature,
    )

    fig.suptitle(f"{disease}: mean disease rate by source signal", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_numerical_rate(
    ax: plt.Axes,
    data: pd.DataFrame,
    disease: str,
    num_feature: str,
    n_bins: int,
) -> None:
    frame = data[[disease, num_feature]].dropna()
    frame["_bin"] = pd.qcut(
        frame[num_feature],
        q=min(n_bins, frame[num_feature].nunique()),
        duplicates="drop",
    )
    stats = (
        frame.groupby("_bin", observed=True)
        .agg(
            x=(num_feature, "mean"),
            disease_rate=(disease, "mean"),
            n=(disease, "size"),
        )
        .reset_index(drop=True)
    )
    ax.plot(stats["x"], stats["disease_rate"], color="#2f6fbb", linewidth=1.8)
    ax.scatter(
        stats["x"],
        stats["disease_rate"],
        s=np.clip(stats["n"] / stats["n"].max() * 90, 25, 90),
        color="#2f6fbb",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xlabel(num_feature)
    ax.set_ylabel("mean disease rate")
    ax.set_title("Numerical signal")
    ax.grid(True, linewidth=0.4, alpha=0.25)


def _plot_categorical_rate(
    ax: plt.Axes,
    data: pd.DataFrame,
    disease: str,
    cat_feature: str,
) -> None:
    stats = (
        data.groupby("_plot_category", dropna=False)[disease]
        .agg(disease_rate="mean", n="size")
        .reset_index()
        .sort_values("disease_rate", ascending=False)
    )
    labels = [
        f"{category}\n(n={int(n)})"
        for category, n in zip(stats["_plot_category"], stats["n"], strict=True)
    ]
    x = np.arange(len(stats))
    ax.bar(x, stats["disease_rate"], color="#d07a3f", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel(cat_feature)
    ax.set_ylabel("mean disease rate")
    ax.set_title("Categorical signal")
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.25)


def _collapsed_categories(series: pd.Series, max_categories: int = 10) -> pd.Series:
    values = series.astype(str).fillna("__MISSING__")
    counts = values.value_counts(dropna=False)
    categories = set(counts.head(max_categories).index)
    if len(counts) > max_categories:
        values = values.where(values.isin(categories), "__OTHER__")
    return values.astype(str)


if __name__ == "__main__":
    main()
