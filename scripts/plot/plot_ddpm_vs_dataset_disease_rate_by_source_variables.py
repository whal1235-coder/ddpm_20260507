"""Plot observed disease rates and DDPM disease probabilities by source variables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ddpm_knhanes.data.splits import make_train_validation_split_indices


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = _load_dataset_with_row_ids(
        dataset_dir=Path(args.dataset_dir),
        split=args.split,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
    )
    feature_info = _load_feature_info(args.feature_info_path)
    important = pd.read_csv(args.important_variables_path)
    categorical_features = set(feature_info["categorical_features"])
    predictions_root = Path(args.predictions_root)

    rows: list[dict[str, Any]] = []
    for disease, group in important.groupby("disease", sort=False):
        prediction_path = _prediction_path(predictions_root, str(disease))
        predictions = pd.read_csv(prediction_path)
        panels = []
        for item in group.sort_values("rank").itertuples(index=False):
            variable = str(item.variable)
            rank = int(item.rank)
            feature = _resolve_feature_name(variable, dataset.columns)
            is_categorical = feature in categorical_features
            frame = _build_plot_frame(
                dataset=dataset,
                predictions=predictions,
                disease=str(disease),
                feature=feature,
            )
            if frame.empty:
                continue
            panels.append(
                {
                    "frame": frame,
                    "variable": variable,
                    "feature": feature,
                    "rank": rank,
                    "is_categorical": is_categorical,
                }
            )
            rows.append(
                {
                    "disease": disease,
                    "variable": variable,
                    "feature": feature,
                    "rank": rank,
                    "split": args.split,
                    "n": int(len(frame)),
                    "feature_type": "categorical" if is_categorical else "numerical",
                    "observed_rate": float(frame["disease_label"].mean()),
                    "observed_variance": float(frame["disease_label"].var()),
                    "ddpm_probability_mean": float(frame["ddpm_probability"].mean()),
                    "ddpm_probability_variance": float(frame["ddpm_probability"].var()),
                    **_association_summary(frame, is_categorical),
                }
            )

        if not panels:
            continue
        output_path = output_dir / f"{disease}_ddpm_vs_dataset_by_important_sources.png"
        _plot_disease(
            panels=panels[:2],
            disease=str(disease),
            output_path=output_path,
            n_bins=args.n_bins,
            max_categories=args.max_categories,
        )
        for row in rows:
            if row["disease"] == disease:
                row["plot_path"] = str(output_path)
        print(f"saved {output_path} panels={len(panels[:2])}")

    summary = pd.DataFrame(rows)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"saved summary: {summary_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="datasets/preprocessed/disease")
    parser.add_argument(
        "--feature-info-path",
        default="datasets/preprocessed/disease/feature_info.json",
    )
    parser.add_argument(
        "--important-variables-path",
        default="configs/important_disease_source_variables.csv",
    )
    parser.add_argument(
        "--predictions-root",
        default="outputs/mlp_ddpm_disease_parallel/eval_num_samples_32_parallel/parts",
    )
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument(
        "--output-dir",
        default="outputs/data_analyse/ddpm_vs_dataset_disease_rate_by_source_variables",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--n-bins", type=int, default=12)
    parser.add_argument("--max-categories", type=int, default=12)
    return parser.parse_args()


def _load_dataset_with_row_ids(
    *,
    dataset_dir: Path,
    split: str,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> pd.DataFrame:
    split_file = "valid" if split == "valid" else split
    dataset = pd.read_parquet(dataset_dir / f"{split_file}.parquet").copy()
    n_rows = sum(
        len(pd.read_parquet(dataset_dir / f"{name}.parquet"))
        for name in ("train", "valid", "test")
    )
    split_indices = make_train_validation_split_indices(
        n_rows=n_rows,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    split_key = "validation" if split == "valid" else split
    row_ids = split_indices[split_key]
    if len(row_ids) != len(dataset):
        raise ValueError(
            f"{split} row id count mismatch: {len(row_ids)} != {len(dataset)}"
        )
    dataset["row_id"] = row_ids
    return dataset


def _load_feature_info(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def _resolve_feature_name(variable: str, columns: pd.Index) -> str:
    if variable in columns:
        return variable
    matches = [column for column in columns if str(column).endswith(f"__{variable}")]
    if not matches:
        raise ValueError(f"Could not find source feature for variable: {variable}")
    if len(matches) > 1:
        preferred = [
            column for column in matches if str(column).startswith("questionnaire__")
        ]
        if len(preferred) == 1:
            return preferred[0]
        raise ValueError(f"Ambiguous source feature for {variable}: {matches}")
    return matches[0]


def _prediction_path(predictions_root: Path, disease: str) -> Path:
    candidates = [
        predictions_root / disease / disease / "predictions.csv",
        predictions_root / disease / "predictions.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing DDPM predictions for {disease}: {candidates[0]}")


def _build_plot_frame(
    *,
    dataset: pd.DataFrame,
    predictions: pd.DataFrame,
    disease: str,
    feature: str,
) -> pd.DataFrame:
    source = dataset[["row_id", disease, feature]].rename(
        columns={disease: "disease_label", feature: "x"}
    )
    frame = predictions[["row_id", "disease_probability"]].merge(
        source,
        on="row_id",
        how="left",
        validate="one_to_one",
    )
    frame = frame.rename(columns={"disease_probability": "ddpm_probability"})
    frame["disease_label"] = pd.to_numeric(frame["disease_label"], errors="coerce")
    frame["ddpm_probability"] = pd.to_numeric(
        frame["ddpm_probability"],
        errors="coerce",
    )
    return frame.dropna(subset=["x", "disease_label", "ddpm_probability"])


def _plot_disease(
    *,
    panels: list[dict[str, Any]],
    disease: str,
    output_path: Path,
    n_bins: int,
    max_categories: int,
) -> None:
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(6.2 * len(panels), 4.8),
        dpi=180,
        squeeze=False,
    )
    for ax, panel in zip(axes[0], panels, strict=True):
        if panel["is_categorical"]:
            _plot_categorical(ax, panel["frame"], max_categories=max_categories)
        else:
            _plot_numerical(ax, panel["frame"], n_bins=n_bins)
        ax.set_xlabel(panel["feature"])
        ax.set_ylabel("disease rate / DDPM probability")
        ax.set_title(f"rank {panel['rank']}: {panel['variable']}")
        ax.grid(True, linewidth=0.4, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"{disease}: observed rate vs DDPM probability by source variables",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_numerical(ax: plt.Axes, frame: pd.DataFrame, n_bins: int) -> None:
    x = pd.to_numeric(frame["x"], errors="coerce")
    y_obs = pd.to_numeric(frame["disease_label"], errors="coerce")
    y_ddpm = pd.to_numeric(frame["ddpm_probability"], errors="coerce")
    valid = x.notna() & y_obs.notna() & y_ddpm.notna()
    if int(valid.sum()) < 2:
        return
    binned = pd.DataFrame(
        {"x": x.loc[valid], "observed": y_obs.loc[valid], "ddpm": y_ddpm.loc[valid]}
    )
    if binned["x"].nunique() < 2:
        return
    binned["_bin"] = pd.qcut(
        binned["x"],
        q=min(n_bins, binned["x"].nunique()),
        duplicates="drop",
    )
    stats = (
        binned.groupby("_bin", observed=True)
        .agg(
            x=("x", "mean"),
            observed=("observed", "mean"),
            observed_variance=("observed", "var"),
            ddpm=("ddpm", "mean"),
            ddpm_variance=("ddpm", "var"),
            n=("x", "size"),
        )
        .reset_index(drop=True)
    )
    _plot_error_line(
        ax,
        stats["x"].to_numpy(),
        stats["observed"].to_numpy(),
        stats["observed_variance"].fillna(0.0).to_numpy(),
        label="observed rate",
        color="#2f6fbb",
        ecolor="#8aaed8",
    )
    _plot_error_line(
        ax,
        stats["x"].to_numpy(),
        stats["ddpm"].to_numpy(),
        stats["ddpm_variance"].fillna(0.0).to_numpy(),
        label="DDPM probability",
        color="#d07a3f",
        ecolor="#d9a078",
    )
    _annotate_counts(ax, stats["x"].to_numpy(), stats["observed"].to_numpy(), stats["n"])
    ax.set_ylim(0.0, 1.0)
    ax.text(
        0.02,
        0.96,
        "points: bin mean\nbars: bin variance",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )


def _plot_error_line(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    variance: np.ndarray,
    *,
    label: str,
    color: str,
    ecolor: str,
) -> None:
    ax.errorbar(
        x,
        y,
        yerr=variance,
        color=color,
        ecolor=ecolor,
        marker="o",
        markersize=4,
        linewidth=1.8,
        elinewidth=1.1,
        capsize=3,
        label=label,
    )
    ax.fill_between(
        x,
        np.clip(y - variance, 0.0, 1.0),
        np.clip(y + variance, 0.0, 1.0),
        color=color,
        alpha=0.10,
        linewidth=0,
    )


def _plot_categorical(
    ax: plt.Axes,
    frame: pd.DataFrame,
    max_categories: int,
) -> None:
    values = _collapse_categories(frame["x"], max_categories=max_categories)
    plot_frame = pd.DataFrame(
        {
            "category": values.astype(str),
            "observed": pd.to_numeric(frame["disease_label"], errors="coerce"),
            "ddpm": pd.to_numeric(frame["ddpm_probability"], errors="coerce"),
        }
    ).dropna()
    stats = (
        plot_frame.groupby("category", dropna=False)
        .agg(
            observed=("observed", "mean"),
            observed_variance=("observed", "var"),
            ddpm=("ddpm", "mean"),
            ddpm_variance=("ddpm", "var"),
            n=("category", "size"),
        )
        .reset_index()
        .sort_values(["observed", "n"], ascending=[False, False])
    )
    x = np.arange(len(stats))
    width = 0.38
    ax.bar(
        x - width / 2,
        stats["observed"],
        width,
        yerr=stats["observed_variance"].fillna(0.0).to_numpy(),
        color="#2f6fbb",
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.1, "ecolor": "#234d7f", "capsize": 3},
        label="observed rate",
    )
    ax.bar(
        x + width / 2,
        stats["ddpm"],
        width,
        yerr=stats["ddpm_variance"].fillna(0.0).to_numpy(),
        color="#d07a3f",
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.1, "ecolor": "#7f4b2a", "capsize": 3},
        label="DDPM probability",
    )
    labels = [f"{row.category}\n(n={int(row.n)})" for row in stats.itertuples(index=False)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0.0, 1.0)
    ax.text(
        0.02,
        0.96,
        "bars: category mean\nerror: category variance",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )


def _collapse_categories(series: pd.Series, max_categories: int) -> pd.Series:
    values = series.astype(str).fillna("__MISSING__")
    counts = values.value_counts(dropna=False)
    keep = set(counts.head(max_categories).index)
    if len(counts) > max_categories:
        values = values.where(values.isin(keep), "__OTHER__")
    return values


def _annotate_counts(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    counts: pd.Series,
) -> None:
    for x_value, y_value, count in zip(x, y, counts, strict=True):
        ax.annotate(
            f"n={int(count)}",
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=6,
            color="#333333",
        )


def _association_summary(frame: pd.DataFrame, is_categorical: bool) -> dict[str, float]:
    observed = pd.to_numeric(frame["disease_label"], errors="coerce")
    ddpm = pd.to_numeric(frame["ddpm_probability"], errors="coerce")
    if is_categorical:
        codes = pd.Categorical(frame["x"].astype(str)).codes
        x = pd.Series(codes, index=frame.index).replace(-1, np.nan)
    else:
        x = pd.to_numeric(frame["x"], errors="coerce")
    valid = x.notna() & observed.notna() & ddpm.notna()
    if int(valid.sum()) < 2:
        return {
            "pearson_observed": float("nan"),
            "spearman_observed": float("nan"),
            "pearson_ddpm": float("nan"),
            "spearman_ddpm": float("nan"),
        }
    return {
        "pearson_observed": float(x[valid].corr(observed[valid], method="pearson")),
        "spearman_observed": float(x[valid].corr(observed[valid], method="spearman")),
        "pearson_ddpm": float(x[valid].corr(ddpm[valid], method="pearson")),
        "spearman_ddpm": float(x[valid].corr(ddpm[valid], method="spearman")),
    }


if __name__ == "__main__":
    main()
