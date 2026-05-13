"""Plot DDPM disease probabilities against selected source variables."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from ddpm_knhanes.data.splits import make_train_validation_split_indices


def main() -> None:
    args = _parse_args()
    _configure_font(args.font_path)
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
        predictions = pd.read_csv(_prediction_path(predictions_root, str(disease)))
        panels = []
        for item in group.sort_values("rank").itertuples(index=False):
            variable = str(item.variable)
            rank = int(item.rank)
            description = _optional_text(item, "description", default=variable)
            feature = _resolve_feature_name(variable, dataset.columns)
            is_categorical = feature in categorical_features
            frame = _build_plot_frame(
                dataset=dataset,
                predictions=predictions,
                feature=feature,
            )
            if frame.empty:
                continue
            panels.append(
                {
                    "frame": frame,
                    "variable": variable,
                    "description": description,
                    "feature": feature,
                    "rank": rank,
                    "is_categorical": is_categorical,
                }
            )
            rows.append(
                {
                    "disease": disease,
                    "variable": variable,
                    "description": description,
                    "feature": feature,
                    "rank": rank,
                    "split": args.split,
                    "n": int(len(frame)),
                    "feature_type": "categorical" if is_categorical else "numerical",
                    "probability_mean": float(frame["disease_probability"].mean()),
                    "probability_variance": float(frame["disease_probability"].var()),
                    **_association_summary(frame, is_categorical),
                }
            )

        if not panels:
            continue
        output_path = output_dir / f"{disease}_ddpm_probability_by_important_sources.png"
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
        default="outputs/data_analyse/ddpm_disease_probability_by_source_variables",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--n-bins", type=int, default=12)
    parser.add_argument("--max-categories", type=int, default=12)
    parser.add_argument("--font-path", default="assets/fonts/NanumGothic-Regular.ttf")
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


def _configure_font(font_path: str | Path | None) -> None:
    if not font_path:
        return
    path = Path(font_path)
    if not path.exists():
        return
    font_manager.fontManager.addfont(str(path))
    font_name = font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


def _optional_text(item: Any, name: str, *, default: str) -> str:
    value = getattr(item, name, default)
    if pd.isna(value):
        return default
    text = str(value).strip()
    return text if text else default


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
    feature: str,
) -> pd.DataFrame:
    source = dataset[["row_id", feature]].rename(columns={feature: "x"})
    frame = predictions[["row_id", "disease_probability"]].merge(
        source,
        on="row_id",
        how="left",
        validate="one_to_one",
    )
    frame["disease_probability"] = pd.to_numeric(
        frame["disease_probability"],
        errors="coerce",
    )
    return frame.dropna(subset=["x", "disease_probability"])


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
        ax.set_ylabel("DDPM disease probability")
        title = f"rank {panel['rank']}: {panel['description']} ({panel['variable']})"
        ax.set_title(textwrap.fill(title, width=34))
        ax.grid(True, linewidth=0.4, alpha=0.25)

    fig.suptitle(
        f"{disease}: DDPM probability mean and variance by source variables",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_numerical(ax: plt.Axes, frame: pd.DataFrame, n_bins: int) -> None:
    x = pd.to_numeric(frame["x"], errors="coerce")
    y = pd.to_numeric(frame["disease_probability"], errors="coerce")
    valid = x.notna() & y.notna()
    x = x.loc[valid]
    y = y.loc[valid]
    if x.nunique() < 2:
        return
    binned = pd.DataFrame({"x": x, "y": y})
    binned["_bin"] = pd.qcut(
        binned["x"],
        q=min(n_bins, binned["x"].nunique()),
        duplicates="drop",
    )
    stats = (
        binned.groupby("_bin", observed=True)
        .agg(x=("x", "mean"), y=("y", "mean"), variance=("y", "var"), n=("y", "size"))
        .reset_index(drop=True)
    )
    variance = stats["variance"].fillna(0.0).to_numpy()
    ax.errorbar(
        stats["x"].to_numpy(),
        stats["y"].to_numpy(),
        yerr=variance,
        color="#2f6fbb",
        ecolor="#8aaed8",
        marker="o",
        markersize=4,
        linewidth=1.8,
        elinewidth=1.1,
        capsize=3,
    )
    ax.fill_between(
        stats["x"].to_numpy(),
        np.clip(stats["y"].to_numpy() - variance, 0.0, 1.0),
        np.clip(stats["y"].to_numpy() + variance, 0.0, 1.0),
        color="#2f6fbb",
        alpha=0.12,
        linewidth=0,
    )
    _annotate_counts(ax, stats["x"].to_numpy(), stats["y"].to_numpy(), stats["n"])
    ax.set_ylim(0.0, 1.0)
    ax.text(
        0.02,
        0.96,
        "points: bin mean\nbars: bin variance",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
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
            "y": pd.to_numeric(frame["disease_probability"], errors="coerce"),
        }
    ).dropna()
    stats = (
        plot_frame.groupby("category", dropna=False)
        .agg(y=("y", "mean"), variance=("y", "var"), n=("y", "size"))
        .reset_index()
        .sort_values(["y", "n"], ascending=[False, False])
    )
    x = np.arange(len(stats))
    ax.bar(
        x,
        stats["y"],
        yerr=stats["variance"].fillna(0.0).to_numpy(),
        color="#d07a3f",
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.1, "ecolor": "#7f4b2a", "capsize": 3},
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
    y = pd.to_numeric(frame["disease_probability"], errors="coerce")
    if is_categorical:
        codes = pd.Categorical(frame["x"].astype(str)).codes
        x = pd.Series(codes, index=frame.index).replace(-1, np.nan)
    else:
        x = pd.to_numeric(frame["x"], errors="coerce")
    valid = x.notna() & y.notna()
    if int(valid.sum()) < 2:
        return {"pearson_probability": float("nan"), "spearman_probability": float("nan")}
    return {
        "pearson_probability": float(x[valid].corr(y[valid], method="pearson")),
        "spearman_probability": float(x[valid].corr(y[valid], method="spearman")),
    }


if __name__ == "__main__":
    main()
