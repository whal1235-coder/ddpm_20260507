"""Plot CatBoost disease probabilities against selected source variables."""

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


def main() -> None:
    args = _parse_args()
    _configure_font(args.font_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = _load_dataset(args.dataset_dir, args.split)
    feature_info = _load_feature_info(args.feature_info_path)
    important = pd.read_csv(args.important_variables_path)
    predictions_dir = Path(args.predictions_dir)
    categorical_features = set(feature_info["categorical_features"])

    rows: list[dict[str, Any]] = []
    for disease, group in important.groupby("disease", sort=False):
        panels = []
        for item in group.sort_values("rank").itertuples(index=False):
            variable = str(item.variable)
            rank = int(item.rank)
            description = _optional_text(item, "description", default=variable)
            feature = _resolve_feature_name(variable, dataset.columns)
            is_categorical = feature in categorical_features
            frame = _build_plot_frame(
                dataset=dataset,
                predictions_dir=predictions_dir,
                split=args.split,
                disease=str(disease),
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
                    "probability_mean": float(frame["y_probability"].mean()),
                    "probability_variance": float(frame["y_probability"].var()),
                    "label_positive_rate": float(frame["y_true"].mean()),
                    **_association_summary(frame, is_categorical),
                }
            )

        if not panels:
            continue
        output_path = output_dir / f"{disease}_probability_by_important_sources.png"
        _plot_disease(
            panels=panels[:2],
            disease=disease,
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
        "--predictions-dir",
        default="outputs/disease_prediction/catboost_direct_balanced_split_hepatitis_10000",
    )
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument(
        "--output-dir",
        default="outputs/disease_prediction/source_probability_plots",
    )
    parser.add_argument("--n-bins", type=int, default=12)
    parser.add_argument("--max-categories", type=int, default=12)
    parser.add_argument("--font-path", default="assets/fonts/NanumGothic-Regular.ttf")
    return parser.parse_args()


def _load_dataset(dataset_dir: str | Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(Path(dataset_dir) / f"{split}.parquet")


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
        preferred = [column for column in matches if str(column).startswith("questionnaire__")]
        if len(preferred) == 1:
            return preferred[0]
        raise ValueError(f"Ambiguous source feature for {variable}: {matches}")
    return matches[0]


def _build_plot_frame(
    *,
    dataset: pd.DataFrame,
    predictions_dir: Path,
    split: str,
    disease: str,
    feature: str,
) -> pd.DataFrame:
    prediction_path = _prediction_path(predictions_dir, disease, split)
    predictions = pd.read_csv(prediction_path)
    disease_rows = dataset.loc[dataset[disease].notna(), [disease, feature]].reset_index(drop=True)
    if len(disease_rows) != len(predictions):
        raise ValueError(
            f"Prediction row count mismatch for {disease}: "
            f"{len(disease_rows)} != {len(predictions)}"
        )
    frame = pd.concat([disease_rows, predictions[["y_probability", "y_true"]]], axis=1)
    frame = frame.rename(columns={feature: "x"})
    return frame.dropna(subset=["x", "y_probability"])


def _prediction_path(predictions_dir: Path, disease: str, split: str) -> Path:
    direct = predictions_dir / f"{disease}_run" / disease / f"{split}_predictions.csv"
    if direct.exists():
        return direct
    flat = predictions_dir / disease / f"{split}_predictions.csv"
    if flat.exists():
        return flat
    raise FileNotFoundError(f"Prediction file not found for {disease}/{split}: {direct}")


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
        ax.set_ylabel("predicted disease probability")
        title = f"rank {panel['rank']}: {panel['description']} ({panel['variable']})"
        ax.set_title(textwrap.fill(title, width=34))
        ax.grid(True, linewidth=0.4, alpha=0.25)

    fig.suptitle(f"{disease}: probability mean and variance by source variables", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_numerical(ax: plt.Axes, frame: pd.DataFrame, n_bins: int) -> None:
    x = pd.to_numeric(frame["x"], errors="coerce")
    y = pd.to_numeric(frame["y_probability"], errors="coerce")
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
    variance = stats["variance"].fillna(0.0)
    ax.errorbar(
        stats["x"].to_numpy(),
        stats["y"].to_numpy(),
        yerr=variance.to_numpy(),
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
        np.clip(stats["y"].to_numpy() - variance.to_numpy(), 0.0, 1.0),
        np.clip(stats["y"].to_numpy() + variance.to_numpy(), 0.0, 1.0),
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
            "y": pd.to_numeric(frame["y_probability"], errors="coerce"),
        }
    ).dropna()
    stats = (
        plot_frame.groupby("category", dropna=False)
        .agg(y=("y", "mean"), variance=("y", "var"), n=("y", "size"))
        .reset_index()
        .sort_values(["y", "n"], ascending=[False, False])
    )
    x = np.arange(len(stats))
    variance = stats["variance"].fillna(0.0).to_numpy()
    ax.bar(
        x,
        stats["y"],
        yerr=variance,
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
    y = pd.to_numeric(frame["y_probability"], errors="coerce")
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
