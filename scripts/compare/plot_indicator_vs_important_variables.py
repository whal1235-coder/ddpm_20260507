"""Plot model disease indicator/logit against important source variables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ddpm_knhanes.data.splits import make_train_validation_split_indices


DISEASES = (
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

    important = pd.read_csv(args.important_variables)
    important = important[important["disease"].isin(args.diseases)].copy()
    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    source_values = _load_source_values(
        dataset_root=Path(args.dataset_root),
        source_datasets=args.source_datasets,
        split=args.split,
    )
    source_masks = _load_source_masks(
        dataset_root=Path(args.dataset_root),
        source_datasets=args.source_datasets,
        split=args.split,
    )
    variable_types = _source_variable_types(
        dataset_root=Path(args.dataset_root),
        source_datasets=args.source_datasets,
    )
    split_row_ids = _split_row_ids(
        dataset_root=Path(args.dataset_root),
        target_dataset=args.target_dataset,
        split=args.split,
    )

    roots = [_parse_label_path(value) for value in args.score_root]
    all_rows = []
    for disease in args.diseases:
        disease_variables = important[important["disease"] == disease]
        if disease_variables.empty:
            continue
        plot_frames = []
        if args.include_real_data:
            real_frame = _real_data_frame(
                disease=disease,
                labels=labels,
                split_row_ids=split_row_ids,
                source_values=source_values,
                source_masks=source_masks,
            )
            plot_frames.append(real_frame)
            for record in disease_variables.to_dict("records"):
                variable = str(record["variable"])
                all_rows.append(
                    _summary_row(
                        frame=real_frame,
                        model="real_data",
                        disease=disease,
                        variable=variable,
                        variable_type=variable_types.get(variable, ""),
                        rank=int(record["rank"]),
                        description=record.get("description", ""),
                    )
                )
        for model, root in roots:
            scores = _load_scores(
                root,
                disease=disease,
                labels=labels,
                split_row_ids=split_row_ids,
            )
            joined = _join_scores_to_source(
                scores=scores,
                split_row_ids=split_row_ids,
                source_values=source_values,
                source_masks=source_masks,
            )
            joined["x_value"] = _x_values(joined["y_score"], model=model)
            joined["x_label"] = "logit(probability)" if _uses_logit(model) else "indicator value"
            joined["model"] = model
            plot_frames.append(joined)
            for record in disease_variables.to_dict("records"):
                variable = str(record["variable"])
                all_rows.append(
                    _summary_row(
                        frame=joined,
                        model=model,
                        disease=disease,
                        variable=variable,
                        variable_type=variable_types.get(variable, ""),
                        rank=int(record["rank"]),
                        description=record.get("description", ""),
                    )
                )
        _plot_disease(
            disease=disease,
            variables=disease_variables,
            variable_types=variable_types,
            frames=plot_frames,
            output_path=output_dir / f"{disease}_indicator_vs_important_variables.png",
            max_points=args.max_points,
            n_bins=args.n_bins,
            show_descriptions=args.show_descriptions,
        )

    summary = pd.DataFrame(all_rows)
    summary_path = output_dir / "indicator_vs_important_variable_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"saved summary: {summary_path}")
    print(f"saved plots: {output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-root",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Score root containing <disease>.csv files or boost nested outputs.",
    )
    parser.add_argument(
        "--important-variables",
        default="configs/important_disease_source_variables.csv",
    )
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--dataset-root", default="datasets/preprocessed/plain")
    parser.add_argument("--source-datasets", nargs="+", default=["questionnaire", "dietary"])
    parser.add_argument("--target-dataset", default="disease_indicator")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--max-points", type=int, default=2200)
    parser.add_argument("--show-descriptions", action="store_true")
    parser.add_argument(
        "--no-real-data",
        dest="include_real_data",
        action="store_false",
        help="Do not add the real data true-indicator panel.",
    )
    parser.set_defaults(include_real_data=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _parse_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"Expected MODEL=PATH, got: {value}")
    label, path = value.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise ValueError(f"Expected non-empty MODEL=PATH, got: {value}")
    return label, Path(path)


def _load_source_values(
    *,
    dataset_root: Path,
    source_datasets: list[str],
    split: str,
) -> pd.DataFrame:
    return _load_source_frames(
        dataset_root=dataset_root,
        source_datasets=source_datasets,
        split=split,
        suffix=".parquet",
    )


def _load_source_masks(
    *,
    dataset_root: Path,
    source_datasets: list[str],
    split: str,
) -> pd.DataFrame:
    return _load_source_frames(
        dataset_root=dataset_root,
        source_datasets=source_datasets,
        split=split,
        suffix="_valid_value_mask.parquet",
    )


def _load_source_frames(
    *,
    dataset_root: Path,
    source_datasets: list[str],
    split: str,
    suffix: str,
) -> pd.DataFrame:
    frames = []
    row_count: int | None = None
    for dataset in source_datasets:
        path = dataset_root / dataset / f"{split}{suffix}"
        if not path.exists():
            raise FileNotFoundError(f"Source file not found: {path}")
        frame = pd.read_parquet(path).reset_index(drop=True)
        if row_count is None:
            row_count = len(frame)
        elif len(frame) != row_count:
            raise ValueError(f"Source datasets have inconsistent rows at {path}.")
        overlap = set(frame.columns).intersection(
            column for prior in frames for column in prior.columns
        )
        if overlap:
            frame = frame.drop(columns=sorted(overlap))
        frames.append(frame)
    return pd.concat(frames, axis=1)


def _source_variable_types(*, dataset_root: Path, source_datasets: list[str]) -> dict[str, str]:
    output: dict[str, str] = {}
    for dataset in source_datasets:
        info_path = dataset_root / dataset / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"info.json not found: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for variable in info.get("numerical_features", []):
            output.setdefault(str(variable), "numerical")
        for variable in info.get("categorical_features", []):
            output.setdefault(str(variable), "categorical")
    return output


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


def _load_scores(
    score_root: Path,
    *,
    disease: str,
    labels: pd.DataFrame,
    split_row_ids: np.ndarray,
) -> pd.DataFrame:
    path = _score_file_path(score_root, disease)
    if not path.exists():
        raise FileNotFoundError(f"Score file not found: {path}")
    frame = pd.read_csv(path)
    score_column = _find_score_column(frame)
    if "row_id" not in frame.columns:
        frame = frame.copy()
        frame.insert(
            0,
            "row_id",
            _infer_score_row_ids(
                frame,
                disease=disease,
                labels=labels,
                split_row_ids=split_row_ids,
                path=path,
            ),
        )
    return frame[["row_id", "y_true", score_column]].rename(columns={score_column: "y_score"})


def _score_file_path(score_root: Path, disease: str) -> Path:
    flat_path = score_root / f"{disease}.csv"
    if flat_path.exists():
        return flat_path
    boost_path = score_root / f"{disease}_run" / disease / "test_predictions.csv"
    if boost_path.exists():
        return boost_path
    return flat_path


def _find_score_column(frame: pd.DataFrame) -> str:
    for column in ("y_score", "disease_probability", "y_probability"):
        if column in frame.columns:
            return column
    raise ValueError("Score file must contain y_score, disease_probability, or y_probability.")


def _infer_score_row_ids(
    frame: pd.DataFrame,
    *,
    disease: str,
    labels: pd.DataFrame,
    split_row_ids: np.ndarray,
    path: Path,
) -> np.ndarray:
    if disease not in labels.columns:
        raise ValueError(f"{disease!r} not found in labels file.")
    split_labels = labels.iloc[split_row_ids][disease]
    row_ids = split_row_ids[split_labels.notna().to_numpy()]
    if len(row_ids) != len(frame):
        raise ValueError(
            f"{path} has no row_id and length {len(frame)} does not match "
            f"known-label split rows for {disease}: {len(row_ids)}."
        )
    y_true = frame["y_true"].astype("int64").to_numpy()
    expected = labels.iloc[row_ids][disease].astype("int64").to_numpy()
    if not np.array_equal(y_true, expected):
        raise ValueError(f"{path} y_true order does not match reconstructed row_ids.")
    return row_ids


def _join_scores_to_source(
    *,
    scores: pd.DataFrame,
    split_row_ids: np.ndarray,
    source_values: pd.DataFrame,
    source_masks: pd.DataFrame,
) -> pd.DataFrame:
    row_to_position = pd.Series(
        np.arange(len(split_row_ids), dtype=np.int64),
        index=pd.Index(split_row_ids, name="row_id"),
    )
    positions = scores["row_id"].map(row_to_position)
    if positions.isna().any():
        missing = scores.loc[positions.isna(), "row_id"].head().tolist()
        raise ValueError(f"Score row_ids are not in split row_ids: {missing}")
    positions = positions.astype("int64").to_numpy()
    values = source_values.iloc[positions].reset_index(drop=True)
    masks = source_masks.iloc[positions].reset_index(drop=True).add_suffix("__mask")
    return pd.concat([scores.reset_index(drop=True), values, masks], axis=1)


def _real_data_frame(
    *,
    disease: str,
    labels: pd.DataFrame,
    split_row_ids: np.ndarray,
    source_values: pd.DataFrame,
    source_masks: pd.DataFrame,
) -> pd.DataFrame:
    y_true = labels.iloc[split_row_ids][disease].reset_index(drop=True)
    valid = y_true.notna()
    scores = pd.DataFrame(
        {
            "row_id": split_row_ids[valid.to_numpy()],
            "y_true": y_true.loc[valid].astype("int64").to_numpy(),
            "y_score": y_true.loc[valid].astype("float64").to_numpy(),
        }
    )
    joined = _join_scores_to_source(
        scores=scores,
        split_row_ids=split_row_ids,
        source_values=source_values,
        source_masks=source_masks,
    )
    joined["x_value"] = joined["y_true"].astype(float)
    joined["x_label"] = "true indicator"
    joined["model"] = "real_data"
    return joined


def _x_values(scores: pd.Series, *, model: str) -> pd.Series:
    values = scores.astype(float)
    if not _uses_logit(model):
        return values
    clipped = values.clip(1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _uses_logit(model: str) -> bool:
    lowered = model.lower()
    return "boost" in lowered or "catboost" in lowered


def _plot_disease(
    *,
    disease: str,
    variables: pd.DataFrame,
    variable_types: dict[str, str],
    frames: list[pd.DataFrame],
    output_path: Path,
    max_points: int,
    n_bins: int,
    show_descriptions: bool,
) -> None:
    n_rows = len(variables)
    n_cols = len(frames)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols, 3.25 * n_rows),
        dpi=170,
        squeeze=False,
        sharex=False,
    )
    fig.suptitle(
        f"{_pretty_disease(disease)}: indicator/logit vs important source variables",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    for row_index, record in enumerate(variables.to_dict("records")):
        variable = str(record["variable"])
        description = str(record.get("description", "") or "")
        for col_index, frame in enumerate(frames):
            ax = axes[row_index, col_index]
            model = str(frame["model"].iloc[0])
            _plot_one(
                ax=ax,
                frame=frame,
                variable=variable,
                variable_type=variable_types.get(variable, ""),
                max_points=max_points,
                n_bins=n_bins,
            )
            if row_index == 0:
                ax.set_title(_pretty_model(model), fontsize=10.5, fontweight="bold")
            if col_index == 0:
                y_label = (
                    variable
                    if not show_descriptions or not description
                    else f"{variable}\n{description}"
                )
                ax.set_ylabel(y_label, fontsize=9)
            else:
                ax.set_ylabel("")
            ax.set_xlabel(str(frame["x_label"].iloc[0]), fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_one(
    *,
    ax: plt.Axes,
    frame: pd.DataFrame,
    variable: str,
    variable_type: str,
    max_points: int,
    n_bins: int,
) -> None:
    mask_col = f"{variable}__mask"
    valid = (
        frame["x_value"].notna()
        & frame[variable].notna()
        & frame[mask_col].astype(bool)
    )
    data = frame.loc[valid, ["x_value", variable, "y_true"]].copy()
    if data.empty:
        ax.text(0.5, 0.5, "no valid data", ha="center", va="center", transform=ax.transAxes)
        return

    x = data["x_value"].astype(float)
    y = data[variable]
    if variable_type == "numerical":
        y_numeric = pd.to_numeric(y, errors="coerce")
        data = data.loc[y_numeric.notna()].copy()
        data[variable] = y_numeric.loc[y_numeric.notna()].astype(float)
        if len(data) > max_points:
            data = data.sample(max_points, random_state=42)
        x_plot = data["x_value"].copy()
        if str(frame["model"].iloc[0]) == "real_data":
            rng = np.random.default_rng(42)
            x_plot = x_plot + rng.normal(0.0, 0.025, size=len(x_plot))
        ax.scatter(
            x_plot,
            data[variable],
            s=7,
            alpha=0.18,
            color="#2563eb",
            linewidths=0,
        )
        profile = _binned_profile(frame.loc[valid, ["x_value", variable]], variable, n_bins)
        if len(profile) > 1:
            ax.plot(
                profile["x_mean"],
                profile["y_mean"],
                color="#f97316",
                linewidth=2.0,
                marker="o",
                markersize=3.2,
            )
        corr = _safe_corr(
            pd.to_numeric(frame.loc[valid, "x_value"], errors="coerce"),
            pd.to_numeric(frame.loc[valid, variable], errors="coerce"),
        )
        ax.text(
            0.02,
            0.96,
            f"r={corr:.2f}" if np.isfinite(corr) else "r=NA",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            color="#374151",
        )
    else:
        categorical = data.copy()
        categorical[variable] = categorical[variable].astype(str)
        profile = _category_profile(categorical, variable=variable, n_bins=n_bins)
        if profile.empty:
            ax.text(0.5, 0.5, "no category profile", ha="center", va="center", transform=ax.transAxes)
            return
        categories = profile["category"].drop_duplicates().tolist()
        for category in categories:
            part = profile[profile["category"] == category]
            ax.plot(
                part["x_mean"],
                [category] * len(part),
                linewidth=2.0,
                alpha=0.7,
                color="#94a3b8",
            )
            ax.scatter(
                part["x_mean"],
                [category] * len(part),
                s=part["share"] * 420 + 10,
                alpha=0.72,
                color="#f97316",
                edgecolor="white",
                linewidth=0.5,
            )
        ax.tick_params(axis="y", labelsize=7.5)

    ax.grid(color="#e5e7eb", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(axis="x", labelsize=8)


def _binned_profile(data: pd.DataFrame, variable: str, n_bins: int) -> pd.DataFrame:
    profiled = data.copy()
    profiled["_bin"] = _quantile_bins(profiled["x_value"], n_bins)
    grouped = profiled.groupby("_bin", observed=True, dropna=True)
    rows = []
    for _, part in grouped:
        rows.append(
            {
                "x_mean": float(part["x_value"].mean()),
                "y_mean": float(part[variable].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("x_mean")


def _category_profile(data: pd.DataFrame, *, variable: str, n_bins: int) -> pd.DataFrame:
    profiled = data.copy()
    profiled["_bin"] = _quantile_bins(profiled["x_value"], n_bins)
    rows = []
    for _, part in profiled.groupby("_bin", observed=True, dropna=True):
        x_mean = float(part["x_value"].mean())
        shares = part[variable].value_counts(normalize=True).head(6)
        for category, share in shares.items():
            rows.append({"x_mean": x_mean, "category": str(category), "share": float(share)})
    return pd.DataFrame(rows)


def _quantile_bins(values: pd.Series, n_bins: int) -> pd.Series:
    unique = values.nunique(dropna=True)
    if unique <= 1:
        return pd.Series(["all"] * len(values), index=values.index)
    return pd.qcut(values, q=min(n_bins, int(unique)), labels=False, duplicates="drop")


def _safe_corr(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    x = x.loc[valid]
    y = y.loc[valid]
    if len(x) < 2 or x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
        return np.nan
    return float(np.corrcoef(x.astype(float), y.astype(float))[0, 1])


def _summary_row(
    *,
    frame: pd.DataFrame,
    model: str,
    disease: str,
    variable: str,
    variable_type: str,
    rank: int,
    description: str,
) -> dict[str, float | int | str]:
    mask_col = f"{variable}__mask"
    valid = (
        frame["x_value"].notna()
        & frame[variable].notna()
        & frame[mask_col].astype(bool)
    )
    x = pd.to_numeric(frame.loc[valid, "x_value"], errors="coerce")
    y = (
        pd.to_numeric(frame.loc[valid, variable], errors="coerce")
        if variable_type == "numerical"
        else pd.Series(np.nan, index=frame.loc[valid].index)
    )
    return {
        "model": model,
        "disease": disease,
        "variable": variable,
        "variable_type": variable_type,
        "rank": rank,
        "description": description,
        "x_kind": (
            "true_indicator"
            if model == "real_data"
            else "logit"
            if _uses_logit(model)
            else "indicator"
        ),
        "n_valid": int(valid.sum()),
        "pearson_numeric": _safe_corr(x, y),
    }


def _pretty_disease(name: str) -> str:
    return name.replace("_", " ").title()


def _pretty_model(name: str) -> str:
    return name.replace("_", " ").title()


if __name__ == "__main__":
    main()
