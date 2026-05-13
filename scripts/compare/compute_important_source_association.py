"""Compare important source-variable disease associations for generative scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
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

    important = _load_important_variables(Path(args.important_variables), args.diseases)
    metadata = _load_metadata(Path(args.metadata_path))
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
    split_row_ids = _split_row_ids(
        dataset_root=Path(args.dataset_root),
        target_dataset=args.target_dataset,
        split=args.split,
    )
    score_roots = [_parse_label_path(value) for value in args.score_root]
    thresholds = {
        model: _load_thresholds(
            score_root,
            diseases=important["disease"].drop_duplicates().tolist(),
            source=args.threshold_source,
            default_threshold=args.default_threshold,
        )
        for model, score_root in score_roots
    }

    summary_rows = []
    profile_rows = []
    for disease in important["disease"].drop_duplicates():
        score_frames = {
            model: _load_scores(
                score_root,
                disease=disease,
                labels=labels,
                split_row_ids=split_row_ids,
            )
            for model, score_root in score_roots
        }
        common_row_ids = _common_row_ids(score_frames)
        if len(common_row_ids) == 0:
            raise ValueError(f"{disease}: no common row_id across score roots.")
        for model, scores in score_frames.items():
            scores = _filter_score_rows(scores, common_row_ids)
            threshold_info = thresholds[model][disease]
            if args.association_mode == "binary":
                scores = _binarize_scores(scores, threshold_info["threshold"])
            joined = _join_scores_to_source(
                scores=scores,
                split_row_ids=split_row_ids,
                source_values=source_values,
                source_masks=source_masks,
            )
            disease_variables = important[important["disease"] == disease]
            for record in disease_variables.to_dict("records"):
                variable = str(record["variable"])
                if variable not in source_values.columns:
                    raise ValueError(
                        f"{disease}: important variable {variable!r} is not in "
                        f"source datasets {args.source_datasets}."
                    )
                variable_type = _variable_type(metadata, variable)
                result = _evaluate_variable(
                    frame=joined,
                    variable=variable,
                    variable_type=variable_type,
                    n_bins=args.n_bins,
                    min_group_size=args.min_group_size,
                )
                summary_rows.append(
                    {
                        "model": model,
                        "disease": disease,
                        "variable": variable,
                        "variable_type": variable_type,
                        "rank": int(record["rank"]),
                        "description": record.get("description", ""),
                        "association_mode": args.association_mode,
                        "threshold": threshold_info["threshold"],
                        "threshold_source": threshold_info["source"],
                        **result.summary,
                    }
                )
                for row in result.profile:
                    profile_rows.append(
                        {
                            "model": model,
                            "disease": disease,
                            "variable": variable,
                            "variable_type": variable_type,
                            **row,
                        }
                    )

    summary = pd.DataFrame(summary_rows).sort_values(["model", "disease", "rank"])
    profile = pd.DataFrame(profile_rows).sort_values(
        ["model", "disease", "variable", "group_order"]
    )
    summary_path = output_dir / "important_source_association_summary.csv"
    profile_path = output_dir / "important_source_association_profiles.csv"
    comparison_path = output_dir / "important_source_association_comparison.csv"
    summary.to_csv(summary_path, index=False)
    profile.to_csv(profile_path, index=False)
    comparison = _association_comparison(summary)
    comparison.to_csv(comparison_path, index=False)
    _plot_summary(summary, output_dir)
    _plot_association_comparison(comparison, output_dir)

    print(comparison.to_string(index=False))
    print(f"saved summary: {summary_path}")
    print(f"saved profiles: {profile_path}")
    print(f"saved comparison: {comparison_path}")
    print(f"saved plots: {output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-root",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Score root containing <disease>.csv files. May be repeated.",
    )
    parser.add_argument(
        "--important-variables",
        default="configs/important_disease_source_variables.csv",
    )
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--dataset-root", default="datasets/preprocessed/gaussian_quantile")
    parser.add_argument("--source-datasets", nargs="+", default=["questionnaire", "dietary"])
    parser.add_argument("--target-dataset", default="disease_indicator")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--diseases", nargs="+", default=list(DEFAULT_DISEASES))
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--min-group-size", type=int, default=20)
    parser.add_argument(
        "--association-mode",
        choices=["soft", "binary"],
        default="soft",
        help="Use model probabilities or binarized model decisions for association.",
    )
    parser.add_argument(
        "--threshold-source",
        choices=["validation-best-accuracy", "fixed"],
        default="validation-best-accuracy",
        help="Threshold source used when --association-mode=binary.",
    )
    parser.add_argument(
        "--default-threshold",
        type=float,
        default=0.5,
        help="Fallback/fixed threshold used when validation threshold is unavailable.",
    )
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


def _load_important_variables(path: Path, diseases: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"disease", "variable", "rank"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame[frame["disease"].isin(diseases)].copy()


def _load_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"variable_name", "type"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame.set_index("variable_name", drop=False)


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
    return indices[split]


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
    required = {"y_true", score_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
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
    return frame[["row_id", "y_true", score_column]].rename(
        columns={score_column: "y_score"}
    )


def _binarize_scores(scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    output = scores.copy()
    output["y_score"] = (output["y_score"].astype(float) >= float(threshold)).astype("int64")
    return output


def _load_thresholds(
    score_root: Path,
    *,
    diseases: list[str],
    source: str,
    default_threshold: float,
) -> dict[str, dict[str, float | str]]:
    if source == "fixed":
        return {
            disease: {"threshold": float(default_threshold), "source": "fixed"}
            for disease in diseases
        }
    summary_path = _find_summary_path(score_root)
    if summary_path is None:
        return {
            disease: {
                "threshold": float(default_threshold),
                "source": "default_no_validation_threshold",
            }
            for disease in diseases
        }
    summary = pd.read_csv(summary_path)
    if "target" not in summary.columns:
        return {
            disease: {
                "threshold": float(default_threshold),
                "source": f"default_missing_target:{summary_path}",
            }
            for disease in diseases
        }
    threshold_column = _find_threshold_column(summary)
    if threshold_column is None:
        return {
            disease: {
                "threshold": float(default_threshold),
                "source": f"default_missing_threshold:{summary_path}",
            }
            for disease in diseases
        }
    by_target = summary.set_index("target")
    output = {}
    for disease in diseases:
        if disease in by_target.index and pd.notna(by_target.loc[disease, threshold_column]):
            output[disease] = {
                "threshold": float(by_target.loc[disease, threshold_column]),
                "source": f"{threshold_column}:{summary_path}",
            }
        else:
            output[disease] = {
                "threshold": float(default_threshold),
                "source": f"default_missing_disease:{summary_path}",
            }
    return output


def _find_summary_path(score_root: Path) -> Path | None:
    candidates = [
        score_root / "summary.csv",
        score_root.parent / "summary.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _find_threshold_column(summary: pd.DataFrame) -> str | None:
    for column in (
        "valid_best_valid_accuracy_threshold",
        "best_valid_accuracy_threshold",
        "valid_threshold",
    ):
        if column in summary.columns:
            return column
    return None


def _common_row_ids(score_frames: dict[str, pd.DataFrame]) -> np.ndarray:
    common: set[int] | None = None
    for frame in score_frames.values():
        row_ids = set(frame["row_id"].astype("int64").tolist())
        common = row_ids if common is None else common.intersection(row_ids)
    return np.asarray(sorted(common or []), dtype=np.int64)


def _filter_score_rows(scores: pd.DataFrame, common_row_ids: np.ndarray) -> pd.DataFrame:
    order = pd.Series(
        np.arange(len(common_row_ids), dtype=np.int64),
        index=pd.Index(common_row_ids, name="row_id"),
    )
    filtered = scores[scores["row_id"].isin(common_row_ids)].copy()
    filtered["_order"] = filtered["row_id"].map(order)
    return filtered.sort_values("_order").drop(columns="_order").reset_index(drop=True)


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
    test_labels = labels.iloc[split_row_ids][disease]
    row_ids = split_row_ids[test_labels.notna().to_numpy()]
    if len(row_ids) != len(frame):
        raise ValueError(
            f"{path} has no row_id and length {len(frame)} does not match "
            f"known-label test rows for {disease}: {len(row_ids)}."
        )
    y_true = frame["y_true"].astype("int64").to_numpy()
    expected = labels.iloc[row_ids][disease].astype("int64").to_numpy()
    if not np.array_equal(y_true, expected):
        raise ValueError(
            f"{path} has no row_id and y_true order does not match reconstructed "
            f"known-label test rows for {disease}."
        )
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


def _variable_type(metadata: pd.DataFrame, variable: str) -> str:
    if variable not in metadata.index:
        raise ValueError(f"{variable!r} is not found in metadata.")
    value = str(metadata.loc[variable, "type"]).strip().lower()
    if value not in {"numerical", "categorical"}:
        raise ValueError(f"{variable!r} has unsupported metadata type: {value!r}")
    return value


class VariableResult:
    def __init__(self, summary: dict[str, float | int | str | bool], profile: list[dict]):
        self.summary = summary
        self.profile = profile


def _evaluate_variable(
    *,
    frame: pd.DataFrame,
    variable: str,
    variable_type: str,
    n_bins: int,
    min_group_size: int,
) -> VariableResult:
    mask_column = f"{variable}__mask"
    if mask_column not in frame.columns:
        raise ValueError(f"Mask column not found for {variable}: {mask_column}")
    valid = (
        frame[variable].notna()
        & frame[mask_column].astype(bool)
        & frame["y_true"].notna()
        & frame["y_score"].notna()
    )
    data = frame.loc[valid, [variable, "y_true", "y_score"]].copy()
    data["y_true"] = data["y_true"].astype(float)
    data["y_score"] = data["y_score"].astype(float)
    if variable_type == "numerical":
        return _evaluate_numerical(data, variable=variable, n_bins=n_bins)
    return _evaluate_categorical(
        data,
        variable=variable,
        min_group_size=min_group_size,
    )


def _evaluate_numerical(data: pd.DataFrame, *, variable: str, n_bins: int) -> VariableResult:
    x = data[variable].astype(float)
    real_assoc = _safe_corr(x, data["y_true"], method="spearman")
    model_assoc = _safe_corr(x, data["y_score"], method="spearman")
    profiled = data.copy()
    profiled["group"] = _quantile_bins(x, n_bins)
    profile = _group_profile(profiled, group_column="group")
    profile_corr = _profile_corr(profile)
    profile_mae = _profile_mae(profile)
    summary = {
        "n": int(len(data)),
        "n_groups": int(len(profile)),
        "real_association": real_assoc,
        "model_association": model_assoc,
        "association_abs_error": _abs_diff(real_assoc, model_assoc),
        "direction_match": _direction_match(real_assoc, model_assoc),
        "profile_correlation": profile_corr,
        "profile_mae": profile_mae,
        "real_positive_rate": _safe_mean(data["y_true"]),
        "model_score_mean": _safe_mean(data["y_score"]),
    }
    return VariableResult(summary=summary, profile=profile)


def _evaluate_categorical(
    data: pd.DataFrame,
    *,
    variable: str,
    min_group_size: int,
) -> VariableResult:
    profiled = data.copy()
    profiled["group"] = profiled[variable].astype("Int64").astype(str)
    profile = _group_profile(profiled, group_column="group")
    profile = [row for row in profile if row["n"] >= min_group_size]
    kept_groups = {row["group"] for row in profile}
    filtered = profiled[profiled["group"].isin(kept_groups)]
    real_assoc = _correlation_ratio(filtered, group_column="group", value_column="y_true")
    model_assoc = _correlation_ratio(filtered, group_column="group", value_column="y_score")
    profile_corr = _profile_corr(profile)
    profile_mae = _profile_mae(profile)
    summary = {
        "n": int(len(data)),
        "n_groups": int(len(profile)),
        "real_association": real_assoc,
        "model_association": model_assoc,
        "association_abs_error": _abs_diff(real_assoc, model_assoc),
        "direction_match": "",
        "profile_correlation": profile_corr,
        "profile_mae": profile_mae,
        "real_positive_rate": _safe_mean(data["y_true"]),
        "model_score_mean": _safe_mean(data["y_score"]),
    }
    return VariableResult(summary=summary, profile=profile)


def _quantile_bins(values: pd.Series, n_bins: int) -> pd.Series:
    unique = values.nunique(dropna=True)
    if unique <= 1:
        return pd.Series(["all"] * len(values), index=values.index)
    bins = min(n_bins, int(unique))
    coded = pd.qcut(values, q=bins, labels=False, duplicates="drop")
    return coded.map(lambda value: f"q{int(value) + 1}" if pd.notna(value) else np.nan)


def _group_profile(data: pd.DataFrame, *, group_column: str) -> list[dict]:
    grouped = data.groupby(group_column, observed=True, dropna=True)
    rows = []
    for order, (group, part) in enumerate(grouped):
        rows.append(
            {
                "group": str(group),
                "group_order": int(order),
                "n": int(len(part)),
                "real_rate": float(part["y_true"].mean()),
                "model_score_mean": float(part["y_score"].mean()),
            }
        )
    return rows


def _profile_corr(profile: list[dict]) -> float:
    if len(profile) < 2:
        return np.nan
    x = np.asarray([row["real_rate"] for row in profile], dtype=np.float64)
    y = np.asarray([row["model_score_mean"] for row in profile], dtype=np.float64)
    weights = np.asarray([row["n"] for row in profile], dtype=np.float64)
    return _weighted_corr(x, y, weights)


def _profile_mae(profile: list[dict]) -> float:
    if not profile:
        return np.nan
    real = np.asarray([row["real_rate"] for row in profile], dtype=np.float64)
    model = np.asarray([row["model_score_mean"] for row in profile], dtype=np.float64)
    weights = np.asarray([row["n"] for row in profile], dtype=np.float64)
    return float(np.average(np.abs(real - model), weights=weights))


def _correlation_ratio(
    data: pd.DataFrame,
    *,
    group_column: str,
    value_column: str,
) -> float:
    if len(data) < 2 or data[group_column].nunique(dropna=True) < 2:
        return np.nan
    values = data[value_column].astype(float)
    total = float(((values - values.mean()) ** 2).sum())
    if total <= 0 or not np.isfinite(total):
        return np.nan
    between = 0.0
    for _, part in data.groupby(group_column, observed=True, dropna=True):
        group_values = part[value_column].astype(float)
        between += len(group_values) * float((group_values.mean() - values.mean()) ** 2)
    return float(np.sqrt(max(between / total, 0.0)))


def _weighted_corr(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    weights = weights / weights.sum()
    x_mean = np.sum(weights * x)
    y_mean = np.sum(weights * y)
    x_centered = x - x_mean
    y_centered = y - y_mean
    covariance = np.sum(weights * x_centered * y_centered)
    x_var = np.sum(weights * x_centered**2)
    y_var = np.sum(weights * y_centered**2)
    if x_var <= 0 or y_var <= 0:
        return np.nan
    return float(covariance / np.sqrt(x_var * y_var))


def _safe_corr(x: pd.Series, y: pd.Series, *, method: str) -> float:
    if len(x) < 2 or x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
        return np.nan
    return float(x.corr(y, method=method))


def _safe_mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else np.nan


def _abs_diff(left: float, right: float) -> float:
    if not np.isfinite(left) or not np.isfinite(right):
        return np.nan
    return float(abs(left - right))


def _direction_match(left: float, right: float) -> bool | str:
    if not np.isfinite(left) or not np.isfinite(right):
        return ""
    if abs(left) < 1e-12 or abs(right) < 1e-12:
        return ""
    return bool(np.sign(left) == np.sign(right))


def _plot_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    if summary.empty:
        return
    for metric, ylabel in (
        ("profile_correlation", "Profile correlation"),
        ("profile_mae", "Profile MAE"),
        ("association_abs_error", "Association abs error"),
    ):
        pivot = summary.pivot_table(
            index=["disease", "variable"],
            columns="model",
            values=metric,
            aggfunc="mean",
        )
        if pivot.empty:
            continue
        ax = pivot.plot(kind="bar", figsize=(max(10, len(pivot) * 0.75), 5))
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Disease / variable")
        ax.legend(title="model")
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png", dpi=180)
        plt.close()


def _association_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    keys = [
        "disease",
        "variable",
        "variable_type",
        "rank",
        "description",
        "association_mode",
    ]
    test_association = (
        summary.sort_values(["model"])
        .drop_duplicates(keys)
        [keys + ["real_association"]]
        .rename(columns={"real_association": "test_data_association"})
    )
    model_association = summary.pivot_table(
        index=keys,
        columns="model",
        values="model_association",
        aggfunc="first",
    ).reset_index()
    model_association = model_association.rename(
        columns={
            column: f"{column}_association"
            for column in model_association.columns
            if column not in keys
        }
    )
    comparison = test_association.merge(model_association, on=keys, how="left")
    preferred = keys + [
        "test_data_association",
        "ddpm_association",
        "vae_association",
        "boost_association",
    ]
    ordered = [column for column in preferred if column in comparison.columns]
    ordered += [column for column in comparison.columns if column not in ordered]
    return comparison[ordered].sort_values(["disease", "rank"])


def _plot_association_comparison(comparison: pd.DataFrame, output_dir: Path) -> None:
    if comparison.empty:
        return
    value_columns = [
        column
        for column in comparison.columns
        if column == "test_data_association" or column.endswith("_association")
    ]
    if len(value_columns) < 2:
        return

    plot_frame = comparison.copy()
    plot_frame["label"] = plot_frame["disease"] + " / " + plot_frame["variable"]
    ax = plot_frame.set_index("label")[value_columns].plot(
        kind="bar",
        figsize=(max(12, len(plot_frame) * 0.8), 5.5),
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Association")
    ax.set_xlabel("Disease / variable")
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "association_comparison.png", dpi=180)
    plt.close()

    abs_frame = plot_frame.copy()
    for column in value_columns:
        abs_frame[column] = abs_frame[column].abs()
    ax = abs_frame.set_index("label")[value_columns].plot(
        kind="bar",
        figsize=(max(12, len(abs_frame) * 0.8), 5.5),
    )
    ax.set_ylabel("Absolute association")
    ax.set_xlabel("Disease / variable")
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "association_comparison_abs.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
