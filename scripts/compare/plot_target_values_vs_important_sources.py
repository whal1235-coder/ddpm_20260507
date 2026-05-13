"""Plot target test values against important source variables for real/generated data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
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


TARGETS_BY_DISEASE = {
    "diabetes": ["HE_glu", "HE_HbA1c"],
    "hypertension": ["HE_sbp", "HE_dbp"],
    "dyslipidemia": ["HE_chol", "HE_TG", "HE_HDL_st2"],
    "liver_disease": ["HE_ast", "HE_alt"],
    "hepatitis_b": ["HE_hepaB"],
    "hepatitis_c": ["HE_hepaC"],
    "kidney_disease": ["HE_crea", "HE_Upro"],
    "anemia": ["HE_HB"],
}


DISEASE_LABELS_KO = {
    "diabetes": "당뇨병",
    "hypertension": "고혈압",
    "dyslipidemia": "이상지질혈증",
    "liver_disease": "간질환",
    "hepatitis_b": "B형간염",
    "hepatitis_c": "C형간염",
    "kidney_disease": "신장질환",
    "anemia": "빈혈",
}


TARGET_LABELS_KO = {
    "HE_glu": "공복혈당",
    "HE_HbA1c": "당화혈색소",
    "HE_sbp": "수축기 혈압",
    "HE_dbp": "이완기 혈압",
    "HE_chol": "총 콜레스테롤",
    "HE_TG": "중성지방",
    "HE_HDL_st2": "HDL 콜레스테롤",
    "HE_ast": "AST",
    "HE_alt": "ALT",
    "HE_hepaB": "B형간염 표면항원",
    "HE_hepaC": "C형간염 항체",
    "HE_crea": "혈중 크레아티닌",
    "HE_Upro": "요단백",
    "HE_HB": "혈중 헤모글로빈",
}


COLORS = {
    "real": "#2563eb",
    "ddpm": "#f97316",
    "vae": "#16a34a",
    "vae_modified": "#9333ea",
}


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.korean_labels:
        _configure_korean_font(Path(args.font_path))

    important = pd.read_csv(args.important_variables)
    important = important[important["disease"].isin(args.diseases)].copy()
    split_row_ids = _split_row_ids(
        dataset_root=Path(args.dataset_root),
        target_dataset=args.target_dataset,
        split=args.split,
    )
    target_values = pd.read_parquet(
        Path(args.dataset_root) / args.target_dataset / f"{args.split}.parquet"
    ).reset_index(drop=True)
    target_masks = pd.read_parquet(
        Path(args.dataset_root) / args.target_dataset / f"{args.split}_valid_value_mask.parquet"
    ).reset_index(drop=True)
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
    target_types = _target_variable_types(
        dataset_root=Path(args.dataset_root),
        target_dataset=args.target_dataset,
    )
    sample_roots = [_parse_label_path(value) for value in args.sample_root]

    summary_rows = []
    for disease in args.diseases:
        variables = important[important["disease"] == disease]
        if variables.empty:
            continue
        target_columns = TARGETS_BY_DISEASE[disease]
        frames = [
            _real_frame(
                split_row_ids=split_row_ids,
                target_values=target_values,
                target_masks=target_masks,
                source_values=source_values,
                source_masks=source_masks,
                target_columns=target_columns,
            )
        ]
        for model, root in sample_roots:
            frames.append(
                _generated_frame(
                    model=model,
                    root=root,
                    disease=disease,
                    split_row_ids=split_row_ids,
                    source_values=source_values,
                    source_masks=source_masks,
                    target_columns=target_columns,
                )
            )
        if args.one_source_per_file:
            summary_rows.extend(
                _plot_disease_one_source_per_file(
                    disease=disease,
                    variables=variables,
                    target_columns=target_columns,
                    frames=frames,
                    variable_types=variable_types,
                    target_types=target_types,
                    max_points=args.max_points,
                    n_bins=args.n_bins,
                    output_dir=output_dir,
                    korean_labels=args.korean_labels,
                )
            )
        elif args.separate_datasets:
            summary_rows.extend(
                _plot_disease_faceted_by_dataset(
                    disease=disease,
                    variables=variables,
                    target_columns=target_columns,
                    frames=frames,
                    variable_types=variable_types,
                    target_types=target_types,
                    max_points=args.max_points,
                    n_bins=args.n_bins,
                    output_path=output_dir / f"{disease}_target_values_vs_important_sources.png",
                    korean_labels=args.korean_labels,
                )
            )
        else:
            summary_rows.extend(
                _plot_disease(
                    disease=disease,
                    variables=variables,
                    target_columns=target_columns,
                    frames=frames,
                    variable_types=variable_types,
                    target_types=target_types,
                    max_points=args.max_points,
                    n_bins=args.n_bins,
                    output_path=output_dir / f"{disease}_target_values_vs_important_sources.png",
                    korean_labels=args.korean_labels,
                )
            )

    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "target_values_vs_important_sources_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"saved summary: {summary_path}")
    print(f"saved plots: {output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample-root",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Generated sample root. Supports PATH/<disease>/<subdir>/samples/sample_*.parquet.",
    )
    parser.add_argument(
        "--important-variables",
        default="configs/important_disease_source_variables.csv",
    )
    parser.add_argument("--dataset-root", default="datasets/preprocessed/plain")
    parser.add_argument("--source-datasets", nargs="+", default=["questionnaire", "dietary"])
    parser.add_argument("--target-dataset", default="disease_indicator")
    parser.add_argument("--split", choices=["test"], default="test")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--max-points", type=int, default=1800)
    parser.add_argument(
        "--separate-datasets",
        action="store_true",
        help="Use separate subplot rows for each dataset/model instead of overlaying them.",
    )
    parser.add_argument(
        "--one-source-per-file",
        action="store_true",
        help="Write one PNG per disease/source variable with dataset/model columns.",
    )
    parser.add_argument(
        "--korean-labels",
        action="store_true",
        help="Use Korean descriptions for disease, source, and target labels where available.",
    )
    parser.add_argument("--font-path", default="assets/fonts/NanumGothic-Regular.ttf")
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
        info = json.loads((dataset_root / dataset / "info.json").read_text(encoding="utf-8"))
        for variable in info.get("numerical_features", []):
            output.setdefault(str(variable), "numerical")
        for variable in info.get("categorical_features", []):
            output.setdefault(str(variable), "categorical")
    return output


def _target_variable_types(*, dataset_root: Path, target_dataset: str) -> dict[str, str]:
    info = json.loads((dataset_root / target_dataset / "info.json").read_text(encoding="utf-8"))
    output = {str(variable): "numerical" for variable in info.get("numerical_features", [])}
    output.update({str(variable): "categorical" for variable in info.get("categorical_features", [])})
    return output


def _split_row_ids(*, dataset_root: Path, target_dataset: str, split: str) -> np.ndarray:
    info_path = dataset_root / target_dataset / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    indices = make_train_validation_split_indices(
        n_rows=int(info["n_rows"]),
        train_ratio=float(info["train_ratio"]),
        validation_ratio=float(info["validation_ratio"]),
        test_ratio=float(info["test_ratio"]),
        seed=int(info["seed"]),
    )
    return indices[split]


def _real_frame(
    *,
    split_row_ids: np.ndarray,
    target_values: pd.DataFrame,
    target_masks: pd.DataFrame,
    source_values: pd.DataFrame,
    source_masks: pd.DataFrame,
    target_columns: list[str],
) -> pd.DataFrame:
    frame = pd.DataFrame({"row_id": split_row_ids, "sample": 0})
    for column in target_columns:
        frame[column] = target_values[column]
        frame[f"{column}__target_mask"] = target_masks[column].astype(bool)
    values = source_values.reset_index(drop=True)
    masks = source_masks.reset_index(drop=True).add_suffix("__source_mask")
    frame = pd.concat([frame, values, masks], axis=1)
    frame["dataset"] = "real"
    return frame


def _generated_frame(
    *,
    model: str,
    root: Path,
    disease: str,
    split_row_ids: np.ndarray,
    source_values: pd.DataFrame,
    source_masks: pd.DataFrame,
    target_columns: list[str],
) -> pd.DataFrame:
    sample_dir = _sample_dir(root, disease)
    paths = sorted(sample_dir.glob("sample_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No sample parquet files found under {sample_dir}")
    samples = []
    row_to_position = pd.Series(
        np.arange(len(split_row_ids), dtype=np.int64),
        index=pd.Index(split_row_ids, name="row_id"),
    )
    for path in paths:
        sample = pd.read_parquet(path)
        keep_columns = ["row_id", "sample", *target_columns]
        missing = set(keep_columns).difference(sample.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        sample = sample[keep_columns].copy()
        positions = sample["row_id"].map(row_to_position)
        if positions.isna().any():
            missing_ids = sample.loc[positions.isna(), "row_id"].head().tolist()
            raise ValueError(f"{path} row_ids not in split: {missing_ids}")
        positions = positions.astype("int64").to_numpy()
        values = source_values.iloc[positions].reset_index(drop=True)
        masks = source_masks.iloc[positions].reset_index(drop=True).add_suffix("__source_mask")
        sample = pd.concat([sample.reset_index(drop=True), values, masks], axis=1)
        for column in target_columns:
            sample[f"{column}__target_mask"] = sample[column].notna()
        samples.append(sample)
    frame = pd.concat(samples, ignore_index=True)
    frame["dataset"] = model
    return frame


def _sample_dir(root: Path, disease: str) -> Path:
    candidates = [
        root / disease / "generated_test_indicators" / "samples",
        root / disease / "generated_test_targets" / "samples",
        root / disease / "samples",
        root / "samples",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _plot_disease(
    *,
    disease: str,
    variables: pd.DataFrame,
    target_columns: list[str],
    frames: list[pd.DataFrame],
    variable_types: dict[str, str],
    target_types: dict[str, str],
    max_points: int,
    n_bins: int,
    output_path: Path,
    korean_labels: bool,
) -> list[dict[str, float | int | str]]:
    n_rows = len(variables)
    n_cols = len(target_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols, 3.25 * n_rows),
        dpi=170,
        squeeze=False,
    )
    fig.suptitle(
        f"{_disease_label(disease, korean_labels)}: {_plot_title_suffix(korean_labels)}",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    summary_rows = []
    for row_index, record in enumerate(variables.to_dict("records")):
        variable = str(record["variable"])
        variable_label = _source_label(variable, record.get("description", ""), korean_labels)
        variable_type = variable_types.get(variable, "")
        for col_index, target in enumerate(target_columns):
            ax = axes[row_index, col_index]
            for frame in frames:
                label = str(frame["dataset"].iloc[0])
                stats = _plot_one(
                    ax=ax,
                    frame=frame,
                    target=target,
                    target_type=target_types.get(target, ""),
                    variable=variable,
                    variable_type=variable_type,
                    label=label,
                    max_points=max_points,
                    n_bins=n_bins,
                )
                summary_rows.append(
                    {
                        "dataset": label,
                        "disease": disease,
                        "target": target,
                        "variable": variable,
                        "variable_type": variable_type,
                        "rank": int(record["rank"]),
                        "description": record.get("description", ""),
                        **stats,
                    }
                )
            if row_index == 0:
                ax.set_title(_target_label(target, korean_labels), fontsize=10.5, fontweight="bold")
            if col_index == 0:
                ax.set_ylabel(variable_label, fontsize=9.5)
            ax.set_xlabel(_target_axis_label(target, korean_labels), fontsize=8.8)
            if row_index == 0 and col_index == n_cols - 1:
                ax.legend(loc="best", fontsize=8, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summary_rows


def _plot_disease_faceted_by_dataset(
    *,
    disease: str,
    variables: pd.DataFrame,
    target_columns: list[str],
    frames: list[pd.DataFrame],
    variable_types: dict[str, str],
    target_types: dict[str, str],
    max_points: int,
    n_bins: int,
    output_path: Path,
    korean_labels: bool,
) -> list[dict[str, float | int | str]]:
    n_variable_rows = len(variables)
    n_dataset_rows = len(frames)
    n_rows = n_variable_rows * n_dataset_rows
    n_cols = len(target_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols, 2.55 * n_rows),
        dpi=170,
        squeeze=False,
    )
    fig.suptitle(
        f"{_disease_label(disease, korean_labels)}: {_plot_title_suffix(korean_labels)}",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    summary_rows = []
    for variable_index, record in enumerate(variables.to_dict("records")):
        variable = str(record["variable"])
        variable_label = _source_label(variable, record.get("description", ""), korean_labels)
        variable_type = variable_types.get(variable, "")
        for frame_index, frame in enumerate(frames):
            label = str(frame["dataset"].iloc[0])
            row_index = variable_index * n_dataset_rows + frame_index
            for col_index, target in enumerate(target_columns):
                ax = axes[row_index, col_index]
                stats = _plot_one(
                    ax=ax,
                    frame=frame,
                    target=target,
                    target_type=target_types.get(target, ""),
                    variable=variable,
                    variable_type=variable_type,
                    label=label,
                    max_points=max_points,
                    n_bins=n_bins,
                )
                summary_rows.append(
                    {
                        "dataset": label,
                        "disease": disease,
                        "target": target,
                        "variable": variable,
                        "variable_type": variable_type,
                        "rank": int(record["rank"]),
                        "description": record.get("description", ""),
                        **stats,
                    }
                )
                if row_index == 0:
                    ax.set_title(_target_label(target, korean_labels), fontsize=10.5, fontweight="bold")
                if col_index == 0:
                    ax.set_ylabel(f"{variable_label}\n{_display_dataset(label, korean_labels)}", fontsize=9.0)
                ax.set_xlabel(_target_axis_label(target, korean_labels), fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summary_rows


def _plot_disease_one_source_per_file(
    *,
    disease: str,
    variables: pd.DataFrame,
    target_columns: list[str],
    frames: list[pd.DataFrame],
    variable_types: dict[str, str],
    target_types: dict[str, str],
    max_points: int,
    n_bins: int,
    output_dir: Path,
    korean_labels: bool,
) -> list[dict[str, float | int | str]]:
    summary_rows = []
    n_rows = len(target_columns)
    n_cols = len(frames)
    for record in variables.to_dict("records"):
        variable = str(record["variable"])
        variable_label = _source_label(variable, record.get("description", ""), korean_labels)
        variable_type = variable_types.get(variable, "")
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.0 * n_cols, 3.0 * n_rows),
            dpi=170,
            squeeze=False,
        )
        fig.suptitle(
            f"{_disease_label(disease, korean_labels)}: {variable_label}",
            x=0.01,
            y=0.995,
            ha="left",
            fontsize=15,
            fontweight="bold",
        )
        for row_index, target in enumerate(target_columns):
            row_xlim = _common_limits(
                frames=frames,
                value=target,
                mask_suffix="__target_mask",
                extra_columns=[],
            )
            for col_index, frame in enumerate(frames):
                label = str(frame["dataset"].iloc[0])
                ax = axes[row_index, col_index]
                stats = _plot_one(
                    ax=ax,
                    frame=frame,
                    target=target,
                    target_type=target_types.get(target, ""),
                    variable=variable,
                    variable_type=variable_type,
                    label=label,
                    max_points=max_points,
                    n_bins=n_bins,
                )
                summary_rows.append(
                    {
                        "dataset": label,
                        "disease": disease,
                        "target": target,
                        "variable": variable,
                        "variable_type": variable_type,
                        "rank": int(record["rank"]),
                        "description": record.get("description", ""),
                        **stats,
                    }
                )
                if row_index == 0:
                    ax.set_title(_display_dataset(label, korean_labels), fontsize=11, fontweight="bold")
                if col_index == 0:
                    ax.set_ylabel(
                        f"{variable_label}\n{_source_axis_label(korean_labels)}",
                        fontsize=9.0,
                    )
                else:
                    ax.set_ylabel("")
                ax.set_xlabel(_target_axis_label(target, korean_labels), fontsize=8.8)
                if row_xlim is not None:
                    ax.set_xlim(row_xlim)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        output_path = (
            output_dir
            / f"{disease}_{_safe_filename(variable)}_target_values_vs_important_source.png"
        )
        fig.savefig(output_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return summary_rows


def _common_limits(
    *,
    frames: list[pd.DataFrame],
    value: str,
    mask_suffix: str,
    extra_columns: list[str],
) -> tuple[float, float] | None:
    values = []
    mask_column = f"{value}{mask_suffix}"
    for frame in frames:
        if value not in frame.columns or mask_column not in frame.columns:
            continue
        valid = frame[value].notna() & frame[mask_column].astype(bool)
        for column in extra_columns:
            if column not in frame.columns:
                valid &= False
            else:
                valid &= frame[column].notna()
        numeric = pd.to_numeric(frame.loc[valid, value], errors="coerce").dropna()
        if not numeric.empty:
            values.append(numeric)
    if not values:
        return None
    combined = pd.concat(values, ignore_index=True)
    if combined.nunique(dropna=True) <= 1:
        center = float(combined.iloc[0])
        pad = max(abs(center) * 0.05, 0.5)
        return center - pad, center + pad
    lower = float(combined.min())
    upper = float(combined.max())
    pad = (upper - lower) * 0.04
    return lower - pad, upper + pad


def _plot_one(
    *,
    ax: plt.Axes,
    frame: pd.DataFrame,
    target: str,
    target_type: str,
    variable: str,
    variable_type: str,
    label: str,
    max_points: int,
    n_bins: int,
) -> dict[str, float | int | str]:
    source_mask = f"{variable}__source_mask"
    target_mask = f"{target}__target_mask"
    valid = (
        frame[target].notna()
        & frame[variable].notna()
        & frame[source_mask].astype(bool)
        & frame[target_mask].astype(bool)
    )
    data = frame.loc[valid, [target, variable]].copy()
    color = COLORS.get(label, "#64748b")
    if data.empty:
        return {"n_valid": 0, "pearson": np.nan}

    x = pd.to_numeric(data[target], errors="coerce")
    y = pd.to_numeric(data[variable], errors="coerce")
    numeric_summary = np.nan
    if variable_type == "numerical" and target_type == "numerical":
        numeric_summary = _safe_corr(x, y)

    plot_data = data.copy()
    if len(plot_data) > max_points:
        plot_data = plot_data.sample(max_points, random_state=42)
    x_plot = pd.to_numeric(plot_data[target], errors="coerce")
    y_plot = pd.to_numeric(plot_data[variable], errors="coerce")
    rng = np.random.default_rng(abs(hash((label, target, variable))) % (2**32))
    if target_type == "categorical":
        x_plot = x_plot + rng.normal(0.0, 0.035, size=len(x_plot))
    if variable_type == "categorical":
        y_plot = y_plot + rng.normal(0.0, 0.035, size=len(y_plot))
    ax.scatter(
        x_plot,
        y_plot,
        s=8 if label == "real" else 5,
        alpha=0.23 if label == "real" else 0.12,
        color=color,
        linewidths=0,
        label=label,
    )
    ax.grid(color="#e5e7eb", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(axis="both", labelsize=8)
    return {"n_valid": int(valid.sum()), "pearson": numeric_summary}


def _binned_profile(data: pd.DataFrame, *, target: str, variable: str, n_bins: int) -> pd.DataFrame:
    profiled = data.copy()
    profiled["_bin"] = _quantile_bins(profiled[target], n_bins)
    rows = []
    for _, part in profiled.groupby("_bin", observed=True, dropna=True):
        rows.append({"x_mean": float(part[target].mean()), "y_mean": float(part[variable].mean())})
    return pd.DataFrame(rows).sort_values("x_mean")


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


def _pretty(value: str) -> str:
    return value.replace("_", " ").title()


def _display_dataset(value: str, korean_labels: bool) -> str:
    if value == "real":
        return "데이터" if korean_labels else "data"
    return value


def _disease_label(value: str, korean_labels: bool) -> str:
    if korean_labels:
        return DISEASE_LABELS_KO.get(value, _pretty(value))
    return _pretty(value)


def _target_label(value: str, korean_labels: bool) -> str:
    if korean_labels:
        return TARGET_LABELS_KO.get(value, value)
    return value


def _source_label(variable: str, description: object, korean_labels: bool) -> str:
    if korean_labels and pd.notna(description) and str(description).strip():
        return str(description).strip()
    return variable


def _target_axis_label(target: str, korean_labels: bool) -> str:
    label = _target_label(target, korean_labels)
    return f"{label} 값" if korean_labels else f"{target} target value"


def _source_axis_label(korean_labels: bool) -> str:
    return "source 값" if korean_labels else "source value"


def _plot_title_suffix(korean_labels: bool) -> str:
    return "target 값과 중요 source 변수" if korean_labels else "target values vs important source values"


def _configure_korean_font(font_path: Path) -> None:
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
        plt.rcParams["font.family"] = family
    plt.rcParams["axes.unicode_minus"] = False


def _safe_filename(value: str) -> str:
    cleaned = [char.lower() if char.isalnum() else "_" for char in value]
    return "_".join("".join(cleaned).split("_"))


if __name__ == "__main__":
    main()
