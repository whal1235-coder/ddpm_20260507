"""Plot AUROC/AUPRC lift comparison PNGs from saved metric summary CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
    summaries = [_load_summary(value) for value in args.summary]
    new_frame = pd.concat(summaries, ignore_index=True)

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    combined_csv = output_prefix.with_name(output_prefix.name + "_auroc_auprc.csv")
    frame = _merge_with_existing_comparison(
        existing_path=combined_csv,
        new_frame=new_frame,
        diseases=args.diseases,
        reset=args.reset,
    )
    frame.to_csv(combined_csv, index=False)

    frame = frame[frame["disease"].isin(args.diseases)].copy()
    disease_order = [disease for disease in args.diseases if disease in set(frame["disease"])]
    model_order = list(dict.fromkeys(frame["model"].astype(str).tolist()))

    _draw_metric(
        frame,
        metric="auroc_lift",
        disease_order=disease_order,
        model_order=model_order,
        output_path=output_prefix.with_name(output_prefix.name + "_auroc.png"),
    )
    _draw_metric(
        frame,
        metric="auprc_lift",
        disease_order=disease_order,
        model_order=model_order,
        output_path=output_prefix.with_name(output_prefix.name + "_auprc.png"),
    )
    _draw_both(
        frame,
        disease_order=disease_order,
        model_order=model_order,
        output_path=output_prefix.with_name(output_prefix.name + "_auroc_auprc.png"),
    )
    print(f"saved {combined_csv}")
    print(f"saved {output_prefix.with_name(output_prefix.name + '_auroc.png')}")
    print(f"saved {output_prefix.with_name(output_prefix.name + '_auprc.png')}")
    print(f"saved {output_prefix.with_name(output_prefix.name + '_auroc_auprc.png')}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        action="append",
        required=True,
        metavar="[MODEL=]PATH",
        help=(
            "Metric summary CSV. If MODEL= is supplied, that label overrides "
            "the file's model column. May be repeated."
        ),
    )
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument(
        "--reset",
        action="store_true",
        help=(
            "Ignore an existing combined comparison CSV and rebuild it only "
            "from the supplied --summary files."
        ),
    )
    return parser.parse_args()


def _load_summary(value: str) -> pd.DataFrame:
    label = None
    path_text = value
    if "=" in value:
        maybe_label, maybe_path = value.split("=", 1)
        if maybe_label.strip() and maybe_path.strip():
            label = maybe_label.strip()
            path_text = maybe_path.strip()

    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Metric summary not found: {path}")

    frame = pd.read_csv(path)
    required = {"disease", "auroc", "auprc"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if label is not None:
        frame = frame.copy()
        frame["model"] = label
    elif "model" not in frame.columns:
        frame = frame.copy()
        frame["model"] = path.parent.name
    return frame


def _merge_with_existing_comparison(
    *,
    existing_path: Path,
    new_frame: pd.DataFrame,
    diseases: list[str],
    reset: bool = False,
) -> pd.DataFrame:
    """Append new summaries to an existing comparison CSV, replacing duplicates."""
    new_frame = _standardize_summary_frame(new_frame)
    new_frame = new_frame[new_frame["disease"].isin(diseases)].copy()
    if reset or not existing_path.exists():
        return new_frame.reset_index(drop=True)

    existing = _standardize_summary_frame(pd.read_csv(existing_path))
    combined = pd.concat([existing, new_frame], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(
        subset=["model", "disease"],
        keep="last",
    )
    return combined.reset_index(drop=True)


def _standardize_summary_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"model", "disease", "auroc", "auprc"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Metric summary is missing required columns: {missing}")
    frame = frame.copy()
    frame["model"] = frame["model"].astype(str)
    frame["disease"] = frame["disease"].astype(str)
    frame["auroc_lift"] = _resolve_auroc_lift(frame)
    frame["auprc_lift"] = _resolve_auprc_lift(frame)
    return frame


def _resolve_auroc_lift(frame: pd.DataFrame) -> pd.Series:
    if "auroc_lift" in frame.columns:
        return pd.to_numeric(frame["auroc_lift"], errors="coerce")
    return pd.to_numeric(frame["auroc"], errors="coerce") / 0.5


def _resolve_auprc_lift(frame: pd.DataFrame) -> pd.Series:
    if "auprc_lift" in frame.columns:
        return pd.to_numeric(frame["auprc_lift"], errors="coerce")
    if "positive_rate" not in frame.columns:
        return pd.Series(np.nan, index=frame.index)
    auprc = pd.to_numeric(frame["auprc"], errors="coerce")
    positive_rate = pd.to_numeric(frame["positive_rate"], errors="coerce")
    return auprc / positive_rate.where(positive_rate > 0)


def _draw_metric(
    frame: pd.DataFrame,
    *,
    metric: str,
    disease_order: list[str],
    model_order: list[str],
    output_path: Path,
) -> None:
    pivot = _metric_pivot(frame, metric, disease_order, model_order)
    x = np.arange(len(disease_order))
    width = min(0.8 / max(len(model_order), 1), 0.22)
    offsets = (np.arange(len(model_order)) - (len(model_order) - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=160)
    colors = plt.get_cmap("tab10").colors
    for index, model in enumerate(model_order):
        values = pivot[model].to_numpy(dtype=float)
        bars = ax.bar(
            x + offsets[index],
            values,
            width=width,
            label=model,
            color=colors[index % len(colors)],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, value in zip(bars, values):
            if pd.notna(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.008,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

    ax.set_title(f"Model Comparison: {_pretty_metric(metric)}", fontsize=15, pad=14)
    ax.set_ylabel(_pretty_metric(metric))
    ax.set_ylim(0, _metric_ymax(pivot))
    ax.set_xticks(x)
    ax.set_xticklabels([_pretty_disease(disease) for disease in disease_order], rotation=25, ha="right")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _draw_both(
    frame: pd.DataFrame,
    *,
    disease_order: list[str],
    model_order: list[str],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), dpi=160, sharex=True)
    x = np.arange(len(disease_order))
    width = min(0.8 / max(len(model_order), 1), 0.22)
    offsets = (np.arange(len(model_order)) - (len(model_order) - 1) / 2.0) * width
    colors = plt.get_cmap("tab10").colors

    for ax, metric in zip(axes, ("auroc_lift", "auprc_lift")):
        pivot = _metric_pivot(frame, metric, disease_order, model_order)
        for index, model in enumerate(model_order):
            ax.bar(
                x + offsets[index],
                pivot[model].to_numpy(dtype=float),
                width=width,
                label=model,
                color=colors[index % len(colors)],
                edgecolor="white",
                linewidth=0.8,
            )
        ax.set_title(_pretty_metric(metric), fontsize=13, pad=10)
        ax.set_ylabel(_pretty_metric(metric))
        ax.set_ylim(0, _metric_ymax(pivot))
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([_pretty_disease(disease) for disease in disease_order], rotation=25, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="lower center")
    fig.suptitle("Model Comparison: AUROC Lift and AUPRC Lift", fontsize=16, y=0.98)
    fig.tight_layout(rect=[0, 0.07, 1, 0.96])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _metric_pivot(
    frame: pd.DataFrame,
    metric: str,
    disease_order: list[str],
    model_order: list[str],
) -> pd.DataFrame:
    pivot = frame.pivot_table(
        index="disease",
        columns="model",
        values=metric,
        aggfunc="first",
        observed=False,
    )
    return pivot.reindex(index=disease_order, columns=model_order)


def _pretty_disease(name: str) -> str:
    return name.replace("_", " ").title()


def _pretty_metric(metric: str) -> str:
    return metric.replace("_", " ").upper()


def _metric_ymax(pivot: pd.DataFrame) -> float:
    values = pivot.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    return max(1.0, float(finite.max()) * 1.15)


if __name__ == "__main__":
    main()
