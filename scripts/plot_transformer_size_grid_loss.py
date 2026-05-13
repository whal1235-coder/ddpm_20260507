"""Plot transformer size-grid losses from experiment metrics."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RUN_PATTERN = re.compile(r"n_layer(?P<n_layers>\d+)_d_model(?P<d_model>\d+)$")


def main() -> None:
    args = _parse_args()
    input_root = Path(args.input_root)
    output_path = Path(args.output)
    summary_path = Path(args.summary)

    summary = _collect_summary(input_root)
    if summary.empty:
        raise ValueError(f"No metrics.csv files found under {input_root}")

    summary = summary.sort_values(["n_layers", "d_model"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    _plot_heatmaps(summary, output_path)
    print(f"wrote: {output_path}")
    print(f"wrote: {summary_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        default="outputs/transformer_experiments",
        help="Root directory containing n_layer*_d_model* experiment folders.",
    )
    parser.add_argument(
        "--output",
        default="outputs/transformer_experiments/loss_by_model_size.png",
        help="Output figure path.",
    )
    parser.add_argument(
        "--summary",
        default="outputs/transformer_experiments/loss_by_model_size.csv",
        help="Output summary CSV path.",
    )
    return parser.parse_args()


def _collect_summary(input_root: Path) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for metrics_path in sorted(input_root.glob("n_layer*_d_model*/metrics.csv")):
        match = RUN_PATTERN.match(metrics_path.parent.name)
        if match is None:
            continue
        metrics = pd.read_csv(metrics_path)
        train_metrics = metrics[metrics["split"] == "train"].copy()
        valid_metrics = metrics[metrics["split"] == "valid"].copy()
        if train_metrics.empty and valid_metrics.empty:
            continue

        row: dict[str, float | int | str] = {
            "run": metrics_path.parent.name,
            "n_layers": int(match.group("n_layers")),
            "d_model": int(match.group("d_model")),
            "dim_feedforward": int(match.group("d_model")) * 4,
        }
        if not train_metrics.empty:
            final_train = train_metrics.sort_values("step").iloc[-1]
            row["final_train_step"] = int(final_train["step"])
            row["final_train_loss"] = float(final_train["loss"])
        if not valid_metrics.empty:
            valid_metrics = valid_metrics.sort_values("step")
            best_valid = valid_metrics.loc[valid_metrics["loss"].idxmin()]
            final_valid = valid_metrics.iloc[-1]
            row["best_valid_step"] = int(best_valid["step"])
            row["best_valid_loss"] = float(best_valid["loss"])
            row["final_valid_step"] = int(final_valid["step"])
            row["final_valid_loss"] = float(final_valid["loss"])
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_heatmaps(summary: pd.DataFrame, output_path: Path) -> None:
    d_models = sorted(summary["d_model"].unique(), reverse=True)
    n_layers = sorted(summary["n_layers"].unique(), reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for axis, column, title in [
        (axes[0], "best_valid_loss", "Best validation loss"),
        (axes[1], "final_valid_loss", "Final validation loss"),
    ]:
        matrix = _to_matrix(summary, n_layers, d_models, column)
        image = axis.imshow(matrix, cmap="viridis_r", aspect="auto")
        axis.set_title(title)
        axis.set_xlabel("d_model")
        axis.set_ylabel("n_layers")
        axis.set_xticks(np.arange(len(d_models)), labels=[str(value) for value in d_models])
        axis.set_yticks(np.arange(len(n_layers)), labels=[str(value) for value in n_layers])
        _annotate_matrix(axis, matrix)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.suptitle("Transformer size grid loss")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _to_matrix(
    summary: pd.DataFrame,
    n_layers: list[int],
    d_models: list[int],
    column: str,
) -> np.ndarray:
    matrix = np.full((len(n_layers), len(d_models)), np.nan, dtype=float)
    for row_idx, n_layer in enumerate(n_layers):
        for col_idx, d_model in enumerate(d_models):
            match = summary[
                (summary["n_layers"] == n_layer) & (summary["d_model"] == d_model)
            ]
            if not match.empty and column in match:
                matrix[row_idx, col_idx] = float(match.iloc[0][column])
    return matrix


def _annotate_matrix(axis: plt.Axes, matrix: np.ndarray) -> None:
    finite_values = matrix[np.isfinite(matrix)]
    midpoint = float(np.nanmean(finite_values)) if finite_values.size else 0.0
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            if not np.isfinite(value):
                label = "NA"
                color = "black"
            else:
                label = f"{value:.3f}"
                color = "white" if value < midpoint else "black"
            axis.text(col_idx, row_idx, label, ha="center", va="center", color=color)


if __name__ == "__main__":
    main()
