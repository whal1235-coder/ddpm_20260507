"""Create a polished summary PNG for important source association comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    args = _parse_args()
    comparison = pd.read_csv(args.comparison_csv)
    output_path = Path(args.output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _plot_pretty(comparison, output_path=output_path)
    print(f"saved {output_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison-csv", required=True)
    parser.add_argument("--output-png", required=True)
    return parser.parse_args()


def _plot_pretty(comparison: pd.DataFrame, *, output_path: Path) -> None:
    test_col = "test_data_association"
    model_cols = [col for col in comparison.columns if col.endswith("_association")]
    model_cols = [col for col in model_cols if col != test_col]
    if len(model_cols) != 1:
        raise ValueError(f"Expected exactly one model association column, got: {model_cols}")
    model_col = model_cols[0]

    frame = comparison.copy()
    frame["label"] = frame["disease"].map(_pretty_disease) + " | " + frame["variable"]
    frame["abs_error"] = (frame[model_col].abs() - frame[test_col].abs()).abs()
    frame["signed_delta"] = frame[model_col] - frame[test_col]
    frame = frame.sort_values("abs_error", ascending=True).reset_index(drop=True)

    y = np.arange(len(frame))
    fig = plt.figure(figsize=(15, 9), dpi=180)
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[2.15, 1.0],
        left=0.18,
        right=0.97,
        top=0.88,
        bottom=0.1,
        wspace=0.18,
    )
    ax_compare = fig.add_subplot(grid[0, 0])
    ax_error = fig.add_subplot(grid[0, 1], sharey=ax_compare)

    fig.suptitle(
        "Important Source Association: Real Data vs DDPM Train Scores",
        x=0.18,
        y=0.965,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.18,
        0.925,
        "Signed association. Right panel shows absolute association mismatch.",
        ha="left",
        va="center",
        fontsize=10.5,
        color="#4b5563",
    )

    for index, row in frame.iterrows():
        ax_compare.plot(
            [row[test_col], row[model_col]],
            [index, index],
            color="#cbd5e1",
            linewidth=2.4,
            zorder=1,
        )

    ax_compare.scatter(
        frame[test_col],
        y,
        s=54,
        color="#2563eb",
        edgecolor="white",
        linewidth=0.7,
        label="Real data",
        zorder=3,
    )
    ax_compare.scatter(
        frame[model_col],
        y,
        s=54,
        color="#f97316",
        edgecolor="white",
        linewidth=0.7,
        label="DDPM score",
        zorder=3,
    )
    ax_compare.axvline(0, color="#64748b", linewidth=1.0)
    ax_compare.set_yticks(y)
    ax_compare.set_yticklabels(frame["label"], fontsize=9.2)
    ax_compare.set_xlabel("Association", fontsize=10.5)
    ax_compare.set_title("Direction and Strength", loc="left", fontsize=12, fontweight="bold")
    ax_compare.grid(axis="x", color="#e5e7eb", linewidth=0.9)
    ax_compare.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#e5e7eb",
        fontsize=9.5,
    )

    colors = np.where(frame["signed_delta"] >= 0, "#fb923c", "#60a5fa")
    ax_error.barh(y, frame["abs_error"], color=colors, edgecolor="none", height=0.62)
    ax_error.set_xlabel("|abs(DDPM) - abs(real)|", fontsize=10.5)
    ax_error.set_title("Mismatch", loc="left", fontsize=12, fontweight="bold")
    ax_error.grid(axis="x", color="#e5e7eb", linewidth=0.9)
    ax_error.tick_params(axis="y", left=False, labelleft=False)

    max_error = frame["abs_error"].max()
    for index, value in enumerate(frame["abs_error"]):
        ax_error.text(
            value + max_error * 0.025,
            index,
            f"{value:.2f}",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#374151",
        )

    for ax in (ax_compare, ax_error):
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#d1d5db")
        ax.spines["bottom"].set_color("#d1d5db")
        ax.tick_params(axis="x", labelsize=9.2, colors="#374151")
        ax.set_facecolor("white")

    x_min = min(float(frame[test_col].min()), float(frame[model_col].min()), -0.05)
    x_max = max(float(frame[test_col].max()), float(frame[model_col].max()), 0.05)
    padding = (x_max - x_min) * 0.1
    ax_compare.set_xlim(x_min - padding, x_max + padding)
    ax_error.set_xlim(0, max_error * 1.22 if max_error > 0 else 1)

    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _pretty_disease(name: str) -> str:
    return name.replace("_", " ").title()


if __name__ == "__main__":
    main()
