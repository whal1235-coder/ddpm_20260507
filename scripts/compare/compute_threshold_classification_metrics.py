"""Compute thresholded classification metrics from disease score CSV roots."""

from __future__ import annotations

import argparse
from pathlib import Path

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
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    roots = [_parse_label_path(value) for value in args.score_root]
    rows = []
    for model, root in roots:
        for disease in args.diseases:
            frame = _load_score_frame(root, disease=disease)
            rows.append(
                _compute_metrics(
                    model=model,
                    disease=disease,
                    frame=frame,
                    threshold=args.threshold,
                )
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "threshold_metrics_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved summary: {output_dir / 'threshold_metrics_summary.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-root",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Score root containing <disease>.csv files. May be repeated.",
    )
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--threshold", type=float, default=0.5)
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


def _load_score_frame(root: Path, *, disease: str) -> pd.DataFrame:
    path = root / f"{disease}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Score file not found: {path}")
    frame = pd.read_csv(path)
    score_column = _find_score_column(frame)
    missing = {"y_true", score_column}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return pd.DataFrame(
        {
            "y_true": frame["y_true"],
            "y_score": frame[score_column],
        }
    )


def _find_score_column(frame: pd.DataFrame) -> str:
    for column in ("y_score", "disease_probability", "y_probability"):
        if column in frame.columns:
            return column
    raise ValueError("Score file must contain y_score, disease_probability, or y_probability.")


def _compute_metrics(
    *,
    model: str,
    disease: str,
    frame: pd.DataFrame,
    threshold: float,
) -> dict[str, float | int | str]:
    valid = frame["y_true"].notna() & frame["y_score"].notna()
    y_true = frame.loc[valid, "y_true"].astype("int64").to_numpy()
    y_score = frame.loc[valid, "y_score"].astype("float64").to_numpy()
    y_pred = (y_score >= threshold).astype("int64")

    positive = y_true == 1
    negative = y_true == 0
    predicted_positive = y_pred == 1
    predicted_negative = y_pred == 0

    tp = int(np.sum(positive & predicted_positive))
    fn = int(np.sum(positive & predicted_negative))
    tn = int(np.sum(negative & predicted_negative))
    fp = int(np.sum(negative & predicted_positive))

    n = int(len(y_true))
    n_positive = int(np.sum(positive))
    n_negative = int(np.sum(negative))
    n_predicted_positive = int(np.sum(predicted_positive))
    return {
        "model": model,
        "disease": disease,
        "threshold": float(threshold),
        "n": n,
        "n_positive": n_positive,
        "n_negative": n_negative,
        "n_predicted_positive": n_predicted_positive,
        "positive_rate": _safe_divide(n_positive, n),
        "predicted_positive_rate": _safe_divide(n_predicted_positive, n),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": _safe_divide(tp, tp + fn),
        "recall": _safe_divide(tp, tp + fn),
        "specificity": _safe_divide(tn, tn + fp),
        "precision": _safe_divide(tp, tp + fp),
        "false_positive_rate": _safe_divide(fp, fp + tn),
        "false_negative_rate": _safe_divide(fn, fn + tp),
        "accuracy": _safe_divide(tp + tn, n),
        "balanced_accuracy": np.nanmean(
            [_safe_divide(tp, tp + fn), _safe_divide(tn, tn + fp)]
        ),
    }


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return np.nan
    return float(numerator) / float(denominator)


if __name__ == "__main__":
    main()
