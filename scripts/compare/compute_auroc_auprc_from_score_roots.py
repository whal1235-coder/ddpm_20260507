"""Compute AUROC/AUPRC for arbitrary model score roots."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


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

    score_roots = [_parse_label_path(value) for value in args.score_root]
    rows = []
    for model, score_root in score_roots:
        for disease in args.diseases:
            predictions = _load_predictions(score_root, disease=disease)
            rows.append(_compute_metrics(model, disease, predictions))

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "auroc_auprc_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved summary: {output_dir / 'auroc_auprc_summary.csv'}")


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


def _load_predictions(score_root: Path, *, disease: str) -> pd.DataFrame:
    path = score_root / f"{disease}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    frame = pd.read_csv(path)
    return _standardize_columns(
        frame,
        y_true_column="y_true",
        y_score_column=_find_score_column(frame),
    )


def _find_score_column(frame: pd.DataFrame) -> str:
    for column in ("y_score", "disease_probability", "y_probability"):
        if column in frame.columns:
            return column
    raise ValueError(
        "Prediction file must contain one of: "
        "y_score, disease_probability, y_probability"
    )


def _standardize_columns(
    frame: pd.DataFrame,
    *,
    y_true_column: str,
    y_score_column: str,
) -> pd.DataFrame:
    missing = [
        column
        for column in (y_true_column, y_score_column)
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"Prediction file is missing columns: {missing}")
    return pd.DataFrame(
        {
            "y_true": frame[y_true_column],
            "y_score": frame[y_score_column],
        }
    )


def _compute_metrics(
    model: str,
    disease: str,
    predictions: pd.DataFrame,
) -> dict[str, float | int | str]:
    valid = predictions["y_true"].notna() & predictions["y_score"].notna()
    y_true = predictions.loc[valid, "y_true"].astype("int64").to_numpy()
    y_score = predictions.loc[valid, "y_score"].astype("float64").to_numpy()
    has_two_classes = len(np.unique(y_true)) == 2
    positive_rate = float(y_true.mean()) if len(y_true) else np.nan
    auroc = float(roc_auc_score(y_true, y_score)) if has_two_classes else np.nan
    auprc = (
        float(average_precision_score(y_true, y_score))
        if has_two_classes
        else np.nan
    )
    return {
        "model": model,
        "disease": disease,
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()) if len(y_true) else 0,
        "positive_rate": positive_rate,
        "auroc": auroc,
        "auroc_lift": auroc / 0.5 if np.isfinite(auroc) else np.nan,
        "auprc": auprc,
        "auprc_lift": (
            auprc / positive_rate
            if np.isfinite(auprc) and np.isfinite(positive_rate) and positive_rate > 0
            else np.nan
        ),
    }


if __name__ == "__main__":
    main()
