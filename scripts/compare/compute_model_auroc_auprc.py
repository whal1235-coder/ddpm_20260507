"""Compute disease-wise AUROC/AUPRC from saved test-set model scores."""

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

    rows = []
    for model in args.models:
        for disease in args.diseases:
            predictions = _load_predictions(args, model=model, disease=disease)
            rows.append(_compute_metrics(model, disease, predictions))

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "auroc_auprc_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved summary: {output_dir / 'auroc_auprc_summary.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["boost", "mlp_ddpm", "transformer_ddpm"],
        default=["boost", "mlp_ddpm"],
    )
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument(
        "--boost-root",
        default="outputs/disease_prediction/catboost_prauc_balanced_parallel",
        help=(
            "Root containing <disease>_run/<disease>/test_predictions.csv "
            "from direct CatBoost disease classifiers."
        ),
    )
    parser.add_argument(
        "--mlp-ddpm-root",
        default="outputs/mlp_ddpm_disease_parallel/test_scores",
        help=(
            "Root containing one CSV per disease, e.g. diabetes.csv. "
            "Each file must have y_true and either y_score or disease_probability."
        ),
    )
    parser.add_argument(
        "--transformer-ddpm-root",
        default="outputs/ddpm_transformer_small/test_scores",
        help=(
            "Root containing one CSV per disease from a joint Transformer DDPM. "
            "Each file must have y_true and either y_score or disease_probability."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/model_comparison/auroc_auprc",
    )
    return parser.parse_args()


def _load_predictions(
    args: argparse.Namespace,
    *,
    model: str,
    disease: str,
) -> pd.DataFrame:
    if model == "boost":
        path = (
            Path(args.boost_root)
            / f"{disease}_run"
            / disease
            / "test_predictions.csv"
        )
        frame = _read_csv(path)
        return _standardize_columns(
            frame,
            y_true_column="y_true",
            y_score_column="y_probability",
        )

    if model == "mlp_ddpm":
        path = Path(args.mlp_ddpm_root) / f"{disease}.csv"
        frame = _read_csv(path)
        return _standardize_columns(
            frame,
            y_true_column="y_true",
            y_score_column=_find_score_column(frame),
        )

    if model == "transformer_ddpm":
        path = Path(args.transformer_ddpm_root) / f"{disease}.csv"
        frame = _read_csv(path)
        return _standardize_columns(
            frame,
            y_true_column="y_true",
            y_score_column=_find_score_column(frame),
        )

    raise ValueError(f"Unsupported model: {model}")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    return pd.read_csv(path)


def _find_score_column(frame: pd.DataFrame) -> str:
    for column in ("y_score", "disease_probability", "y_probability"):
        if column in frame.columns:
            return column
    raise ValueError(
        "MLP DDPM prediction file must contain one of: "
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
    return {
        "model": model,
        "disease": disease,
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()) if len(y_true) else 0,
        "positive_rate": float(y_true.mean()) if len(y_true) else np.nan,
        "auroc": float(roc_auc_score(y_true, y_score)) if has_two_classes else np.nan,
        "auprc": (
            float(average_precision_score(y_true, y_score))
            if has_two_classes
            else np.nan
        ),
    }


if __name__ == "__main__":
    main()
