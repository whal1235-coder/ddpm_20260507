"""Create all-row indicator predictions from saved CatBoost models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool


INDICATOR_TARGETS = (
    "HE_glu",
    "HE_HbA1c",
    "HE_sbp",
    "HE_dbp",
    "HE_chol",
    "HE_TG",
    "HE_HDL_st2",
    "HE_ast",
    "HE_alt",
    "HE_hepaB",
    "HE_hepaC",
    "HE_crea",
    "HE_Upro",
    "HE_HB",
)


def main() -> None:
    args = _parse_args()
    prediction_root = Path(args.prediction_root)
    test, info = _load_data(args.indicator_data_path, args.feature_info_path)
    features = list(info["features"])
    categorical_features = list(info["categorical_features"])
    categorical_targets = set(info["categorical_targets"])
    pool = _make_feature_pool(test, features, categorical_features)

    for target in INDICATOR_TARGETS:
        target_dir = _find_target_dir(prediction_root, target)
        model_path = target_dir / "model.cbm"
        if target in categorical_targets:
            model = CatBoostClassifier()
            model.load_model(model_path)
            pred = model.predict(pool).reshape(-1)
            proba = model.predict_proba(pool)
            _write_all_classification_predictions(
                target_dir / "test_predictions_all.csv",
                test.index.to_numpy(),
                pred,
                proba,
                list(model.classes_),
            )
        else:
            model = CatBoostRegressor()
            model.load_model(model_path)
            pred = model.predict(pool)
            transformer_path = target_dir / "target_transformer.joblib"
            if transformer_path.exists():
                transformer = joblib.load(transformer_path)
                pred = transformer.inverse_transform(
                    np.asarray(pred, dtype="float64").reshape(-1, 1)
                ).reshape(-1)
            _write_all_predictions(
                target_dir / "test_predictions_all.csv",
                test.index.to_numpy(),
                pred,
            )
        print(f"saved {target_dir / 'test_predictions_all.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prediction-root",
        default="outputs/indicator_prediction/catboost_parallel",
    )
    parser.add_argument(
        "--indicator-data-path",
        default="datasets/preprocessed/indicators/test.parquet",
    )
    parser.add_argument(
        "--feature-info-path",
        default="datasets/preprocessed/indicators/feature_info.json",
    )
    return parser.parse_args()


def _load_data(data_path: str, info_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = pd.read_parquet(data_path)
    with Path(info_path).open("r", encoding="utf-8") as file:
        info = json.load(file)
    return data, info


def _make_feature_pool(
    data: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
) -> Pool:
    x = data[features].copy()
    for column in categorical_features:
        x[column] = x[column].fillna("__MISSING__").astype(str)
    return Pool(data=x, cat_features=categorical_features)


def _find_target_dir(prediction_root: Path, target: str) -> Path:
    candidates = [
        prediction_root / target / target,
        prediction_root / target,
    ]
    for candidate in candidates:
        if (candidate / "model.cbm").exists():
            return candidate
    raise FileNotFoundError(
        f"Missing saved model for {target}. Tried: "
        + ", ".join(str(candidate / "model.cbm") for candidate in candidates)
    )


def _write_all_predictions(path: Path, row_id: object, y_pred: object) -> None:
    pd.DataFrame({"row_id": row_id, "y_pred": y_pred}).to_csv(path, index=False)


def _write_all_classification_predictions(
    path: Path,
    row_id: object,
    y_pred: object,
    y_proba: object,
    classes: list[Any],
) -> None:
    frame = pd.DataFrame({"row_id": row_id, "y_pred": y_pred})
    for index, class_value in enumerate(classes):
        frame[f"prob_{class_value}"] = y_proba[:, index]
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    main()
