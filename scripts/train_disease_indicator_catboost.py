"""Train disease-wise joint CatBoost models for rule indicators."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from ddpm_knhanes.config import load_config


DISEASE_TARGETS = {
    "diabetes": ["HE_glu", "HE_HbA1c"],
    "hypertension": ["HE_sbp", "HE_dbp"],
    "dyslipidemia": ["HE_chol", "HE_TG", "HE_HDL_st2"],
    "liver_disease": ["HE_ast", "HE_alt"],
    "hepatitis_b": ["HE_hepaB"],
    "hepatitis_c": ["HE_hepaC"],
    "kidney_disease": ["HE_crea", "HE_Upro"],
    "anemia": ["HE_HB"],
}
DISEASES = tuple(DISEASE_TARGETS)
INDICATOR_TARGETS = tuple(dict.fromkeys(target for targets in DISEASE_TARGETS.values() for target in targets))


def main() -> None:
    args = _parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    _apply_overrides(config, args)

    train, valid, test, info = _load_data(config)
    features = list(info["features"])
    source_categorical = list(info["categorical_features"])
    numerical_targets = set(info["numerical_targets"])
    categorical_targets = set(info["categorical_targets"])
    diseases = args.diseases or list(DISEASES)

    output_dir = Path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / config_path.name)

    valid_predictions = pd.DataFrame({"row_id": valid.index.to_numpy()})
    test_predictions = pd.DataFrame({"row_id": test.index.to_numpy()})
    disease_summary_rows = []
    target_metric_rows = []

    for disease in diseases:
        print(f"start disease={disease}", flush=True)
        disease_dir = output_dir / disease
        disease_dir.mkdir(parents=True, exist_ok=True)
        targets = DISEASE_TARGETS[disease]
        num_targets = [target for target in targets if target in numerical_targets]
        cat_targets = [target for target in targets if target in categorical_targets]

        if num_targets:
            result = _train_numerical_joint(
                disease=disease,
                targets=num_targets,
                train=train,
                valid=valid,
                test=test,
                features=features,
                source_categorical=source_categorical,
                config=config,
                output_dir=disease_dir,
            )
            for target, pred in result["valid_predictions"].items():
                valid_predictions[target] = pred
            for target, pred in result["test_predictions"].items():
                test_predictions[target] = pred
            target_metric_rows.extend(result["target_metrics"])

        if cat_targets:
            result = _train_categorical_joint(
                disease=disease,
                targets=cat_targets,
                train=train,
                valid=valid,
                test=test,
                features=features,
                source_categorical=source_categorical,
                config=config,
                output_dir=disease_dir,
            )
            for target, pred in result["valid_predictions"].items():
                valid_predictions[target] = pred
            for target, pred in result["test_predictions"].items():
                test_predictions[target] = pred
            target_metric_rows.extend(result["target_metrics"])

        disease_summary_rows.append({"disease": disease, "targets": ",".join(targets)})

    missing = [target for target in INDICATOR_TARGETS if target not in test_predictions.columns]
    if missing:
        raise ValueError(f"Missing predictions for indicators: {missing}")

    valid_predictions.to_csv(output_dir / "valid_predictions_all.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions_all.csv", index=False)
    target_metrics = pd.DataFrame(target_metric_rows)
    target_metrics.to_csv(output_dir / "target_metrics.csv", index=False)

    valid_disease_summary = _evaluate_split(valid, valid_predictions, prefix="valid")
    test_disease_summary = _evaluate_split(test, test_predictions, prefix="test")
    summary = valid_disease_summary.merge(test_disease_summary, on="disease")
    summary = pd.DataFrame(disease_summary_rows).merge(summary, on="disease")
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved summary: {output_dir / 'summary.csv'}")
    print(f"saved target metrics: {output_dir / 'target_metrics.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_disease_indicator_catboost.yaml")
    parser.add_argument("--diseases", nargs="+")
    parser.add_argument("--output-dir")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--task-type", choices=["CPU", "GPU"])
    parser.add_argument("--devices")
    return parser.parse_args()


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.output_dir:
        config.setdefault("output", {})["output_dir"] = args.output_dir
    for section in ["regressor", "classifier"]:
        if args.iterations is not None:
            config.setdefault(section, {})["iterations"] = args.iterations
        if args.task_type:
            config.setdefault(section, {})["task_type"] = args.task_type
        if args.devices:
            config.setdefault(section, {})["devices"] = args.devices


def _load_data(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    data = config["data"]
    train = pd.read_parquet(data["train_path"])
    valid = pd.read_parquet(data["valid_path"])
    test = pd.read_parquet(data["test_path"])
    with Path(data["feature_info_path"]).open("r", encoding="utf-8") as file:
        info = json.load(file)
    return train, valid, test, info


def _train_numerical_joint(
    *,
    disease: str,
    targets: list[str],
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    source_categorical: list[str],
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    train_known = _filter_known_targets(train, targets)
    valid_known = _filter_known_targets(valid, targets)
    test_known = _filter_known_targets(test, targets)
    if train_known.empty or valid_known.empty or test_known.empty:
        raise ValueError(f"{disease}: empty numerical split after filtering {targets}")

    train_pool = _make_pool(train_known, features, source_categorical, label=train_known[targets])
    valid_pool = _make_pool(valid_known, features, source_categorical, label=valid_known[targets])
    test_pool = _make_pool(test_known, features, source_categorical, label=test_known[targets])
    valid_feature_pool = _make_pool(valid, features, source_categorical)
    test_feature_pool = _make_pool(test, features, source_categorical)

    params = _regressor_params(config["regressor"], multi_target=len(targets) > 1)
    model = CatBoostRegressor(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
    model_path = output_dir / "numerical_model.cbm"
    model.save_model(model_path)

    valid_pred_known = _as_2d_prediction(model.predict(valid_pool), len(targets))
    test_pred_known = _as_2d_prediction(model.predict(test_pool), len(targets))
    valid_pred_all = _as_2d_prediction(model.predict(valid_feature_pool), len(targets))
    test_pred_all = _as_2d_prediction(model.predict(test_feature_pool), len(targets))

    target_metrics = []
    valid_predictions = {}
    test_predictions = {}
    best_iteration = _best_iteration(model)
    for idx, target in enumerate(targets):
        target_metrics.extend(
            [
                {
                    "disease": disease,
                    "target": target,
                    "split": "valid",
                    "model_type": "joint_regressor" if len(targets) > 1 else "regressor",
                    "best_iteration": best_iteration,
                    **_regression_metrics(valid_known[target], valid_pred_known[:, idx]),
                },
                {
                    "disease": disease,
                    "target": target,
                    "split": "test",
                    "model_type": "joint_regressor" if len(targets) > 1 else "regressor",
                    "best_iteration": best_iteration,
                    **_regression_metrics(test_known[target], test_pred_known[:, idx]),
                },
            ]
        )
        valid_predictions[target] = valid_pred_all[:, idx]
        test_predictions[target] = test_pred_all[:, idx]

    return {
        "valid_predictions": valid_predictions,
        "test_predictions": test_predictions,
        "target_metrics": target_metrics,
    }


def _train_categorical_joint(
    *,
    disease: str,
    targets: list[str],
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    source_categorical: list[str],
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    train_known = _filter_known_targets(train, targets)
    valid_known = _filter_known_targets(valid, targets)
    test_known = _filter_known_targets(test, targets)
    if train_known.empty or valid_known.empty or test_known.empty:
        raise ValueError(f"{disease}: empty categorical split after filtering {targets}")

    train_label = _combine_categorical_targets(train_known, targets)
    valid_label = _combine_categorical_targets(valid_known, targets)
    test_label = _combine_categorical_targets(test_known, targets)
    train_pool = _make_pool(train_known, features, source_categorical, label=train_label)
    valid_pool = _make_pool(valid_known, features, source_categorical, label=valid_label)
    test_pool = _make_pool(test_known, features, source_categorical, label=test_label)
    valid_feature_pool = _make_pool(valid, features, source_categorical)
    test_feature_pool = _make_pool(test, features, source_categorical)

    params = _classifier_params(config["classifier"], train_label)
    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
    model_path = output_dir / "categorical_model.cbm"
    model.save_model(model_path)

    valid_pred_known = pd.Series(model.predict(valid_pool).reshape(-1), index=valid_known.index).astype(str)
    test_pred_known = pd.Series(model.predict(test_pool).reshape(-1), index=test_known.index).astype(str)
    valid_pred_all = pd.Series(model.predict(valid_feature_pool).reshape(-1), index=valid.index).astype(str)
    test_pred_all = pd.Series(model.predict(test_feature_pool).reshape(-1), index=test.index).astype(str)

    target_metrics = []
    valid_predictions = _split_categorical_predictions(valid_pred_all, targets)
    test_predictions = _split_categorical_predictions(test_pred_all, targets)
    valid_known_split = _split_categorical_predictions(valid_pred_known, targets)
    test_known_split = _split_categorical_predictions(test_pred_known, targets)
    best_iteration = _best_iteration(model)
    for target in targets:
        target_metrics.extend(
            [
                {
                    "disease": disease,
                    "target": target,
                    "split": "valid",
                    "model_type": "joint_classifier" if len(targets) > 1 else "classifier",
                    "best_iteration": best_iteration,
                    **_classification_metrics(
                        valid_known[target].astype(str).to_numpy(),
                        valid_known_split[target].astype(str).to_numpy(),
                    ),
                },
                {
                    "disease": disease,
                    "target": target,
                    "split": "test",
                    "model_type": "joint_classifier" if len(targets) > 1 else "classifier",
                    "best_iteration": best_iteration,
                    **_classification_metrics(
                        test_known[target].astype(str).to_numpy(),
                        test_known_split[target].astype(str).to_numpy(),
                    ),
                },
            ]
        )

    return {
        "valid_predictions": valid_predictions,
        "test_predictions": test_predictions,
        "target_metrics": target_metrics,
    }


def _filter_known_targets(data: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    return data.loc[data[targets].notna().all(axis=1)]


def _make_pool(
    data: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
    label: Any | None = None,
) -> Pool:
    x = data[features].copy()
    for column in categorical_features:
        x[column] = x[column].fillna("__MISSING__").astype(str)
    return Pool(data=x, label=label, cat_features=categorical_features)


def _regressor_params(config: dict[str, Any], *, multi_target: bool) -> dict[str, Any]:
    params = _filter_params(
        config,
        {
            "iterations",
            "learning_rate",
            "depth",
            "random_seed",
            "early_stopping_rounds",
            "task_type",
            "devices",
            "verbose",
            "thread_count",
            "l2_leaf_reg",
            "random_strength",
            "bagging_temperature",
            "border_count",
        },
    )
    params["loss_function"] = "MultiRMSE" if multi_target else "RMSE"
    params["eval_metric"] = "MultiRMSE" if multi_target else "RMSE"
    return params


def _classifier_params(config: dict[str, Any], y: pd.Series) -> dict[str, Any]:
    params = _filter_params(
        config,
        {
            "iterations",
            "learning_rate",
            "depth",
            "loss_function",
            "eval_metric",
            "auto_class_weights",
            "random_seed",
            "early_stopping_rounds",
            "task_type",
            "devices",
            "verbose",
            "thread_count",
            "l2_leaf_reg",
            "random_strength",
            "bagging_temperature",
            "border_count",
        },
    )
    if y.nunique() > 2:
        params["loss_function"] = "MultiClass"
        params["eval_metric"] = "MultiClass"
    return params


def _filter_params(config: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key in allowed and value is not None}


def _best_iteration(model: CatBoostClassifier | CatBoostRegressor) -> int:
    best_iteration = model.get_best_iteration()
    if best_iteration is None:
        return int(model.tree_count_ - 1)
    return int(best_iteration)


def _as_2d_prediction(prediction: np.ndarray, n_targets: int) -> np.ndarray:
    pred = np.asarray(prediction, dtype="float64")
    if n_targets == 1:
        return pred.reshape(-1, 1)
    if pred.ndim != 2 or pred.shape[1] != n_targets:
        raise ValueError(f"Expected prediction shape (*, {n_targets}), got {pred.shape}")
    return pred


def _combine_categorical_targets(data: pd.DataFrame, targets: list[str]) -> pd.Series:
    return data[targets].astype(str).agg("||".join, axis=1)


def _split_categorical_predictions(prediction: pd.Series, targets: list[str]) -> dict[str, pd.Series]:
    if len(targets) == 1:
        return {targets[0]: prediction.astype(str)}
    split = prediction.astype(str).str.split(r"\|\|", expand=True)
    if split.shape[1] != len(targets):
        raise ValueError(f"Cannot split joint categorical prediction for {targets}")
    return {target: split.iloc[:, idx].astype(str) for idx, target in enumerate(targets)}


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y = y_true.astype("float64").to_numpy()
    pred = np.asarray(y_pred, dtype="float64")
    return {
        "n": int(len(y)),
        "rmse": float(mean_squared_error(y, pred) ** 0.5),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
    }


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "rmse": np.nan,
        "mae": np.nan,
        "r2": np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _evaluate_split(data: pd.DataFrame, predictions: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    true_labels = _label_diseases(data)
    pred_inputs = predictions.drop(columns=["row_id"], errors="ignore").copy()
    pred_inputs["helper__age"] = data["helper__age"].reset_index(drop=True)
    pred_inputs["helper__sex"] = data["helper__sex"].reset_index(drop=True).astype(str)
    pred_labels = _label_diseases(pred_inputs)
    rows = []
    for disease in DISEASES:
        valid = true_labels[disease].notna() & pred_labels[disease].notna()
        y_true = true_labels.loc[valid, disease].astype("int64").to_numpy()
        y_pred = pred_labels.loc[valid, disease].astype("int64").to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "disease": disease,
                f"{prefix}_rows": int(valid.sum()),
                f"{prefix}_positive": int(y_true.sum()),
                f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
                f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
                f"{prefix}_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
                f"{prefix}_specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
                f"{prefix}_true_negative": int(tn),
                f"{prefix}_false_positive": int(fp),
                f"{prefix}_false_negative": int(fn),
                f"{prefix}_true_positive": int(tp),
            }
        )
    return pd.DataFrame(rows)


def _label_diseases(data: pd.DataFrame) -> pd.DataFrame:
    sex = data["helper__sex"].map(_normalize_cat)
    age = pd.to_numeric(data["helper__age"], errors="coerce")
    egfr = _egfr(
        creatinine=pd.to_numeric(data["HE_crea"], errors="coerce"),
        age=age,
        sex=sex,
    )
    criteria = {
        "diabetes": [
            _ge(data["HE_glu"], 126.0),
            _ge(data["HE_HbA1c"], 6.5),
        ],
        "hypertension": [
            _ge(data["HE_sbp"], 140.0),
            _ge(data["HE_dbp"], 90.0),
        ],
        "dyslipidemia": [
            _ge(data["HE_chol"], 240.0),
            _ge(data["HE_TG"], 200.0),
            _low_hdl(data["HE_HDL_st2"], sex),
        ],
        "liver_disease": [
            _ge(data["HE_ast"], 40.0),
            _ge(data["HE_alt"], 40.0),
        ],
        "hepatitis_b": [
            _eq_cat(data["HE_hepaB"], "1"),
        ],
        "hepatitis_c": [
            _eq_cat(data["HE_hepaC"], "1"),
        ],
        "kidney_disease": [
            (egfr < 60.0, egfr.notna()),
            _ge_cat(data["HE_Upro"], 3.0),
        ],
        "anemia": [
            _anemia(data["HE_HB"], sex),
        ],
    }
    labels = {}
    for disease, disease_criteria in criteria.items():
        label, _ = _combine_or(disease_criteria)
        labels[disease] = label
    return pd.DataFrame(labels)


def _ge(values: pd.Series, threshold: float) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric >= threshold, numeric.notna()


def _eq_cat(values: pd.Series, target: str) -> tuple[pd.Series, pd.Series]:
    normalized = values.map(_normalize_cat)
    return normalized == target, normalized.notna()


def _ge_cat(values: pd.Series, threshold: float) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(values.map(_normalize_cat), errors="coerce")
    return numeric >= threshold, numeric.notna()


def _low_hdl(hdl: pd.Series, sex: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(hdl, errors="coerce")
    male = sex == "1"
    female = sex == "2"
    observed = numeric.notna() & sex.notna() & (male | female)
    values = (male & (numeric < 40.0)) | (female & (numeric < 50.0))
    return values, observed


def _anemia(hemoglobin: pd.Series, sex: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(hemoglobin, errors="coerce")
    male = sex == "1"
    female = sex == "2"
    observed = numeric.notna() & sex.notna() & (male | female)
    values = (male & (numeric < 13.0)) | (female & (numeric < 12.0))
    return values, observed


def _egfr(creatinine: pd.Series, age: pd.Series, sex: pd.Series) -> pd.Series:
    male = sex == "1"
    female = sex == "2"
    observed = creatinine.notna() & age.notna() & sex.notna() & (male | female)
    kappa = pd.Series(np.where(female, 0.7, 0.9), index=creatinine.index)
    alpha = pd.Series(np.where(female, -0.241, -0.302), index=creatinine.index)
    sex_factor = pd.Series(np.where(female, 1.012, 1.0), index=creatinine.index)
    values = (
        142.0
        * np.minimum(creatinine / kappa, 1.0) ** alpha
        * np.maximum(creatinine / kappa, 1.0) ** -1.200
        * 0.9938 ** age
        * sex_factor
    )
    return values.where(observed)


def _combine_or(criteria: list[tuple[pd.Series, pd.Series]]) -> tuple[pd.Series, pd.Series]:
    values = pd.concat([value.fillna(False) for value, _ in criteria], axis=1)
    observed = pd.concat([obs.fillna(False) for _, obs in criteria], axis=1)
    positive = values.any(axis=1)
    negative = (~positive) & observed.any(axis=1)
    labels = pd.Series(pd.NA, index=positive.index, dtype="Int64")
    labels.loc[positive] = 1
    labels.loc[negative] = 0
    return labels, observed.sum(axis=1).astype("int64")


def _normalize_cat(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        return text
    if numeric.is_integer():
        return str(int(numeric))
    return str(numeric)


if __name__ == "__main__":
    main()
