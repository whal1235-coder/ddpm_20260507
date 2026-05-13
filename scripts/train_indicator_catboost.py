"""Train target-wise CatBoost models for disease-rule measurement indicators."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import QuantileTransformer

from ddpm_knhanes.config import load_config


def main() -> None:
    args = _parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    _apply_overrides(config, args)

    train, valid, test, info = _load_data(config)
    features = list(info["features"])
    source_categorical = list(info["categorical_features"])
    targets = _resolve_targets(args, info)
    numerical_targets = set(info["numerical_targets"])
    categorical_targets = set(info["categorical_targets"])

    output_dir = Path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / config_path.name)

    summary_rows = []
    for target in targets:
        print(f"start target={target}", flush=True)
        target_dir = output_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)

        train_target = _filter_known_target(train, target)
        valid_target = _filter_known_target(valid, target)
        test_target = _filter_known_target(test, target)
        if len(train_target) == 0 or len(valid_target) == 0 or len(test_target) == 0:
            print(f"skip target={target}: empty split after dropping missing targets")
            continue

        train_pool = _make_pool(train_target, features, source_categorical, target)
        valid_pool = _make_pool(valid_target, features, source_categorical, target)
        test_pool = _make_pool(test_target, features, source_categorical, target)
        valid_feature_pool = _make_feature_pool(valid, features, source_categorical)
        test_feature_pool = _make_feature_pool(test, features, source_categorical)

        if target in numerical_targets:
            transformer = _fit_numerical_target_transformer(
                train_target[target],
                config,
            )
            if transformer is not None:
                train_model = _with_transformed_target(train_target, target, transformer)
                valid_model = _with_transformed_target(valid_target, target, transformer)
                test_model = _with_transformed_target(test_target, target, transformer)
                train_pool = _make_pool(train_model, features, source_categorical, target)
                valid_pool = _make_pool(valid_model, features, source_categorical, target)
                test_pool = _make_pool(test_model, features, source_categorical, target)
                joblib.dump(transformer, target_dir / "target_transformer.joblib")
            target_transform = _target_transform_name(transformer)
            model = CatBoostRegressor(**_regressor_params(config["regressor"]))
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            model_path = target_dir / "model.cbm"
            model.save_model(model_path)

            valid_pred = _inverse_transform_prediction(model.predict(valid_pool), transformer)
            test_pred = _inverse_transform_prediction(model.predict(test_pool), transformer)
            valid_pred_all = _inverse_transform_prediction(
                model.predict(valid_feature_pool),
                transformer,
            )
            test_pred_all = _inverse_transform_prediction(
                model.predict(test_feature_pool),
                transformer,
            )
            metrics = {
                **_prefix("valid", _regression_metrics(valid_target[target], valid_pred)),
                **_prefix("test", _regression_metrics(test_target[target], test_pred)),
            }
            _write_predictions(
                target_dir / "valid_predictions.csv",
                valid_target.index.to_numpy(),
                valid_target[target].to_numpy(),
                valid_pred,
            )
            _write_predictions(
                target_dir / "test_predictions.csv",
                test_target.index.to_numpy(),
                test_target[target].to_numpy(),
                test_pred,
            )
            _write_all_predictions(
                target_dir / "valid_predictions_all.csv",
                valid.index.to_numpy(),
                valid_pred_all,
            )
            _write_all_predictions(
                target_dir / "test_predictions_all.csv",
                test.index.to_numpy(),
                test_pred_all,
            )
            model_type = "regressor"
        elif target in categorical_targets:
            target_transform = "none"
            model = CatBoostClassifier(
                **_classifier_params(config["classifier"], train_target[target])
            )
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            model_path = target_dir / "model.cbm"
            model.save_model(model_path)

            valid_pred = model.predict(valid_pool).reshape(-1)
            test_pred = model.predict(test_pool).reshape(-1)
            valid_proba = model.predict_proba(valid_pool)
            test_proba = model.predict_proba(test_pool)
            valid_pred_all = model.predict(valid_feature_pool).reshape(-1)
            test_pred_all = model.predict(test_feature_pool).reshape(-1)
            valid_proba_all = model.predict_proba(valid_feature_pool)
            test_proba_all = model.predict_proba(test_feature_pool)
            metrics = {
                **_prefix(
                    "valid",
                    _classification_metrics(
                        valid_target[target].to_numpy(),
                        valid_pred,
                        valid_proba,
                        list(model.classes_),
                    ),
                ),
                **_prefix(
                    "test",
                    _classification_metrics(
                        test_target[target].to_numpy(),
                        test_pred,
                        test_proba,
                        list(model.classes_),
                    ),
                ),
            }
            _write_classification_predictions(
                target_dir / "valid_predictions.csv",
                valid_target.index.to_numpy(),
                valid_target[target].to_numpy(),
                valid_pred,
                valid_proba,
                list(model.classes_),
            )
            _write_classification_predictions(
                target_dir / "test_predictions.csv",
                test_target.index.to_numpy(),
                test_target[target].to_numpy(),
                test_pred,
                test_proba,
                list(model.classes_),
            )
            _write_all_classification_predictions(
                target_dir / "valid_predictions_all.csv",
                valid.index.to_numpy(),
                valid_pred_all,
                valid_proba_all,
                list(model.classes_),
            )
            _write_all_classification_predictions(
                target_dir / "test_predictions_all.csv",
                test.index.to_numpy(),
                test_pred_all,
                test_proba_all,
                list(model.classes_),
            )
            model_type = "classifier"
        else:
            raise ValueError(f"Unknown target type: {target}")

        metrics.update(
            {
                "target": target,
                "model_type": model_type,
                "target_transform": target_transform,
                "train_rows": int(len(train_target)),
                "valid_rows": int(len(valid_target)),
                "test_rows": int(len(test_target)),
                "best_iteration": _best_iteration(model),
                "model_path": str(model_path),
            }
        )
        _write_json(target_dir / "metrics.json", metrics)
        _write_feature_importance(target_dir / "feature_importance.csv", model, valid_pool, features)
        summary_rows.append(metrics)
        _print_progress(target, metrics)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(f"saved summary: {output_dir / 'summary.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_indicator_catboost.yaml")
    parser.add_argument("--target-group", choices=["first8", "last6", "all"])
    parser.add_argument("--targets", nargs="+")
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


def _load_data(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    data = config["data"]
    train = pd.read_parquet(data["train_path"])
    valid = pd.read_parquet(data["valid_path"])
    test = pd.read_parquet(data["test_path"])
    with Path(data["feature_info_path"]).open("r", encoding="utf-8") as file:
        info = json.load(file)
    return train, valid, test, info


def _resolve_targets(args: argparse.Namespace, info: dict[str, Any]) -> list[str]:
    if args.targets:
        return list(args.targets)
    if args.target_group == "first8":
        return list(info["indicator_target_first8"])
    if args.target_group == "last6":
        return list(info["indicator_target_last6"])
    return list(info["indicator_targets"])


def _filter_known_target(data: pd.DataFrame, target: str) -> pd.DataFrame:
    return data.loc[data[target].notna()]


def _make_pool(
    data: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
    target: str,
) -> Pool:
    x = data[features].copy()
    for column in categorical_features:
        x[column] = x[column].fillna("__MISSING__").astype(str)
    return Pool(data=x, label=data[target], cat_features=categorical_features)


def _make_feature_pool(
    data: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
) -> Pool:
    x = data[features].copy()
    for column in categorical_features:
        x[column] = x[column].fillna("__MISSING__").astype(str)
    return Pool(data=x, cat_features=categorical_features)


def _fit_numerical_target_transformer(
    target: pd.Series,
    config: dict[str, Any],
) -> QuantileTransformer | None:
    transform_config = config.get("target_transform") or {}
    if transform_config.get("numerical") != "gaussian_quantile":
        return None

    values = target.astype("float64").to_numpy().reshape(-1, 1)
    n_quantiles = min(1000, len(values))
    transformer = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="normal",
        random_state=int(config["regressor"].get("random_seed", 42)),
        subsample=None,
    )
    transformer.fit(values)
    return transformer


def _with_transformed_target(
    data: pd.DataFrame,
    target: str,
    transformer: QuantileTransformer,
) -> pd.DataFrame:
    transformed = data.copy()
    values = transformed[target].astype("float64").to_numpy().reshape(-1, 1)
    transformed[target] = transformer.transform(values).reshape(-1)
    return transformed


def _inverse_transform_prediction(
    prediction: np.ndarray,
    transformer: QuantileTransformer | None,
) -> np.ndarray:
    prediction = np.asarray(prediction, dtype="float64")
    if transformer is None:
        return prediction
    return transformer.inverse_transform(prediction.reshape(-1, 1)).reshape(-1)


def _target_transform_name(transformer: QuantileTransformer | None) -> str:
    if transformer is None:
        return "none"
    return "gaussian_quantile"


def _regressor_params(config: dict[str, Any]) -> dict[str, Any]:
    return _filter_params(
        config,
        {
            "iterations",
            "learning_rate",
            "depth",
            "loss_function",
            "eval_metric",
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


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y = y_true.astype("float64").to_numpy()
    pred = np.asarray(y_pred, dtype="float64")
    rmse = mean_squared_error(y, pred) ** 0.5
    mae = mean_absolute_error(y, pred)
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2_score(y, pred)),
        "mean_true": float(y.mean()),
        "mean_pred": float(pred.mean()),
        "std_true": float(y.std()),
        "std_pred": float(pred.std()),
    }


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[Any],
) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    if len(classes) == 2:
        positive_class = classes[-1]
        positive_index = classes.index(positive_class)
        y_binary = (y_true == positive_class).astype("int64")
        metrics["auroc"] = float(roc_auc_score(y_binary, y_proba[:, positive_index]))
        metrics["auprc"] = float(
            average_precision_score(y_binary, y_proba[:, positive_index])
        )
    return metrics


def _prefix(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _write_predictions(
    path: Path,
    row_id: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    pd.DataFrame({"row_id": row_id, "y_true": y_true, "y_pred": y_pred}).to_csv(
        path,
        index=False,
    )


def _write_all_predictions(path: Path, row_id: np.ndarray, y_pred: np.ndarray) -> None:
    pd.DataFrame({"row_id": row_id, "y_pred": y_pred}).to_csv(path, index=False)


def _write_classification_predictions(
    path: Path,
    row_id: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[Any],
) -> None:
    frame = pd.DataFrame({"row_id": row_id, "y_true": y_true, "y_pred": y_pred})
    for index, class_value in enumerate(classes):
        frame[f"prob_{class_value}"] = y_proba[:, index]
    frame.to_csv(path, index=False)


def _write_all_classification_predictions(
    path: Path,
    row_id: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[Any],
) -> None:
    frame = pd.DataFrame({"row_id": row_id, "y_pred": y_pred})
    for index, class_value in enumerate(classes):
        frame[f"prob_{class_value}"] = y_proba[:, index]
    frame.to_csv(path, index=False)


def _write_feature_importance(
    path: Path,
    model: CatBoostClassifier | CatBoostRegressor,
    pool: Pool,
    features: list[str],
) -> None:
    importance = model.get_feature_importance(pool, type="PredictionValuesChange")
    pd.DataFrame({"feature": features, "importance": importance}).sort_values(
        "importance",
        ascending=False,
    ).to_csv(path, index=False)


def _print_progress(target: str, metrics: dict[str, Any]) -> None:
    if metrics["model_type"] == "regressor":
        print(
            f"target={target} "
            f"test_rmse={metrics['test_rmse']:.6f} "
            f"test_mae={metrics['test_mae']:.6f} "
            f"test_r2={metrics['test_r2']:.6f}"
        )
    else:
        print(
            f"target={target} "
            f"test_accuracy={metrics['test_accuracy']:.6f} "
            f"test_balanced_accuracy={metrics['test_balanced_accuracy']:.6f}"
        )


if __name__ == "__main__":
    main()
