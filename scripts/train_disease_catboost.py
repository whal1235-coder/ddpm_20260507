"""Train CatBoost baseline disease classifiers from prepared parquet files."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ddpm_knhanes.config import load_config


def main() -> None:
    args = _parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    _apply_overrides(config, args)

    train, valid, test, feature_info = _load_data(config)
    features = list(feature_info["features"])
    categorical_features = list(feature_info["categorical_features"])
    targets = list(config["train"]["targets"])
    output_dir = Path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / config_path.name)

    summary_rows = []
    for target in targets:
        target_dir = output_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)

        train_target = _filter_known_target(train, target)
        valid_target = _filter_known_target(valid, target)
        test_target = _filter_known_target(test, target)
        if train_target[target].nunique() < 2:
            print(f"skip target={target}: train split has fewer than two classes")
            continue
        if valid_target[target].nunique() < 2:
            print(f"skip target={target}: valid split has fewer than two classes")
            continue
        if test_target[target].nunique() < 2:
            print(f"skip target={target}: test split has fewer than two classes")
            continue

        model = CatBoostClassifier(**_model_params(config["model"]))
        train_pool = _make_pool(train_target, features, categorical_features, target)
        valid_pool = _make_pool(valid_target, features, categorical_features, target)
        test_pool = _make_pool(test_target, features, categorical_features, target)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        model_path = target_dir / "model.cbm"
        model.save_model(model_path)

        valid_probability = model.predict_proba(valid_pool)[:, 1]
        test_probability = model.predict_proba(test_pool)[:, 1]
        valid_metrics = _compute_metrics(
            y_true=valid_target[target].astype("int64").to_numpy(),
            y_probability=valid_probability,
            threshold=float(config["train"].get("threshold", 0.5)),
        )
        test_metrics = _compute_metrics(
            y_true=test_target[target].astype("int64").to_numpy(),
            y_probability=test_probability,
            threshold=float(config["train"].get("threshold", 0.5)),
        )
        metrics = {
            **{f"valid_{key}": value for key, value in valid_metrics.items()},
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }
        metrics.update(
            {
                "target": target,
                "train_rows": int(len(train_target)),
                "valid_rows": int(len(valid_target)),
                "test_rows": int(len(test_target)),
                "train_positive": int(train_target[target].sum()),
                "valid_positive": int(valid_target[target].sum()),
                "test_positive": int(test_target[target].sum()),
                "best_iteration": _best_iteration(model),
                "model_path": str(model_path),
            }
        )
        _write_json(target_dir / "metrics.json", metrics)
        _write_feature_importance(
            path=target_dir / "feature_importance.csv",
            model=model,
            pool=valid_pool,
            features=features,
        )
        _write_predictions(
            path=target_dir / "valid_predictions.csv",
            y_true=valid_target[target].astype("int64").to_numpy(),
            y_probability=valid_probability,
            threshold=float(config["train"].get("threshold", 0.5)),
        )
        _write_predictions(
            path=target_dir / "test_predictions.csv",
            y_true=test_target[target].astype("int64").to_numpy(),
            y_probability=test_probability,
            threshold=float(config["train"].get("threshold", 0.5)),
        )
        summary_rows.append(metrics)
        print(
            f"target={target} "
            f"valid_auroc={metrics['valid_auroc']:.6f} "
            f"test_auroc={metrics['test_auroc']:.6f} "
            f"test_accuracy={metrics['test_accuracy']:.6f} "
            f"test_rows={metrics['test_rows']}"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(f"saved summary: {output_dir / 'summary.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/train_disease_catboost.yaml",
        help="Path to CatBoost disease training config.",
    )
    parser.add_argument("--output-dir", help="Override output.output_dir.")
    parser.add_argument("--targets", nargs="+", help="Override train.targets.")
    parser.add_argument("--iterations", type=int, help="Override model.iterations.")
    parser.add_argument("--learning-rate", type=float, help="Override model.learning_rate.")
    parser.add_argument("--depth", type=int, help="Override model.depth.")
    parser.add_argument("--task-type", choices=["CPU", "GPU"], help="Override model.task_type.")
    parser.add_argument("--devices", help="Override model.devices for GPU training.")
    return parser.parse_args()


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.output_dir:
        config.setdefault("output", {})["output_dir"] = args.output_dir
    if args.targets:
        config.setdefault("train", {})["targets"] = args.targets
    if args.iterations is not None:
        config.setdefault("model", {})["iterations"] = args.iterations
    if args.learning_rate is not None:
        config.setdefault("model", {})["learning_rate"] = args.learning_rate
    if args.depth is not None:
        config.setdefault("model", {})["depth"] = args.depth
    if args.task_type:
        config.setdefault("model", {})["task_type"] = args.task_type
    if args.devices:
        config.setdefault("model", {})["devices"] = args.devices


def _load_data(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    data_config = config["data"]
    train = pd.read_parquet(data_config["train_path"])
    valid = pd.read_parquet(data_config["valid_path"])
    test_path = data_config.get("test_path")
    if not test_path:
        raise ValueError("data.test_path is required for final evaluation.")
    test = pd.read_parquet(test_path)
    with Path(data_config["feature_info_path"]).open("r", encoding="utf-8") as file:
        feature_info = json.load(file)

    missing_features = [
        feature
        for feature in feature_info["features"]
        if (
            feature not in train.columns
            or feature not in valid.columns
            or feature not in test.columns
        )
    ]
    if missing_features:
        raise ValueError(f"Prepared data is missing features: {missing_features}")
    return train, valid, test, feature_info


def _filter_known_target(data: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in data.columns:
        raise ValueError(f"Missing target column: {target}")
    return data.loc[data[target].notna()].reset_index(drop=True)


def _make_pool(
    data: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
    target: str,
) -> Pool:
    x = data[features].copy()
    for column in categorical_features:
        x[column] = x[column].fillna("__MISSING__").astype(str)
    y = data[target].astype("int64")
    return Pool(data=x, label=y, cat_features=categorical_features)


def _model_params(model_config: dict[str, Any]) -> dict[str, Any]:
    allowed = {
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
        "l2_leaf_reg",
        "random_strength",
        "bagging_temperature",
        "border_count",
        "thread_count",
    }
    return {
        key: value
        for key, value in model_config.items()
        if key in allowed and value is not None
    }


def _best_iteration(model: CatBoostClassifier) -> int:
    best_iteration = model.get_best_iteration()
    if best_iteration is None:
        return int(model.tree_count_ - 1)
    return int(best_iteration)


def _compute_metrics(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    y_pred = (y_probability >= threshold).astype("int64")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    best_accuracy, best_accuracy_threshold = _best_accuracy_threshold(
        y_true,
        y_probability,
    )
    positive_rate = float(y_true.mean())
    return {
        "auroc": float(roc_auc_score(y_true, y_probability)),
        "auprc": float(average_precision_score(y_true, y_probability)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            0.5
            * (
                recall_score(y_true, y_pred, zero_division=0)
                + (tn / (tn + fp) if (tn + fp) else float("nan"))
            )
        ),
        "best_valid_accuracy": best_accuracy,
        "best_valid_accuracy_threshold": best_accuracy_threshold,
        "positive_rate": positive_rate,
        "majority_baseline_accuracy": float(max(positive_rate, 1.0 - positive_rate)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "threshold": float(threshold),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def _best_accuracy_threshold(
    y_true: np.ndarray,
    y_probability: np.ndarray,
) -> tuple[float, float]:
    thresholds = np.unique(np.concatenate(([0.0], y_probability, [1.0])))
    accuracies = (
        (y_probability[:, None] >= thresholds[None, :]) == y_true[:, None]
    ).mean(axis=0)
    best_index = int(accuracies.argmax())
    return float(accuracies[best_index]), float(thresholds[best_index])


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _write_feature_importance(
    path: Path,
    model: CatBoostClassifier,
    pool: Pool,
    features: list[str],
) -> None:
    importance = model.get_feature_importance(pool, type="PredictionValuesChange")
    frame = pd.DataFrame(
        {
            "feature": features,
            "importance": importance,
        }
    ).sort_values("importance", ascending=False)
    frame.to_csv(path, index=False)


def _write_predictions(
    path: Path,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> None:
    pd.DataFrame(
        {
            "y_true": y_true,
            "y_probability": y_probability,
            "y_pred": (y_probability >= threshold).astype("int64"),
        }
    ).to_csv(path, index=False)


if __name__ == "__main__":
    main()
