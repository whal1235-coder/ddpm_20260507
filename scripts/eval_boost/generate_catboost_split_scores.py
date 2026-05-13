"""Export CatBoost disease probabilities for train/valid/test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddpm_knhanes.config import load_config  # noqa: E402
from ddpm_knhanes.data.splits import make_train_validation_split_indices  # noqa: E402
from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import DISEASES  # noqa: E402
from scripts.train_boost.train_disease_catboost import (  # noqa: E402
    _filter_known_target,
    _load_data,
    _make_pool,
)


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_root = Path(args.run_root)
    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    for disease in args.diseases:
        output_path = output_dir / f"{disease}.csv"
        if output_path.exists() and not args.overwrite:
            print(f"skip existing: {output_path}", flush=True)
            continue
        scores = _generate_one(
            run_root=run_root,
            disease=disease,
            split=args.split,
            labels=labels,
        )
        scores.to_csv(output_path, index=False)
        print(f"saved {output_path}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/disease_prediction/catboost_parallel")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _generate_one(
    *,
    run_root: Path,
    disease: str,
    split: str,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    run_dir = run_root / f"{disease}_run"
    config_path = _find_config(run_dir)
    config = load_config(config_path)
    train, valid, test, feature_info = _load_data(config)
    split_frame = {"train": train, "valid": valid, "test": test}[split]
    split_known = _filter_known_target(split_frame, disease)

    row_ids = _known_label_row_ids(config, labels=labels, disease=disease, split=split)
    if len(row_ids) != len(split_known):
        raise ValueError(
            f"{disease}: reconstructed row_ids ({len(row_ids)}) != "
            f"known {split} rows ({len(split_known)})."
        )

    model_path = run_dir / disease / "model.cbm"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = CatBoostClassifier()
    model.load_model(model_path)

    features = list(feature_info["features"])
    categorical_features = list(feature_info["categorical_features"])
    pool = _make_pool(split_known, features, categorical_features, disease)
    probabilities = model.predict_proba(pool)[:, 1]
    y_true = split_known[disease].astype("int64").to_numpy()
    expected = labels.iloc[row_ids][disease].astype("int64").to_numpy()
    if not np.array_equal(y_true, expected):
        raise ValueError(f"{disease}: reconstructed row_ids do not match y_true order.")
    return pd.DataFrame(
        {
            "row_id": row_ids,
            "y_true": y_true,
            "y_probability": probabilities,
        }
    )


def _find_config(run_dir: Path) -> Path:
    configs = sorted(run_dir.glob("train_boost*.yaml"))
    if not configs:
        raise FileNotFoundError(f"CatBoost config not found in {run_dir}")
    return configs[0]


def _known_label_row_ids(
    config: dict[str, Any],
    *,
    labels: pd.DataFrame,
    disease: str,
    split: str,
) -> np.ndarray:
    data_config = config["data"]
    dataset_root = Path(str(data_config["dataset_root"]))
    source_datasets = list(data_config["source_datasets"])
    info_path = dataset_root / source_datasets[0] / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    split_indices = make_train_validation_split_indices(
        n_rows=int(info["n_rows"]),
        train_ratio=float(info["train_ratio"]),
        validation_ratio=float(info["validation_ratio"]),
        test_ratio=float(info["test_ratio"]),
        seed=int(info["seed"]),
    )
    split_key = "validation" if split == "valid" else split
    row_ids = split_indices[split_key]
    known = labels.iloc[row_ids][disease].notna().to_numpy()
    return row_ids[known]


if __name__ == "__main__":
    main()
