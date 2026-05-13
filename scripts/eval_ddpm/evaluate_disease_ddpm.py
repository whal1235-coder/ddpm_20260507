"""Evaluate disease-specific DDPM checkpoints with rule-based labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddpm_knhanes.config import load_config  # noqa: E402
from ddpm_knhanes.data.splits import make_train_validation_split_indices  # noqa: E402
from ddpm_knhanes.preprocessing.pipeline import load_raw_datasets  # noqa: E402
from ddpm_knhanes.preprocessing.variables import (  # noqa: E402
    load_metadata,
    load_skip_years,
    normalize_code,
    split_codes,
)
from scripts.preprocess.label_diseases import _clean_variable  # noqa: E402
from scripts.train_ddpm.train_mlp import _build_model_stack  # noqa: E402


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
DISEASE_TARGETS = {
    "diabetes": ("HE_glu", "HE_HbA1c"),
    "hypertension": ("HE_sbp", "HE_dbp"),
    "dyslipidemia": ("HE_chol", "HE_TG", "HE_HDL_st2"),
    "liver_disease": ("HE_ast", "HE_alt"),
    "hepatitis_b": ("HE_hepaB",),
    "hepatitis_c": ("HE_hepaC",),
    "kidney_disease": ("HE_crea", "HE_Upro"),
    "anemia": ("HE_HB",),
}


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_parquet(args.labels_path)
    helper = _load_helper(args)
    metadata = load_metadata(args.metadata_path)

    summary_rows = []
    target_metric_rows = []
    for disease in args.diseases:
        print(f"evaluating {disease}")
        disease_output = output_dir / disease
        disease_output.mkdir(parents=True, exist_ok=True)
        result = _evaluate_one_disease(
            disease=disease,
            model_root=Path(args.model_root),
            labels=labels,
            helper=helper,
            metadata=metadata,
            state=args.state,
            split=args.split,
            device=args.device,
            batch_size=args.batch_size,
            max_rows=args.max_rows,
            num_samples=args.num_samples,
            threshold=args.threshold,
            seed=args.seed,
            output_dir=disease_output,
        )
        summary_rows.append(result["summary"])
        target_metric_rows.extend(result["target_metrics"])

    summary = pd.DataFrame(summary_rows)
    target_metrics = pd.DataFrame(target_metric_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    target_metrics.to_csv(output_dir / "target_metrics.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved summary: {output_dir / 'summary.csv'}")
    print(f"saved target metrics: {output_dir / 'target_metrics.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="outputs/mlp_ddpm_disease_parallel")
    parser.add_argument("--output-dir", default="outputs/mlp_ddpm_disease_parallel/eval")
    parser.add_argument("--labels-path", default="datasets/derived/individual_disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument(
        "--data-path-template",
        default="datasets/raw/hn{year_short}_all.sas7bdat",
    )
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--state", choices=["model", "ema"], default="model")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-rows", type=int, help="Optional smoke-test row cap per disease.")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _evaluate_one_disease(
    *,
    disease: str,
    model_root: Path,
    labels: pd.DataFrame,
    helper: pd.DataFrame,
    metadata: pd.DataFrame,
    state: str,
    split: str,
    device: str,
    batch_size: int,
    max_rows: int | None,
    num_samples: int,
    threshold: float,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    model_dir = model_root / disease
    checkpoint_path = model_dir / "checkpoint_best.pt"
    config_path = _find_config_path(model_dir, disease)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    config = load_config(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("config") is not None:
        config = checkpoint["config"]
    from scripts.train_ddpm.train_mlp import _load_info  # noqa: PLC0415

    info = _load_info(config)
    arrays = _load_split_arrays(config, split)
    keep = _complete_target_rows(arrays)
    split_indices = _split_indices(
        n_rows=len(labels),
        seed=int(info.get("seed", config.get("seed", seed))),
        train_ratio=float(info.get("train_ratio", 0.9)),
        validation_ratio=float(info.get("validation_ratio", 0.1)),
        test_ratio=float(info.get("test_ratio", 0.0)),
        split=split,
    )
    if len(split_indices) != len(arrays["target_num"]):
        raise ValueError(
            f"{disease}: {split} index and array sizes differ: "
            f"{len(split_indices)} != {len(arrays['target_num'])}"
        )
    row_ids = split_indices[keep]
    if max_rows is not None and len(row_ids) > max_rows:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(row_ids), size=max_rows, replace=False))
        keep_indices = np.flatnonzero(keep)[selected]
        row_ids = row_ids[selected]
    else:
        keep_indices = np.flatnonzero(keep)

    source_encoder, diffusion = _build_model_stack(config, info)
    state_key = "ema_model_state_dict" if state == "ema" else "model_state_dict"
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    if source_encoder is not None and checkpoint.get("source_encoder_state_dict") is not None:
        source_encoder.load_state_dict(checkpoint["source_encoder_state_dict"])
    torch_device = _resolve_device(device)
    diffusion.to(torch_device).eval()
    if source_encoder is not None:
        source_encoder.to(torch_device).eval()

    target_info = info["roles"][str(config["data"]["target"]["role"])]
    true_target = _restore_target_values(
        config=config,
        target_info=target_info,
        num=arrays["target_num"][keep_indices],
        cat=arrays["target_cat"][keep_indices],
        metadata=metadata,
    )

    true_labels = labels.iloc[row_ids][disease].reset_index(drop=True)
    helper_rows = helper.iloc[row_ids].reset_index(drop=True)
    pred_targets = []
    pred_label_samples = []
    for sample_index in range(num_samples):
        print(f"  sample={sample_index + 1}/{num_samples}")
        generated = _generate_targets(
            diffusion=diffusion,
            source_encoder=source_encoder,
            arrays=arrays,
            indices=keep_indices,
            batch_size=batch_size,
            device=torch_device,
        )
        sample_target = _restore_target_values(
            config=config,
            target_info=target_info,
            num=generated["num"],
            cat=generated["cat"],
            metadata=metadata,
        )
        pred_targets.append(sample_target)
        pred_label_samples.append(
            _label_prediction(
                disease=disease,
                target=sample_target,
                helper=helper_rows,
            ).to_numpy(dtype=np.int64)
        )

    pred_label_matrix = np.stack(pred_label_samples, axis=1)
    pred_probability = pred_label_matrix.mean(axis=1)
    pred_labels = (pred_probability >= threshold).astype("int64")
    pred_target = _aggregate_targets(pred_targets, target_info)
    eval_frame = pd.DataFrame(
        {
            "row_id": row_ids,
            "y_true": true_labels,
            "y_pred": pred_labels,
            "disease_probability": pred_probability,
        }
    )
    for sample_index in range(num_samples):
        eval_frame[f"y_pred_sample_{sample_index + 1:03d}"] = pred_label_matrix[
            :,
            sample_index,
        ]
    for column in pred_target.columns:
        eval_frame[f"pred__{column}"] = pred_target[column].to_numpy()
    for column in true_target.columns:
        eval_frame[f"true__{column}"] = true_target[column].to_numpy()
    eval_frame.to_csv(output_dir / "predictions.csv", index=False)

    return {
        "summary": _classification_summary(
            disease,
            eval_frame,
            checkpoint,
            num_samples=num_samples,
            threshold=threshold,
        ),
        "target_metrics": _target_metrics(disease, true_target, pred_target, target_info),
    }


def _aggregate_targets(
    pred_targets: list[pd.DataFrame],
    target_info: dict[str, Any],
) -> pd.DataFrame:
    if not pred_targets:
        return pd.DataFrame()
    if len(pred_targets) == 1:
        return pred_targets[0]

    columns = {}
    for feature in target_info["numerical_features"]:
        raw = _raw_name(feature)
        values = pd.concat(
            [pd.to_numeric(frame[raw], errors="coerce") for frame in pred_targets],
            axis=1,
        )
        columns[raw] = values.mean(axis=1)
    for feature in target_info["categorical_features"]:
        raw = _raw_name(feature)
        values = pd.concat([frame[raw] for frame in pred_targets], axis=1)
        columns[raw] = values.mode(axis=1, dropna=True)[0]
    return pd.DataFrame(columns)


def _find_config_path(model_dir: Path, disease: str) -> Path:
    candidates = [
        model_dir / f"train_mlp_disease_{disease}.yaml",
        Path("configs/train/train_ddpm_mlp.yaml"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _load_split_arrays(config: dict[str, Any], split: str) -> dict[str, np.ndarray]:
    file_suffix = "valid" if split == "valid" else split
    data_config = config["data"]
    condition = data_config["condition"]
    target = data_config["target"]
    source_dir = _role_processed_dir(data_config, condition)
    target_dir = _role_processed_dir(data_config, target)
    return {
        "source_num": np.load(source_dir / condition[f"num_{file_suffix}"]),
        "source_cat": np.load(source_dir / condition[f"cat_{file_suffix}"]),
        "source_num_mask": np.load(source_dir / condition[f"num_mask_{file_suffix}"]),
        "source_cat_mask": np.load(source_dir / condition[f"cat_mask_{file_suffix}"]),
        "target_num": np.load(target_dir / target[f"num_{file_suffix}"]),
        "target_cat": np.load(target_dir / target[f"cat_{file_suffix}"]),
        "target_num_mask": np.load(target_dir / target[f"num_mask_{file_suffix}"]),
        "target_cat_mask": np.load(target_dir / target[f"cat_mask_{file_suffix}"]),
    }


def _complete_target_rows(arrays: dict[str, np.ndarray]) -> np.ndarray:
    num_ok = arrays["target_num_mask"].astype(bool).all(axis=1)
    cat_ok = arrays["target_cat_mask"].astype(bool).all(axis=1)
    return num_ok & cat_ok


def _split_indices(
    *,
    n_rows: int,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    split: str,
) -> np.ndarray:
    split_name = "validation" if split == "valid" else split
    return make_train_validation_split_indices(
        n_rows=n_rows,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
        test_ratio=test_ratio,
    )[split_name]


def _resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _generate_targets(
    *,
    diffusion: torch.nn.Module,
    source_encoder: torch.nn.Module | None,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    if source_encoder is None:
        raise ValueError("Disease DDPM evaluation expects a source-conditioned model.")
    generated_num = []
    generated_cat = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        source_num = torch.as_tensor(arrays["source_num"][batch_indices], device=device, dtype=torch.float32)
        source_cat = torch.as_tensor(arrays["source_cat"][batch_indices], device=device, dtype=torch.long)
        source_num_mask = torch.as_tensor(arrays["source_num_mask"][batch_indices], device=device, dtype=torch.float32)
        source_cat_mask = torch.as_tensor(arrays["source_cat_mask"][batch_indices], device=device, dtype=torch.float32)
        with torch.no_grad():
            condition = source_encoder(source_num, source_cat, source_num_mask, source_cat_mask)
            sample = diffusion.sample(batch_size=len(batch_indices), condition=condition)
        generated_num.append(sample["num"].detach().cpu().numpy())
        generated_cat.append(sample["cat"].detach().cpu().numpy())
        print(f"  generated={min(start + batch_size, len(indices))}/{len(indices)}")
    return {
        "num": np.concatenate(generated_num, axis=0) if generated_num else np.empty((0, 0)),
        "cat": np.concatenate(generated_cat, axis=0) if generated_cat else np.empty((0, 0), dtype=np.int64),
    }


def _restore_target_values(
    *,
    config: dict[str, Any],
    target_info: dict[str, Any],
    num: np.ndarray,
    cat: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    columns = {}
    numerical_features = list(target_info["numerical_features"])
    if numerical_features:
        restored_num = _inverse_numerical(config, numerical_features, num)
        for idx, feature in enumerate(numerical_features):
            columns[_raw_name(feature)] = restored_num[:, idx]
    categorical_features = list(target_info["categorical_features"])
    if categorical_features:
        metadata_by_name = metadata.set_index("variable_name", drop=False)
        for idx, feature in enumerate(categorical_features):
            raw_name = _raw_name(feature)
            classes = split_codes(metadata_by_name.loc[raw_name, "classes"])
            codes = [_normalized_code_text(classes[value]) if 0 <= value < len(classes) else None for value in cat[:, idx]]
            columns[raw_name] = codes
    return pd.DataFrame(columns)


def _inverse_numerical(
    config: dict[str, Any],
    numerical_features: list[str],
    values: np.ndarray,
) -> np.ndarray:
    data_config = config["data"]
    target = data_config["target"]
    processed_dir = _role_processed_dir(data_config, target)
    target_role = str(target["role"])
    transformers = joblib.load(processed_dir / f"{target_role}_gaussian_quantile_transformers.joblib")
    restored = values.astype(np.float64, copy=True)
    for idx, feature in enumerate(numerical_features):
        transformer = transformers.get(feature)
        if transformer is not None:
            restored[:, idx] = transformer.inverse_transform(
                values[:, idx].reshape(-1, 1)
            ).reshape(-1)
    return restored


def _role_processed_dir(
    data_config: dict[str, Any],
    role_config: dict[str, Any],
) -> Path:
    return Path(str(role_config.get("processed_dir", data_config["processed_dir"])))


def _raw_name(feature: str) -> str:
    return feature.split("__", 1)[1]


def _normalized_code_text(value: Any) -> str | None:
    code = normalize_code(value)
    if code is None:
        return None
    return code[1]


def _label_prediction(
    *,
    disease: str,
    target: pd.DataFrame,
    helper: pd.DataFrame,
) -> pd.Series:
    if disease == "diabetes":
        return _or_labels([target["HE_glu"] >= 126.0, target["HE_HbA1c"] >= 6.5])
    if disease == "hypertension":
        return _or_labels([target["HE_sbp"] >= 140.0, target["HE_dbp"] >= 90.0])
    if disease == "dyslipidemia":
        male = helper["sex"] == "1"
        female = helper["sex"] == "2"
        low_hdl = (male & (target["HE_HDL_st2"] < 40.0)) | (female & (target["HE_HDL_st2"] < 50.0))
        return _or_labels([target["HE_chol"] >= 240.0, target["HE_TG"] >= 200.0, low_hdl])
    if disease == "liver_disease":
        return _or_labels([target["HE_ast"] >= 40.0, target["HE_alt"] >= 40.0])
    if disease == "hepatitis_b":
        return _or_labels([target["HE_hepaB"].astype(str) == "1"])
    if disease == "hepatitis_c":
        return _or_labels([target["HE_hepaC"].astype(str) == "1"])
    if disease == "kidney_disease":
        egfr = _egfr(target["HE_crea"], helper["age"], helper["sex"])
        upro = pd.to_numeric(target["HE_Upro"], errors="coerce")
        return _or_labels([egfr < 60.0, upro >= 3.0])
    if disease == "anemia":
        male = helper["sex"] == "1"
        female = helper["sex"] == "2"
        return _or_labels([(male & (target["HE_HB"] < 13.0)) | (female & (target["HE_HB"] < 12.0))])
    raise ValueError(f"Unsupported disease: {disease}")


def _or_labels(criteria: list[pd.Series]) -> pd.Series:
    values = pd.concat([criterion.fillna(False).astype(bool) for criterion in criteria], axis=1)
    return values.any(axis=1).astype("int64")


def _egfr(creatinine: pd.Series, age: pd.Series, sex: pd.Series) -> pd.Series:
    creatinine = pd.to_numeric(creatinine, errors="coerce")
    age = pd.to_numeric(age, errors="coerce")
    male = sex == "1"
    female = sex == "2"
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
    return values.where(creatinine.notna() & age.notna() & (male | female))


def _classification_summary(
    disease: str,
    eval_frame: pd.DataFrame,
    checkpoint: dict[str, Any],
    *,
    num_samples: int,
    threshold: float,
) -> dict[str, Any]:
    valid = eval_frame["y_true"].notna() & eval_frame["y_pred"].notna()
    y_true = eval_frame.loc[valid, "y_true"].astype("int64").to_numpy()
    y_pred = eval_frame.loc[valid, "y_pred"].astype("int64").to_numpy()
    y_score = eval_frame.loc[valid, "disease_probability"].astype("float64").to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_two_classes = len(np.unique(y_true)) == 2
    return {
        "disease": disease,
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "best_valid_loss": float(checkpoint.get("best_valid_loss", np.nan)),
        "num_samples": int(num_samples),
        "threshold": float(threshold),
        "n_eval": int(valid.sum()),
        "n_positive": int(y_true.sum()),
        "positive_rate": float(y_true.mean()) if len(y_true) else np.nan,
        "predicted_positive_rate": float(y_pred.mean()) if len(y_pred) else np.nan,
        "mean_predicted_probability": float(y_score.mean()) if len(y_score) else np.nan,
        "auroc": float(roc_auc_score(y_true, y_score)) if has_two_classes else np.nan,
        "auprc": float(average_precision_score(y_true, y_score)) if has_two_classes else np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def _target_metrics(
    disease: str,
    true_target: pd.DataFrame,
    pred_target: pd.DataFrame,
    target_info: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for feature in target_info["numerical_features"]:
        raw = _raw_name(feature)
        true = pd.to_numeric(true_target[raw], errors="coerce")
        pred = pd.to_numeric(pred_target[raw], errors="coerce")
        valid = true.notna() & pred.notna()
        err = pred.loc[valid] - true.loc[valid]
        rows.append(
            {
                "disease": disease,
                "target": raw,
                "type": "numerical",
                "n": int(valid.sum()),
                "rmse": float(np.sqrt(np.mean(err**2))) if valid.any() else np.nan,
                "mae": float(np.mean(np.abs(err))) if valid.any() else np.nan,
                "accuracy": np.nan,
            }
        )
    for feature in target_info["categorical_features"]:
        raw = _raw_name(feature)
        true = true_target[raw].astype(str)
        pred = pred_target[raw].astype(str)
        valid = true.notna() & pred.notna()
        rows.append(
            {
                "disease": disease,
                "target": raw,
                "type": "categorical",
                "n": int(valid.sum()),
                "rmse": np.nan,
                "mae": np.nan,
                "accuracy": float((true.loc[valid] == pred.loc[valid]).mean()) if valid.any() else np.nan,
            }
        )
    return rows


def _load_helper(args: argparse.Namespace) -> pd.DataFrame:
    metadata = load_metadata(args.metadata_path)
    skip_years = load_skip_years(args.skip_years_path)
    raw_data = load_raw_datasets(
        [
            {
                "year": year,
                "path": Path(args.data_path_template.format(year=year, year_short=str(year)[-2:])),
            }
            for year in args.years
        ],
        sas_encoding=args.sas_encoding,
    )
    frames = []
    for dataset in raw_data:
        age = _clean_variable(dataset.data, dataset.year, metadata, skip_years, "age")
        sex = _clean_variable(dataset.data, dataset.year, metadata, skip_years, "sex")
        frames.append(
            pd.DataFrame(
                {
                    "age": age.values.reset_index(drop=True),
                    "sex": sex.values.map(lambda code: None if code is None else code[1]).reset_index(drop=True),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    main()
