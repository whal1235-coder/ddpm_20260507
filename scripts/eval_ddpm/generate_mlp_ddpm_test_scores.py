"""Generate disease-probability split scores from MLP DDPM indicator samples."""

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
from ddpm_knhanes.training.dataset import load_conditional_tabular_dataset  # noqa: E402
from scripts.preprocess.label_diseases import _clean_variable  # noqa: E402
from scripts.train_ddpm.train_mlp import _build_model_stack, _load_info  # noqa: E402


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

    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    helper = _load_helper(args)
    metadata = load_metadata(args.metadata_path)

    for disease in args.diseases:
        output_path = output_dir / f"{disease}.csv"
        if output_path.exists() and not args.overwrite:
            print(f"skip existing: {output_path}", flush=True)
            continue
        print(f"generating DDPM {args.split} scores: {disease}", flush=True)
        scores = _generate_one_disease(
            disease=disease,
            model_root=Path(args.model_root),
            labels=labels,
            helper=helper,
            metadata=metadata,
            state=args.state,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            seed=args.seed,
            device=args.device,
            max_rows=args.max_rows,
            split=args.split,
        )
        scores.to_csv(output_path, index=False)
        print(f"saved {output_path}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="outputs/mlp_ddpm_disease_parallel")
    parser.add_argument("--output-dir", default="outputs/mlp_ddpm_disease_parallel/test_scores")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--state", choices=["model", "ema"], default="model")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-rows", type=int, help="Optional per-disease row cap for smoke runs.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _generate_one_disease(
    *,
    disease: str,
    model_root: Path,
    labels: pd.DataFrame,
    helper: pd.DataFrame,
    metadata: pd.DataFrame,
    state: str,
    batch_size: int,
    num_samples: int,
    seed: int,
    device: str,
    max_rows: int | None,
    split: str,
) -> pd.DataFrame:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    model_dir = model_root / disease
    config_path = model_dir / "train_ddpm_mlp.yaml"
    checkpoint_path = model_dir / "checkpoint_best.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config = load_config(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("config") is not None:
        config = checkpoint["config"]

    info = _load_info(config)
    target_info = info["roles"][str(config["data"]["target"]["role"])]
    row_ids = _row_ids_for_loaded_dataset(config, split=split)
    dataset = load_conditional_tabular_dataset(config, split=split)
    if len(row_ids) != len(dataset):
        raise ValueError(
            f"{disease}: reconstructed row_ids ({len(row_ids)}) "
            f"!= loaded {split} dataset ({len(dataset)})."
        )

    selected = np.arange(len(row_ids))
    if max_rows is not None and len(selected) > max_rows:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(selected, size=max_rows, replace=False))
    row_ids = row_ids[selected]

    source_encoder, diffusion = _build_model_stack(config, info)
    if source_encoder is None:
        raise ValueError("MLP DDPM score generation requires a source encoder.")
    state_key = "ema_model_state_dict" if state == "ema" else "model_state_dict"
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])
    if checkpoint.get("source_encoder_state_dict") is not None:
        source_encoder.load_state_dict(checkpoint["source_encoder_state_dict"])

    torch_device = _resolve_device(device)
    diffusion.to(torch_device).eval()
    source_encoder.to(torch_device).eval()

    source = _select_source_tensors(dataset, selected)
    helper_rows = helper.iloc[row_ids].reset_index(drop=True)
    positive_counts = np.zeros(len(row_ids), dtype=np.int64)
    for sample_index in range(num_samples):
        torch.manual_seed(seed + sample_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + sample_index)
        print(f"  sample={sample_index + 1}/{num_samples}", flush=True)
        generated = _sample_targets(
            diffusion=diffusion,
            source_encoder=source_encoder,
            source=source,
            batch_size=batch_size,
            device=torch_device,
        )
        restored = _restore_target_values(
            config=config,
            target_info=target_info,
            num=generated["num"],
            cat=generated["cat"],
            metadata=metadata,
        )
        positive_counts += _label_prediction(
            disease=disease,
            target=restored,
            helper=helper_rows,
        ).to_numpy(dtype=np.int64)

    y_true = labels.iloc[row_ids][disease].to_numpy()
    return pd.DataFrame(
        {
            "row_id": row_ids,
            "y_true": y_true,
            "disease_probability": positive_counts / float(num_samples),
            "positive_samples": positive_counts,
            "num_samples": int(num_samples),
        }
    )


def _row_ids_for_loaded_dataset(config: dict[str, Any], *, split: str) -> np.ndarray:
    data_config = config["data"]
    dataset_root = Path(str(data_config["dataset_root"]))
    target_name = str(data_config["target"]["dataset"])
    target_dir = dataset_root / target_name
    info = json.loads((target_dir / "info.json").read_text(encoding="utf-8"))
    split_indices = make_train_validation_split_indices(
        n_rows=int(info["n_rows"]),
        train_ratio=float(info["train_ratio"]),
        validation_ratio=float(info["validation_ratio"]),
        test_ratio=float(info["test_ratio"]),
        seed=int(info["seed"]),
    )
    split_key = "validation" if split == "valid" else split
    row_ids = split_indices[split_key]
    valid_mask = pd.read_parquet(target_dir / f"{split}_valid_value_mask.parquet")
    keep = np.ones(len(valid_mask), dtype=bool)
    num_features = list(info.get("numerical_features", []))
    cat_features = list(info.get("categorical_features", []))
    if num_features:
        keep &= valid_mask[num_features].astype(bool).all(axis=1).to_numpy()
    if cat_features:
        keep &= valid_mask[cat_features].astype(bool).all(axis=1).to_numpy()
    return row_ids[keep]


def _select_source_tensors(dataset: Any, selected: np.ndarray) -> dict[str, torch.Tensor]:
    index = torch.as_tensor(selected, dtype=torch.long)
    return {
        "source_num": dataset.source_num[index],
        "source_cat": dataset.source_cat[index],
        "source_num_mask": dataset.source_num_mask[index],
        "source_cat_mask": dataset.source_cat_mask[index],
    }


@torch.no_grad()
def _sample_targets(
    *,
    diffusion: torch.nn.Module,
    source_encoder: torch.nn.Module,
    source: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    n_rows = int(source["source_num"].shape[0])
    generated_num = []
    generated_cat = []
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        source_num = source["source_num"][start:end].to(device=device, dtype=torch.float32)
        source_cat = source["source_cat"][start:end].to(device=device, dtype=torch.long)
        source_num_mask = source["source_num_mask"][start:end].to(device=device, dtype=torch.float32)
        source_cat_mask = source["source_cat_mask"][start:end].to(device=device, dtype=torch.float32)
        condition = source_encoder(source_num, source_cat, source_num_mask, source_cat_mask)
        sample = diffusion.sample(batch_size=end - start, condition=condition)
        generated_num.append(sample["num"].detach().cpu().numpy())
        generated_cat.append(sample["cat"].detach().cpu().numpy())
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
        for index, feature in enumerate(numerical_features):
            columns[_raw_name(feature)] = restored_num[:, index]

    categorical_features = list(target_info["categorical_features"])
    if categorical_features:
        metadata_by_name = metadata.set_index("variable_name", drop=False)
        for index, feature in enumerate(categorical_features):
            raw_name = _raw_name(feature)
            classes = split_codes(metadata_by_name.loc[raw_name, "classes"])
            columns[raw_name] = [
                _normalized_code_text(classes[value - 1])
                if 1 <= value <= len(classes)
                else None
                for value in cat[:, index]
            ]
    return pd.DataFrame(columns)


def _inverse_numerical(
    config: dict[str, Any],
    numerical_features: list[str],
    values: np.ndarray,
) -> np.ndarray:
    data_config = config["data"]
    target_name = str(data_config["target"]["dataset"])
    transformer_path = (
        Path(str(data_config["dataset_root"]))
        / target_name
        / "gaussian_quantile_transformers.joblib"
    )
    transformers = joblib.load(transformer_path)
    restored = values.astype(np.float64, copy=True)
    for index, feature in enumerate(numerical_features):
        transformer = transformers.get(_raw_name(feature))
        if transformer is not None:
            restored[:, index] = transformer.inverse_transform(
                values[:, index].reshape(-1, 1)
            ).reshape(-1)
    return restored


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
        low_hdl = (male & (target["HE_HDL_st2"] < 40.0)) | (
            female & (target["HE_HDL_st2"] < 50.0)
        )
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
                    "sex": sex.values.map(
                        lambda code: None if code is None else code[1]
                    ).reset_index(drop=True),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.", flush=True)
        return torch.device("cpu")
    return torch.device(requested)


def _raw_name(feature: str) -> str:
    return feature.split("__", 1)[1]


def _normalized_code_text(value: Any) -> str | None:
    code = normalize_code(value)
    if code is None:
        return None
    return code[1]


if __name__ == "__main__":
    main()
