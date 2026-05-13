#!/usr/bin/env bash
set -euo pipefail

# Prepare Gaussian-Quantile preprocessed datasets used by DDPM experiments.
#
# Outputs:
#   - datasets/preprocessed/gaussian_quantile/<raw-variable-file-stem>
#
printf '=== sync environment ===\n'
uv sync

printf '\n=== preprocess Gaussian-Quantile datasets ===\n'
bash scripts/preprocess/preprocess_disease_ddpm.sh

printf '\n=== verify preprocessed files ===\n'
env PYTHONPATH=src uv run python - <<'PY'
from pathlib import Path

datasets = (
    "anemia",
    "blood_test",
    "diabetes",
    "dietary",
    "disease_indicator",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "questionnaire",
    "urine_test",
)
splits = ("train", "valid", "test")

missing: list[Path] = []

for dataset in datasets:
    target_dir = Path(f"datasets/preprocessed/gaussian_quantile/{dataset}")
    for split in splits:
        for suffix in (".parquet", "_valid_value_mask.parquet"):
            path = target_dir / f"{split}{suffix}"
            if not path.exists():
                missing.append(path)
    if not (target_dir / "info.json").exists():
        missing.append(target_dir / "info.json")
    if not (target_dir / "variables.txt").exists():
        missing.append(target_dir / "variables.txt")

if missing:
    print("missing required files:")
    for path in missing:
        print(f"  {path}")
    raise SystemExit(1)

print("verified Gaussian-Quantile preprocessed datasets")
PY

printf '\npreprocessing complete\n'
