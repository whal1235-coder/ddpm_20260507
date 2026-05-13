#!/usr/bin/env bash
set -euo pipefail

# Prepare data required by disease-specific MLP DDPM training.
#
# Outputs:
#   - shared source arrays: datasets/processed_disease_source/source_*.npy
#   - disease target arrays: datasets/processed_disease_<disease>/target_*.npy
#   - train configs: configs/train_mlp_disease_<disease>.yaml
#
# Set FORCE_CONFIG=1 to regenerate preprocessing/training YAML files.

FORCE_CONFIG="${FORCE_CONFIG:-0}"

DISEASES=(
  diabetes
  hypertension
  dyslipidemia
  liver_disease
  hepatitis_b
  hepatitis_c
  kidney_disease
  anemia
)

printf '=== sync environment ===\n'
uv sync

printf '\n=== preprocess shared source and disease targets ===\n'
FORCE_CONFIG="${FORCE_CONFIG}" bash scripts/preprocess_disease_ddpm.sh

printf '\n=== ensure MLP disease train configs ===\n'
FORCE_CONFIG="${FORCE_CONFIG}" bash scripts/make_disease_ddpm_train_configs.sh

printf '\n=== verify preprocessed files ===\n'
env PYTHONPATH=src uv run python - <<'PY'
from pathlib import Path

diseases = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)
splits = ("train", "valid", "test")
source_kinds = ("num", "cat", "num_mask", "cat_mask")
target_kinds = ("num", "cat", "num_mask", "cat_mask")

missing: list[Path] = []

source_dir = Path("datasets/processed_disease_source")
for split in splits:
    for kind in source_kinds:
        path = source_dir / f"source_{kind}_{split}.npy"
        if not path.exists():
            missing.append(path)
if not (source_dir / "info.json").exists():
    missing.append(source_dir / "info.json")

for disease in diseases:
    target_dir = Path(f"datasets/processed_disease_{disease}")
    for split in splits:
        for kind in target_kinds:
            path = target_dir / f"target_{kind}_{split}.npy"
            if not path.exists():
                missing.append(path)
    if not (target_dir / "info.json").exists():
        missing.append(target_dir / "info.json")
    config_path = Path(f"configs/train_mlp_disease_{disease}.yaml")
    if not config_path.exists():
        missing.append(config_path)

if missing:
    print("missing required files:")
    for path in missing:
        print(f"  {path}")
    raise SystemExit(1)

print("verified shared source, disease targets, and train configs")
PY

printf '\npreprocessing complete\n'
