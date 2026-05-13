#!/usr/bin/env bash
set -euo pipefail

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

write_config() {
  local disease="$1"
  local config_path="configs/preprocess_disease_${disease}.yaml"

  if [[ -f "${config_path}" && "${FORCE_CONFIG}" != "1" ]]; then
    printf 'keep existing config: %s\n' "${config_path}"
    return
  fi

  cat >"${config_path}" <<EOF
datasets:
  years:
    - 2013
    - 2014
    - 2015
    - 2016
    - 2017
    - 2018
    - 2019
    - 2020
    - 2021
    - 2022
    - 2023
    - 2024
  data_path_template: datasets/raw/hn{year_short}_all.sas7bdat
  metadata_path: datasets/raw/metadata.csv
  skip_years_path: datasets/raw/skip_years.csv

variables:
  variable_groups:
    - ${disease}
  variables_path_template: datasets/raw/{variable}_variables.txt
  roles:
    target:
      - ${disease}

output:
  output_dir: datasets/preprocessed_disease_${disease}
  processed_dir: datasets/processed_disease_${disease}
  keep_intermediate: false

split:
  seed: 42
  train_ratio: 0.9
  validation_ratio: 0.05
  test_ratio: 0.05

transform:
  numerical: gaussian_quantile

sas_encoding: cp949
EOF
  printf 'wrote config: %s\n' "${config_path}"
}

for disease in "${DISEASES[@]}"; do
  write_config "${disease}"
done

printf '\n=== preprocess shared source ===\n'
env PYTHONPATH=src uv run python scripts/preprocess.py --config configs/preprocess_disease_source.yaml

for disease in "${DISEASES[@]}"; do
  config_path="configs/preprocess_disease_${disease}.yaml"
  printf '\n=== preprocess %s ===\n' "${disease}"
  env PYTHONPATH=src uv run python scripts/preprocess.py --config "${config_path}"
done
