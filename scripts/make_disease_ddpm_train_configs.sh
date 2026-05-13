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

for disease in "${DISEASES[@]}"; do
  config_path="configs/train_mlp_disease_${disease}.yaml"
  if [[ -f "${config_path}" && "${FORCE_CONFIG}" != "1" ]]; then
    printf 'keep existing config: %s\n' "${config_path}"
    continue
  fi

  cat >"${config_path}" <<EOF
seed: 42
device: cuda
output_dir: outputs/mlp_ddpm_disease_${disease}

data:
  processed_dir: datasets/processed_disease_${disease}
  info_path: datasets/processed_disease_${disease}/info.json
  require_complete_target: true

  condition:
    role: source
    processed_dir: datasets/processed_disease_source
    info_path: datasets/processed_disease_source/info.json
    num_train: source_num_train.npy
    cat_train: source_cat_train.npy
    num_mask_train: source_num_mask_train.npy
    cat_mask_train: source_cat_mask_train.npy
    num_valid: source_num_valid.npy
    cat_valid: source_cat_valid.npy
    num_mask_valid: source_num_mask_valid.npy
    cat_mask_valid: source_cat_mask_valid.npy
    num_test: source_num_test.npy
    cat_test: source_cat_test.npy
    num_mask_test: source_num_mask_test.npy
    cat_mask_test: source_cat_mask_test.npy

  target:
    role: target
    processed_dir: datasets/processed_disease_${disease}
    info_path: datasets/processed_disease_${disease}/info.json
    num_train: target_num_train.npy
    cat_train: target_cat_train.npy
    num_mask_train: target_num_mask_train.npy
    cat_mask_train: target_cat_mask_train.npy
    num_valid: target_num_valid.npy
    cat_valid: target_cat_valid.npy
    num_mask_valid: target_num_mask_valid.npy
    cat_mask_valid: target_cat_mask_valid.npy
    num_test: target_num_test.npy
    cat_test: target_cat_test.npy
    num_mask_test: target_num_mask_test.npy
    cat_mask_test: target_cat_mask_test.npy

model:
  type: mlp
  source_encoder:
    type: eddi
    embedding_dim: 128
    hidden_layers:
      - 256
      - 256
    output_dim: 256
    aggregation: sum
  time_embedding_dim: 128
  hidden_layers:
    - 512
    - 512
    - 256
    - 256
  dropout: 0.1
  activation: relu
  batch_norm: true

diffusion:
  num_timesteps: 1000
  scheduler: cosine
  gaussian_loss_type: mse
  gaussian_parametrization: eps
  multinomial_loss_type: vb_stochastic
  categorical_parametrization: x0

train:
  batch_size: 4096
  steps: 10000
  learning_rate: 0.001
  weight_decay: 0.0001
  ema_rate: 0.999
  gradient_clip_norm: 1.0
  source_feature_dropout: 0.1
  num_workers: 0
  mixed_precision: false

logging:
  log_every: 100
  validate_every: 100
  checkpoint_every: 1000
  save_best: true
EOF
  printf 'wrote config: %s\n' "${config_path}"
done
