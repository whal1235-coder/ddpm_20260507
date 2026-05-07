#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" PYTHONPATH=src uv run python \
  scripts/test_best_he_hb_he_hct_scatter.py \
  --config configs/train_mlp_he_hb_he_hct.yaml \
  --checkpoint outputs/mlp_ddpm_he_hb_he_hct/checkpoint_best.pt \
  --state model \
  --num-samples "${NUM_SAMPLES:-4096}" \
  --batch-size "${BATCH_SIZE:-512}" \
  --scale original \
  --scatter-output outputs/analysis/he_hb_he_hct_best_scatter_compare.png \
  --samples-output outputs/analysis/he_hb_he_hct_best_samples.npz
