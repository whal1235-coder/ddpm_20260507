#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/train_mlp.py \
  --config configs/train_mlp_he_hb_he_hct.yaml
