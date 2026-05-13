#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/train_indicator_catboost.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/indicator_prediction/catboost_first8}"
ITERATIONS="${ITERATIONS:-2000}"
TASK_TYPE="${TASK_TYPE:-GPU}"
DEVICES="${DEVICES:-0}"

env PYTHONPATH=src uv run python scripts/train_indicator_catboost.py \
  --config "${CONFIG}" \
  --target-group first8 \
  --task-type "${TASK_TYPE}" \
  --devices "${DEVICES}" \
  --iterations "${ITERATIONS}" \
  --output-dir "${OUTPUT_DIR}"
