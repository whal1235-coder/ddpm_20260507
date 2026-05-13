#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible wrapper for DDPM-oriented preprocessing.
# The current preprocessing config processes every raw *_variables.txt dataset
# with Gaussian Quantile transformation enabled.

PYTHONPATH=src uv run python scripts/preprocess/preprocess.py \
  --config configs/preprocess/all_gaussian_quantile.yaml
