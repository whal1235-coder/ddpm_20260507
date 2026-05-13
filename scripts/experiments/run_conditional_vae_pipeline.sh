#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/train/train_conditional_vae.yaml"
MODEL_DIR=""
LABEL="conditional_vae"
NUM_SAMPLES="32"
TRAIN_BATCH_SIZE=""
TRAIN_STEPS=""
TRAIN_DEVICE=""
SCORE_BATCH_SIZE="512"
SCORE_DEVICE=""
SCORE_DIR=""
METRIC_DIR=""
COMPARE_PREFIX="outputs/compare/all_models"
CATEGORY_MODE="sample"
CHECKPOINT="checkpoint_best.pt"
MAX_ROWS=""
OVERWRITE_SCORES="0"
OVERWRITE_MODEL="0"
SKIP_TRAIN="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Train/evaluate Conditional VAE and refresh AUROC/AUPRC compare CSV/PNGs.

The compare step reads the existing <compare-prefix>_auroc_auprc.csv,
adds or replaces this model's rows by model+disease, then regenerates PNGs.

Optional:
  --config PATH                 Conditional VAE train config.
  --model-dir PATH              Model output dir. Default: config output_dir.
  --label NAME                  Model label in compare CSV/plot. Default: conditional_vae
  --num-samples N               Latent samples per test row. Default: 32
  --train-steps N               Override train.steps.
  --train-batch-size N          Override train.batch_size.
  --train-device DEVICE         Override train device.
  --score-batch-size N          Evaluation batch size. Default: 512
  --score-device DEVICE         Evaluation device. Default: train/config device if available.
  --score-dir PATH              Score CSV dir. Default: <model-dir>/test_scores_sample<N>
  --metric-dir PATH             AUROC/AUPRC dir. Default: <model-dir>/auroc_auprc_sample<N>
  --compare-prefix PATH         Compare output prefix. Default: outputs/compare/all_models
  --categorical-mode MODE       sample or argmax. Default: sample
  --checkpoint NAME             Checkpoint filename. Default: checkpoint_best.pt
  --max-rows N                  Smoke-test row cap for score generation.
  --overwrite-scores            Overwrite existing score CSVs.
  --overwrite-model             Remove --model-dir before training. Cannot be used with --skip-train.
  --overwrite                   Same as --overwrite-model plus --overwrite-scores.
  --skip-train                  Reuse existing checkpoint and run only scoring/compare.
  --dry-run                     Print commands without running them.

Example:
  scripts/experiments/run_conditional_vae_pipeline.sh \
    --config configs/train/train_conditional_vae.yaml \
    --num-samples 32 \
    --score-device cuda \
    --overwrite-scores
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --model-dir)
      MODEL_DIR="$2"
      shift 2
      ;;
    --label)
      LABEL="$2"
      shift 2
      ;;
    --num-samples)
      NUM_SAMPLES="$2"
      shift 2
      ;;
    --train-steps|--steps)
      TRAIN_STEPS="$2"
      shift 2
      ;;
    --train-batch-size)
      TRAIN_BATCH_SIZE="$2"
      shift 2
      ;;
    --train-device)
      TRAIN_DEVICE="$2"
      shift 2
      ;;
    --score-batch-size)
      SCORE_BATCH_SIZE="$2"
      shift 2
      ;;
    --score-device)
      SCORE_DEVICE="$2"
      shift 2
      ;;
    --score-dir)
      SCORE_DIR="$2"
      shift 2
      ;;
    --metric-dir)
      METRIC_DIR="$2"
      shift 2
      ;;
    --compare-prefix)
      COMPARE_PREFIX="$2"
      shift 2
      ;;
    --categorical-mode)
      CATEGORY_MODE="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --max-rows)
      MAX_ROWS="$2"
      shift 2
      ;;
    --overwrite-scores)
      OVERWRITE_SCORES="1"
      shift
      ;;
    --overwrite-model)
      OVERWRITE_MODEL="1"
      shift
      ;;
    --overwrite)
      OVERWRITE_MODEL="1"
      OVERWRITE_SCORES="1"
      shift
      ;;
    --skip-train)
      SKIP_TRAIN="1"
      shift
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CONFIG" ]]; then
  echo "config not found: $CONFIG" >&2
  exit 1
fi

if [[ "$SKIP_TRAIN" == "1" && "$OVERWRITE_MODEL" == "1" ]]; then
  echo "--overwrite-model cannot be used with --skip-train." >&2
  exit 2
fi

read_config_value() {
  local key="$1"
  PYTHONPATH=src uv run python - "$CONFIG" "$key" <<'PY'
from pathlib import Path
import sys
from ddpm_knhanes.config import load_config

config = load_config(Path(sys.argv[1]))
value = config
for part in sys.argv[2].split("."):
    value = value[part]
print(value)
PY
}

if [[ -z "$MODEL_DIR" ]]; then
  MODEL_DIR="$(read_config_value output_dir)"
fi
if [[ -z "$SCORE_DEVICE" ]]; then
  if [[ -n "$TRAIN_DEVICE" ]]; then
    SCORE_DEVICE="$TRAIN_DEVICE"
  else
    SCORE_DEVICE="$(read_config_value device)"
  fi
fi
if [[ -z "$SCORE_DIR" ]]; then
  SCORE_DIR="${MODEL_DIR}/test_scores_sample${NUM_SAMPLES}"
fi
if [[ -z "$METRIC_DIR" ]]; then
  METRIC_DIR="${MODEL_DIR}/auroc_auprc_sample${NUM_SAMPLES}"
fi

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

echo "config: $CONFIG"
echo "model_dir: $MODEL_DIR"
echo "checkpoint: $CHECKPOINT"
echo "label: $LABEL"
echo "num_samples: $NUM_SAMPLES"
echo "score_dir: $SCORE_DIR"
echo "metric_dir: $METRIC_DIR"
echo "compare_prefix: $COMPARE_PREFIX"

if [[ "$SKIP_TRAIN" != "1" ]]; then
  if [[ "$OVERWRITE_MODEL" == "1" && -e "$MODEL_DIR" ]]; then
    run rm -rf "$MODEL_DIR"
  fi
  train_cmd=(
    env PYTHONPATH=src uv run python scripts/train_vae/train_conditional_vae.py
    --config "$CONFIG"
  )
  if [[ "$MODEL_DIR" != "$(read_config_value output_dir)" ]]; then
    train_cmd+=(--output-dir "$MODEL_DIR")
  fi
  if [[ -n "$TRAIN_STEPS" ]]; then
    train_cmd+=(--steps "$TRAIN_STEPS")
  fi
  if [[ -n "$TRAIN_BATCH_SIZE" ]]; then
    train_cmd+=(--batch-size "$TRAIN_BATCH_SIZE")
  fi
  if [[ -n "$TRAIN_DEVICE" ]]; then
    train_cmd+=(--device "$TRAIN_DEVICE")
  fi
  run "${train_cmd[@]}"
fi

score_cmd=(
  env PYTHONPATH=src uv run python scripts/eval_vae/generate_conditional_vae_test_scores.py
  --model-dir "$MODEL_DIR"
  --output-dir "$SCORE_DIR"
  --checkpoint "$CHECKPOINT"
  --num-samples "$NUM_SAMPLES"
  --batch-size "$SCORE_BATCH_SIZE"
  --device "$SCORE_DEVICE"
  --categorical-mode "$CATEGORY_MODE"
)
if [[ -n "$MAX_ROWS" ]]; then
  score_cmd+=(--max-rows "$MAX_ROWS")
fi
if [[ "$OVERWRITE_SCORES" == "1" ]]; then
  score_cmd+=(--overwrite)
fi
run "${score_cmd[@]}"

run env PYTHONPATH=src uv run python scripts/compare/compute_auroc_auprc_from_score_roots.py \
  --score-root "${LABEL}=${SCORE_DIR}" \
  --output-dir "$METRIC_DIR"

run env PYTHONPATH=src uv run python scripts/compare/plot_auroc_auprc_summaries.py \
  --summary "${LABEL}=${METRIC_DIR}/auroc_auprc_summary.csv" \
  --output-prefix "$COMPARE_PREFIX"

echo "done"
echo "summary: ${METRIC_DIR}/auroc_auprc_summary.csv"
echo "compare csv: ${COMPARE_PREFIX}_auroc_auprc.csv"
echo "compare png: ${COMPARE_PREFIX}_auroc.png"
echo "compare png: ${COMPARE_PREFIX}_auprc.png"
echo "compare png: ${COMPARE_PREFIX}_auroc_auprc.png"
