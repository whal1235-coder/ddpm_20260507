#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/train/train_conditional_vae.yaml"
OUTPUT_ROOT="outputs/conditional_vae_disease_parallel"
LABEL="conditional_vae_disease"
GPUS="0,1,2,3,4,5,6,7"
NUM_SAMPLES="32"
TRAIN_STEPS=""
TRAIN_BATCH_SIZE=""
TRAIN_NUM_WORKERS=""
MASKED_TARGET_DROPOUT=""
SCORE_BATCH_SIZE="512"
SCORE_DIR=""
METRIC_DIR=""
COMPARE_PREFIX="outputs/compare/all_models"
COMPARE_SUMMARIES=()
RESET_COMPARE="0"
CATEGORY_MODE="sample"
CHECKPOINT="checkpoint_best.pt"
MAX_ROWS=""
OVERWRITE_TRAIN="0"
OVERWRITE_SCORES="0"
SKIP_TRAIN="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Run disease-specific Conditional VAE experiments end to end.

Pipeline:
  1. Train one Conditional VAE per disease in parallel across GPUs.
  2. Generate disease score CSVs from each disease-specific checkpoint.
  3. Compute AUROC/AUPRC summary.
  4. Read existing compare CSV, add/replace this label's rows, regenerate PNGs.

Optional:
  --config PATH             Train config YAML. Default: configs/train/train_conditional_vae.yaml
  --output-root PATH        Disease-specific model output root.
  --label NAME              Model label used in compare CSV/plots.
  --gpus LIST               GPU ids for train/scoring. Default: 0,1,2,3,4,5,6,7
  --num-samples N           Generated samples per disease. Default: 32
  --steps N                 Override train.steps.
  --train-batch-size N      Override training batch size.
  --train-num-workers N     Override train.num_workers.
  --masked-target-dropout P Artificially hide observed target inputs during training.
  --score-batch-size N      Scoring batch size. Default: 512
  --score-dir PATH          Score CSV dir. Default: <output-root>/test_scores_sample<N>
  --metric-dir PATH         AUROC/AUPRC dir. Default: <output-root>/auroc_auprc_sample<N>
  --compare-prefix PATH     Compare output prefix. Default: outputs/compare/all_models
  --compare-summary SPEC    Extra baseline summary, as MODEL=PATH. May be repeated.
  --reset-compare           Rebuild compare CSV from supplied summaries only.
  --categorical-mode MODE   sample or argmax. Default: sample
  --checkpoint NAME         Checkpoint filename. Default: checkpoint_best.pt
  --max-rows N              Smoke-test row cap for scoring.
  --overwrite-train         Retrain even if checkpoints already exist.
  --overwrite-scores        Overwrite existing score CSVs.
  --overwrite               Pass both --overwrite-train and --overwrite-scores.
  --skip-train              Reuse existing checkpoints and run only scoring/compare.
  --dry-run                 Print commands without running them.

Example:
  scripts/experiments/run_disease_conditional_vae_pipeline.sh \
    --num-samples 32 \
    --gpus 0,1,2,3,4,5,6,7 \
    --overwrite-scores
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --label)
      LABEL="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --num-samples)
      NUM_SAMPLES="$2"
      shift 2
      ;;
    --steps|--train-steps)
      TRAIN_STEPS="$2"
      shift 2
      ;;
    --train-batch-size)
      TRAIN_BATCH_SIZE="$2"
      shift 2
      ;;
    --train-num-workers)
      TRAIN_NUM_WORKERS="$2"
      shift 2
      ;;
    --masked-target-dropout)
      MASKED_TARGET_DROPOUT="$2"
      shift 2
      ;;
    --score-batch-size)
      SCORE_BATCH_SIZE="$2"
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
    --compare-summary)
      COMPARE_SUMMARIES+=("$2")
      shift 2
      ;;
    --reset-compare)
      RESET_COMPARE="1"
      shift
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
    --overwrite-train)
      OVERWRITE_TRAIN="1"
      shift
      ;;
    --overwrite-scores)
      OVERWRITE_SCORES="1"
      shift
      ;;
    --overwrite)
      OVERWRITE_TRAIN="1"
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

if [[ -z "$SCORE_DIR" ]]; then
  SCORE_DIR="${OUTPUT_ROOT}/test_scores_sample${NUM_SAMPLES}"
fi
if [[ -z "$METRIC_DIR" ]]; then
  METRIC_DIR="${OUTPUT_ROOT}/auroc_auprc_sample${NUM_SAMPLES}"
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
echo "output_root: $OUTPUT_ROOT"
echo "label: $LABEL"
echo "gpus: $GPUS"
echo "num_samples: $NUM_SAMPLES"
echo "score_dir: $SCORE_DIR"
echo "metric_dir: $METRIC_DIR"
echo "compare_prefix: $COMPARE_PREFIX"
if [[ "${#COMPARE_SUMMARIES[@]}" -gt 0 ]]; then
  echo "compare_summaries: ${COMPARE_SUMMARIES[*]}"
fi
echo "reset_compare: $RESET_COMPARE"

if [[ "$SKIP_TRAIN" != "1" ]]; then
  train_cmd=(
    env PYTHONPATH=src uv run python scripts/train_vae/train_disease_conditional_vae_parallel.py
    --config "$CONFIG"
    --output-root "$OUTPUT_ROOT"
    --gpus "$GPUS"
  )
  if [[ -n "$TRAIN_STEPS" ]]; then
    train_cmd+=(--steps "$TRAIN_STEPS")
  fi
  if [[ -n "$TRAIN_BATCH_SIZE" ]]; then
    train_cmd+=(--batch-size "$TRAIN_BATCH_SIZE")
  fi
  if [[ -n "$TRAIN_NUM_WORKERS" ]]; then
    train_cmd+=(--num-workers "$TRAIN_NUM_WORKERS")
  fi
  if [[ -n "$MASKED_TARGET_DROPOUT" ]]; then
    train_cmd+=(--masked-target-dropout "$MASKED_TARGET_DROPOUT")
  fi
  if [[ "$OVERWRITE_TRAIN" == "1" ]]; then
    train_cmd+=(--overwrite)
  fi
  run "${train_cmd[@]}"
fi

score_cmd=(
  env PYTHONPATH=src uv run python scripts/eval_vae/generate_disease_conditional_vae_test_scores_parallel.py
  --model-root "$OUTPUT_ROOT"
  --output-dir "$SCORE_DIR"
  --gpus "$GPUS"
  --checkpoint "$CHECKPOINT"
  --num-samples "$NUM_SAMPLES"
  --batch-size "$SCORE_BATCH_SIZE"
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

compare_cmd=(
  env PYTHONPATH=src uv run python scripts/compare/plot_auroc_auprc_summaries.py
)
if [[ "$RESET_COMPARE" == "1" ]]; then
  compare_cmd+=(--reset)
fi
for summary in "${COMPARE_SUMMARIES[@]}"; do
  compare_cmd+=(--summary "$summary")
done
compare_cmd+=(
  --summary "${LABEL}=${METRIC_DIR}/auroc_auprc_summary.csv"
  --output-prefix "$COMPARE_PREFIX"
)
run "${compare_cmd[@]}"

echo "done"
echo "summary: ${METRIC_DIR}/auroc_auprc_summary.csv"
echo "compare csv: ${COMPARE_PREFIX}_auroc_auprc.csv"
echo "compare png: ${COMPARE_PREFIX}_auroc.png"
echo "compare png: ${COMPARE_PREFIX}_auprc.png"
echo "compare png: ${COMPARE_PREFIX}_auroc_auprc.png"
