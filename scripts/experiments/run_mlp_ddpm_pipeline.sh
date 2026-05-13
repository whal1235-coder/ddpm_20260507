#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/train/train_ddpm_mlp.yaml"
OUTPUT_ROOT="outputs/mlp_ddpm_disease_parallel"
LABEL="mlp_ddpm"
GPUS="0,1,2,3,4,5,6,7"
TRAIN_STEPS=""
NUM_SAMPLES="32"
SAMPLE_ROOT=""
SAMPLE_SUBDIR="generated_test_indicators"
SAMPLE_BATCH_SIZE="128"
SCORE_DIR=""
METRIC_DIR=""
COMPARE_PREFIX="outputs/compare/all_models"
CHECKPOINT="checkpoint_best.pt"
STATE="model"
OVERWRITE_SAMPLES="0"
SKIP_TRAIN="0"
SKIP_SAMPLE="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Run disease-specific MLP DDPM experiments end to end.

Pipeline:
  1. Train one MLP DDPM per disease in parallel.
  2. Generate test indicator samples from each checkpoint.
  3. Score generated samples and compute AUROC/AUPRC.
  4. Add/replace this label in the compare CSV and regenerate PNGs.

Optional:
  --config PATH          Train config YAML. Default: configs/train/train_ddpm_mlp.yaml
  --output-root PATH     Disease-specific model output root.
  --label NAME           Model label used in compare CSV/plots. Default: mlp_ddpm
  --gpus LIST            GPU ids, comma-separated. Default: 0,1,2,3,4,5,6,7
  --steps N              Override train.steps.
  --num-samples N        Generated samples per disease. Default: 32
  --sample-root PATH     Generated sample root. Default: <output-root>/generated
  --sample-batch-size N  Sampling batch size. Default: 128
  --score-dir PATH       Score CSV dir. Default: <output-root>/test_scores_sample<N>
  --metric-dir PATH      AUROC/AUPRC dir. Default: <output-root>/auroc_auprc_sample<N>
  --compare-prefix PATH  Compare output prefix. Default: outputs/compare/all_models
  --checkpoint NAME      Checkpoint filename. Default: checkpoint_best.pt
  --state model|ema      Checkpoint state for sampling. Default: model
  --overwrite-samples    Regenerate existing sample parquet files.
  --skip-train           Reuse existing checkpoints.
  --skip-sample          Reuse existing sample parquet files and only rescore/compare.
  --dry-run              Print commands without running them.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --steps|--train-steps) TRAIN_STEPS="$2"; shift 2 ;;
    --num-samples) NUM_SAMPLES="$2"; shift 2 ;;
    --sample-root) SAMPLE_ROOT="$2"; shift 2 ;;
    --sample-batch-size) SAMPLE_BATCH_SIZE="$2"; shift 2 ;;
    --score-dir) SCORE_DIR="$2"; shift 2 ;;
    --metric-dir) METRIC_DIR="$2"; shift 2 ;;
    --compare-prefix) COMPARE_PREFIX="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --state) STATE="$2"; shift 2 ;;
    --overwrite-samples) OVERWRITE_SAMPLES="1"; shift ;;
    --skip-train) SKIP_TRAIN="1"; shift ;;
    --skip-sample) SKIP_SAMPLE="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$SAMPLE_ROOT" ]]; then
  SAMPLE_ROOT="${OUTPUT_ROOT}/generated"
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
echo "sample_root: $SAMPLE_ROOT"
echo "score_dir: $SCORE_DIR"
echo "metric_dir: $METRIC_DIR"
echo "compare_prefix: $COMPARE_PREFIX"

if [[ "$SKIP_TRAIN" != "1" ]]; then
  train_env=(
    env
    "CONFIG=$CONFIG"
    "OUTPUT_ROOT=$OUTPUT_ROOT"
    "GPUS=$GPUS"
  )
  if [[ -n "$TRAIN_STEPS" ]]; then
    train_env+=("STEPS=$TRAIN_STEPS")
  fi
  run "${train_env[@]}" bash scripts/train_ddpm/train_disease_ddpm_parallel.sh
fi

if [[ "$SKIP_SAMPLE" != "1" ]]; then
  sample_cmd=(
    env PYTHONPATH=src uv run python scripts/eval_ddpm/generate_disease_ddpm_test_indicators_parallel.py
    --model-root "$OUTPUT_ROOT"
    --output-root "$SAMPLE_ROOT"
    --output-subdir "$SAMPLE_SUBDIR"
    --checkpoint "$CHECKPOINT"
    --state "$STATE"
    --batch-size "$SAMPLE_BATCH_SIZE"
    --num-samples "$NUM_SAMPLES"
    --gpus "$GPUS"
  )
  if [[ "$OVERWRITE_SAMPLES" == "1" ]]; then
    sample_cmd+=(--overwrite)
  fi
  run "${sample_cmd[@]}"
fi

run env PYTHONPATH=src uv run python scripts/eval_ddpm/score_saved_disease_indicators.py \
  --model-root "$OUTPUT_ROOT" \
  --sample-root "$SAMPLE_ROOT" \
  --sample-layout disease \
  --output-subdir "$SAMPLE_SUBDIR" \
  --output-dir "$SCORE_DIR" \
  --num-samples "$NUM_SAMPLES"

run env PYTHONPATH=src uv run python scripts/compare/compute_auroc_auprc_from_score_roots.py \
  --score-root "${LABEL}=${SCORE_DIR}" \
  --output-dir "$METRIC_DIR"

run env PYTHONPATH=src uv run python scripts/compare/plot_auroc_auprc_summaries.py \
  --summary "${LABEL}=${METRIC_DIR}/auroc_auprc_summary.csv" \
  --output-prefix "$COMPARE_PREFIX"

echo "done"
echo "samples: ${SAMPLE_ROOT}"
echo "scores: ${SCORE_DIR}"
echo "summary: ${METRIC_DIR}/auroc_auprc_summary.csv"
echo "compare csv: ${COMPARE_PREFIX}_auroc_auprc.csv"
echo "compare png: ${COMPARE_PREFIX}_auroc.png"
echo "compare png: ${COMPARE_PREFIX}_auprc.png"
echo "compare png: ${COMPARE_PREFIX}_auroc_auprc.png"
