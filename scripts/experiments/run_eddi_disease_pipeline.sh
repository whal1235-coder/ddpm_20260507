#!/usr/bin/env bash
set -euo pipefail

CONFIG=""
OUTPUT_ROOT=""
LABEL=""
GPUS="0,1,2,3,4,5,6,7"
NUM_SAMPLES="8"
TRAIN_STEPS=""
TRAIN_BATCH_SIZE=""
NUM_TIMESTEPS=""
SAMPLE_BATCH_SIZE="256"
SAMPLE_SUBDIR=""
COMPARE_PREFIX="outputs/compare/all_models"
OVERWRITE_TRAIN="0"
OVERWRITE_SAMPLES="0"
DRY_RUN="0"
INCLUDE_LEGACY="0"

usage() {
  cat <<'EOF'
Run a disease-specific EDDI Transformer experiment end to end.

Required:
  --config PATH          Train config YAML.
  --output-root PATH     Disease-specific model output root.
  --label NAME           Model label used in AUROC/AUPRC summary.

Optional:
  --gpus LIST            GPU ids for train/sampling. Default: 0,1,2,3,4,5,6,7
  --num-samples N        Generated samples per disease. Default: 8
  --steps N              Override train.steps.
  --train-batch-size N   Override training batch size.
  --num-timesteps N      Override diffusion.num_timesteps.
  --sample-batch-size N  Sampling batch size. Default: 256
  --sample-subdir NAME   Generated sample subdir. Default: generated_test_indicators_sample<N>
  --compare-prefix PATH  Compare output prefix. Default: outputs/compare/all_models
  --overwrite-train      Pass --overwrite to training.
  --overwrite-samples    Pass --overwrite to sampling.
  --overwrite            Pass both --overwrite-train and --overwrite-samples.
  --include-legacy       Include outputs/Transformer_legacy in compare plots.
  --dry-run              Print commands without running them.

Example:
  scripts/experiments/run_eddi_disease_pipeline.sh \
    --config configs/train/train_ddpm_transformer_eddi_source_small_layerwise_kv.yaml \
    --output-root outputs/transformer_eddi_source_layerwise_kv_disease_parallel \
    --label EDDI_Source_Disease_LayerwiseKV_10k_8samples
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
    --steps)
      TRAIN_STEPS="$2"
      shift 2
      ;;
    --train-batch-size)
      TRAIN_BATCH_SIZE="$2"
      shift 2
      ;;
    --num-timesteps)
      NUM_TIMESTEPS="$2"
      shift 2
      ;;
    --sample-batch-size)
      SAMPLE_BATCH_SIZE="$2"
      shift 2
      ;;
    --sample-subdir)
      SAMPLE_SUBDIR="$2"
      shift 2
      ;;
    --compare-prefix)
      COMPARE_PREFIX="$2"
      shift 2
      ;;
    --overwrite-train)
      OVERWRITE_TRAIN="1"
      shift
      ;;
    --overwrite-samples)
      OVERWRITE_SAMPLES="1"
      shift
      ;;
    --overwrite)
      OVERWRITE_TRAIN="1"
      OVERWRITE_SAMPLES="1"
      shift
      ;;
    --include-legacy)
      INCLUDE_LEGACY="1"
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

if [[ -z "$CONFIG" || -z "$OUTPUT_ROOT" || -z "$LABEL" ]]; then
  echo "--config, --output-root, and --label are required." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "config not found: $CONFIG" >&2
  exit 1
fi

if [[ -z "$SAMPLE_SUBDIR" ]]; then
  SAMPLE_SUBDIR="generated_test_indicators_sample${NUM_SAMPLES}"
fi

SCORE_DIR="${OUTPUT_ROOT}/test_scores_sample${NUM_SAMPLES}"
METRIC_DIR="${OUTPUT_ROOT}/auroc_auprc_sample${NUM_SAMPLES}"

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
echo "sample_subdir: $SAMPLE_SUBDIR"
echo "score_dir: $SCORE_DIR"
echo "metric_dir: $METRIC_DIR"
echo "compare_prefix: $COMPARE_PREFIX"
echo "include_legacy: $INCLUDE_LEGACY"

train_cmd=(
  env PYTHONPATH=src uv run python scripts/train_ddpm/train_disease_transformer_parallel.py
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
if [[ -n "$NUM_TIMESTEPS" ]]; then
  train_cmd+=(--num-timesteps "$NUM_TIMESTEPS")
fi
if [[ "$OVERWRITE_TRAIN" == "1" ]]; then
  train_cmd+=(--overwrite)
fi
run "${train_cmd[@]}"

sample_cmd=(
  env PYTHONPATH=src uv run python scripts/eval_ddpm/generate_disease_ddpm_test_indicators_parallel.py
  --model-root "$OUTPUT_ROOT"
  --output-subdir "$SAMPLE_SUBDIR"
  --gpus "$GPUS"
  --num-samples "$NUM_SAMPLES"
  --batch-size "$SAMPLE_BATCH_SIZE"
)
if [[ "$OVERWRITE_SAMPLES" == "1" ]]; then
  sample_cmd+=(--overwrite)
fi
run "${sample_cmd[@]}"

run env PYTHONPATH=src uv run python scripts/eval_ddpm/score_saved_disease_indicators.py \
  --model-root "$OUTPUT_ROOT" \
  --output-subdir "$SAMPLE_SUBDIR" \
  --output-dir "$SCORE_DIR" \
  --num-samples "$NUM_SAMPLES"

run env PYTHONPATH=src uv run python scripts/compare/compute_auroc_auprc_from_score_roots.py \
  --score-root "${LABEL}=${SCORE_DIR}" \
  --output-dir "$METRIC_DIR"

if [[ "$INCLUDE_LEGACY" == "1" ]]; then
  mapfile -t summary_paths < <(find outputs -path '*/auroc_auprc_summary.csv' -print | sort)
else
  mapfile -t summary_paths < <(
    find outputs \
      -path 'outputs/Transformer_legacy' -prune -o \
      -path '*/auroc_auprc_summary.csv' -print | sort
  )
fi
if [[ "${#summary_paths[@]}" -eq 0 ]]; then
  echo "no AUROC/AUPRC summaries found under outputs." >&2
  exit 1
fi

plot_cmd=(
  env PYTHONPATH=src uv run python scripts/compare/plot_auroc_auprc_summaries.py
  --output-prefix "$COMPARE_PREFIX"
)
for summary_path in "${summary_paths[@]}"; do
  plot_cmd+=(--summary "$summary_path")
done
run "${plot_cmd[@]}"

echo "done"
echo "summary: ${METRIC_DIR}/auroc_auprc_summary.csv"
echo "compare: ${COMPARE_PREFIX}_auroc.png"
echo "compare: ${COMPARE_PREFIX}_auprc.png"
echo "compare: ${COMPARE_PREFIX}_auroc_auprc.png"
