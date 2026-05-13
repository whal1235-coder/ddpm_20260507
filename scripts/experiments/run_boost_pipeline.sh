#!/usr/bin/env bash
set -euo pipefail

CONFIG="configs/train/train_boost.yaml"
OUTPUT_ROOT="outputs/disease_prediction/catboost_parallel"
LABEL="boost"
GPUS="0,1,2,3,4,5,6,7"
ITERATIONS=""
METRIC_DIR=""
COMPARE_PREFIX="outputs/compare/all_models"
SKIP_TRAIN="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Run disease-specific Boost experiments end to end.

Pipeline:
  1. Train one CatBoost classifier per disease in parallel.
  2. Compute AUROC/AUPRC from test predictions.
  3. Add/replace this label in the compare CSV and regenerate PNGs.

Optional:
  --config PATH          Train config YAML. Default: configs/train/train_boost.yaml
  --output-root PATH     Disease-specific model output root.
  --label NAME           Model label used in compare CSV/plots. Default: boost
  --gpus LIST            GPU ids, comma-separated. Default: 0,1,2,3,4,5,6,7
  --iterations N         Override CatBoost iterations.
  --metric-dir PATH      AUROC/AUPRC dir. Default: <output-root>/auroc_auprc
  --compare-prefix PATH  Compare output prefix. Default: outputs/compare/all_models
  --skip-train           Reuse existing predictions and run only metrics/compare.
  --dry-run              Print commands without running them.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --metric-dir) METRIC_DIR="$2"; shift 2 ;;
    --compare-prefix) COMPARE_PREFIX="$2"; shift 2 ;;
    --skip-train) SKIP_TRAIN="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$METRIC_DIR" ]]; then
  METRIC_DIR="${OUTPUT_ROOT}/auroc_auprc"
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
echo "metric_dir: $METRIC_DIR"
echo "compare_prefix: $COMPARE_PREFIX"

if [[ "$SKIP_TRAIN" != "1" ]]; then
  train_env=(
    env
    "CONFIG=$CONFIG"
    "OUTPUT_ROOT=$OUTPUT_ROOT"
    "GPU_LIST=${GPUS//,/ }"
  )
  if [[ -n "$ITERATIONS" ]]; then
    train_env+=("ITERATIONS=$ITERATIONS")
  fi
  run "${train_env[@]}" bash scripts/train_boost/train_disease_catboost_parallel.sh
fi

run env PYTHONPATH=src uv run python scripts/compare/compute_model_auroc_auprc.py \
  --models boost \
  --boost-root "$OUTPUT_ROOT" \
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
