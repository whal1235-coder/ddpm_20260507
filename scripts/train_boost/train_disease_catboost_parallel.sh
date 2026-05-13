#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/train/train_boost.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/disease_prediction/catboost_parallel}"
ITERATIONS="${ITERATIONS:-}"

TARGETS=(
  diabetes
  hypertension
  dyslipidemia
  liver_disease
  hepatitis_b
  hepatitis_c
  kidney_disease
  anemia
)

read -r -a GPUS <<< "${GPU_LIST:-0 1 2 3 4 5 6 0}"

mkdir -p "${OUTPUT_ROOT}/logs"

pids=()
for i in "${!TARGETS[@]}"; do
  target="${TARGETS[$i]}"
  gpu="${GPUS[$i]}"
  output_dir="${OUTPUT_ROOT}/${target}_run"
  log_path="${OUTPUT_ROOT}/logs/${target}.log"

  cmd=(
    env PYTHONPATH=src CUDA_VISIBLE_DEVICES="${gpu}"
    uv run python scripts/train_boost/train_disease_catboost.py
    --config "${CONFIG}"
    --targets "${target}"
    --task-type GPU
    --devices "0"
    --output-dir "${output_dir}"
    --train-dir "${output_dir}/catboost_info"
  )
  if [[ -n "${ITERATIONS}" ]]; then
    cmd+=(--iterations "${ITERATIONS}")
  fi

  printf 'launch target=%s gpu=%s log=%s\n' "${target}" "${gpu}" "${log_path}"
  (
    set -o pipefail
    "${cmd[@]}" 2>&1 | tee "${log_path}"
  ) &
  pids+=("$!")
done

failed=0
for i in "${!pids[@]}"; do
  target="${TARGETS[$i]}"
  pid="${pids[$i]}"
  if wait "${pid}"; then
    printf 'done target=%s pid=%s\n' "${target}" "${pid}"
  else
    status="$?"
    printf 'failed target=%s pid=%s status=%s log=%s\n' \
      "${target}" "${pid}" "${status}" "${OUTPUT_ROOT}/logs/${target}.log" >&2
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  exit 1
fi

OUTPUT_ROOT="${OUTPUT_ROOT}" env PYTHONPATH=src uv run python - <<'PY'
import os
from pathlib import Path
import pandas as pd

output_root = Path(os.environ["OUTPUT_ROOT"])
rows = []
for summary_path in sorted(output_root.glob("*_run/summary.csv")):
    frame = pd.read_csv(summary_path)
    frame.insert(0, "run_dir", str(summary_path.parent))
    rows.append(frame)

if rows:
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(output_root / "summary.csv", index=False)
    cols = [
        "target",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_majority_baseline_accuracy",
        "test_auprc",
        "test_auprc_lift",
        "test_positive_rate",
        "test_auroc",
        "test_sensitivity",
        "test_specificity",
        "test_rows",
        "test_positive",
        "valid_auprc",
        "valid_auprc_lift",
        "valid_auroc",
    ]
    summary = summary.sort_values("test_auprc", ascending=False)
    print(summary[cols].to_string(index=False))
    print(f"saved summary: {output_root / 'summary.csv'}")
else:
    print("no per-target summaries found")
PY
