#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/train_disease_catboost.yaml}"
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

GPUS=(0 1 2 3 4 5 6 7)

mkdir -p "${OUTPUT_ROOT}/logs"

pids=()
for i in "${!TARGETS[@]}"; do
  target="${TARGETS[$i]}"
  gpu="${GPUS[$i]}"
  output_dir="${OUTPUT_ROOT}/${target}_run"
  log_path="${OUTPUT_ROOT}/logs/${target}.log"

  cmd=(
    env PYTHONPATH=src
    uv run python scripts/train_disease_catboost.py
    --config "${CONFIG}"
    --targets "${target}"
    --task-type GPU
    --devices "${gpu}"
    --output-dir "${output_dir}"
  )
  if [[ -n "${ITERATIONS}" ]]; then
    cmd+=(--iterations "${ITERATIONS}")
  fi

  printf 'launch target=%s gpu=%s log=%s\n' "${target}" "${gpu}" "${log_path}"
  "${cmd[@]}" >"${log_path}" 2>&1 &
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
        "test_auroc",
        "test_auprc",
        "test_sensitivity",
        "test_specificity",
        "test_rows",
        "test_positive",
        "valid_auroc",
    ]
    print(summary[cols].to_string(index=False))
    print(f"saved summary: {output_root / 'summary.csv'}")
else:
    print("no per-target summaries found")
PY
