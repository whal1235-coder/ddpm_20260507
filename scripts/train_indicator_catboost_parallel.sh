#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/train_indicator_catboost.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/indicator_prediction/catboost_parallel}"
ITERATIONS="${ITERATIONS:-2000}"
TASK_TYPE="${TASK_TYPE:-GPU}"

GPU0_TARGETS=(HE_glu HE_HDL_st2)
GPU1_TARGETS=(HE_HbA1c HE_ast)
GPU2_TARGETS=(HE_sbp HE_alt)
GPU3_TARGETS=(HE_dbp HE_hepaB)
GPU4_TARGETS=(HE_chol HE_hepaC)
GPU5_TARGETS=(HE_TG HE_crea)
GPU6_TARGETS=(HE_Upro)
GPU7_TARGETS=(HE_HB)

mkdir -p "${OUTPUT_ROOT}/logs"

run_gpu_queue() {
  local gpu="$1"
  shift
  local targets=("$@")
  local target output_dir log_path

  for target in "${targets[@]}"; do
    output_dir="${OUTPUT_ROOT}/${target}"
    log_path="${OUTPUT_ROOT}/logs/gpu${gpu}_${target}.log"
    printf 'gpu=%s start target=%s log=%s\n' "${gpu}" "${target}" "${log_path}"
    env PYTHONPATH=src uv run python scripts/train_indicator_catboost.py \
      --config "${CONFIG}" \
      --targets "${target}" \
      --task-type "${TASK_TYPE}" \
      --devices "${gpu}" \
      --iterations "${ITERATIONS}" \
      --output-dir "${output_dir}" \
      >"${log_path}" 2>&1
    printf 'gpu=%s done target=%s\n' "${gpu}" "${target}"
  done
}

pids=()
run_gpu_queue 0 "${GPU0_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 1 "${GPU1_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 2 "${GPU2_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 3 "${GPU3_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 4 "${GPU4_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 5 "${GPU5_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 6 "${GPU6_TARGETS[@]}" &
pids+=("$!")
run_gpu_queue 7 "${GPU7_TARGETS[@]}" &
pids+=("$!")

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  printf 'one or more GPU queues failed; check logs in %s/logs\n' "${OUTPUT_ROOT}" >&2
  exit 1
fi

OUTPUT_ROOT="${OUTPUT_ROOT}" env PYTHONPATH=src uv run python - <<'PY'
import os
from pathlib import Path

import pandas as pd

output_root = Path(os.environ["OUTPUT_ROOT"])
rows = []
for summary_path in sorted(output_root.glob("*/summary.csv")):
    frame = pd.read_csv(summary_path)
    frame.insert(0, "run_dir", str(summary_path.parent))
    rows.append(frame)

if not rows:
    print("no summaries found")
    raise SystemExit(0)

summary = pd.concat(rows, ignore_index=True)
target_order = [
    "HE_glu",
    "HE_HbA1c",
    "HE_sbp",
    "HE_dbp",
    "HE_chol",
    "HE_TG",
    "HE_HDL_st2",
    "HE_ast",
    "HE_alt",
    "HE_hepaB",
    "HE_hepaC",
    "HE_crea",
    "HE_Upro",
    "HE_HB",
]
summary["_order"] = summary["target"].map({target: i for i, target in enumerate(target_order)})
summary = summary.sort_values("_order").drop(columns=["_order"])
summary.to_csv(output_root / "summary.csv", index=False)

common_cols = ["target", "model_type", "test_rows", "best_iteration"]
reg_cols = ["test_rmse", "test_mae", "test_r2"]
cat_cols = ["test_accuracy", "test_balanced_accuracy", "test_auroc", "test_auprc"]
cols = [col for col in [*common_cols, *reg_cols, *cat_cols] if col in summary.columns]
print(summary[cols].to_string(index=False))
print(f"saved summary: {output_root / 'summary.csv'}")
PY
