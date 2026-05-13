#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/mlp_ddpm_disease_parallel}"
CONFIG="${CONFIG:-configs/train/train_ddpm_mlp.yaml}"
STEPS="${STEPS:-}"
GPUS_CSV="${GPUS:-0,1,2,3,4,5,6,7}"

DISEASES=(
  diabetes
  hypertension
  dyslipidemia
  liver_disease
  hepatitis_b
  hepatitis_c
  kidney_disease
  anemia
)

IFS=',' read -r -a GPUS <<<"${GPUS_CSV}"
if [[ "${#GPUS[@]}" -lt "${#DISEASES[@]}" ]]; then
  printf 'need at least %s GPUs, got %s: %s\n' \
    "${#DISEASES[@]}" "${#GPUS[@]}" "${GPUS_CSV}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}/logs"

pids=()
cleanup() {
  if [[ "${#pids[@]}" -gt 0 ]]; then
    printf 'stopping child training processes: %s\n' "${pids[*]}" >&2
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

printf '=== verify config and preprocessed files ===\n'
env PYTHONPATH=src uv run python - <<'PY'
from pathlib import Path

diseases = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)
splits = ("train", "valid")
missing: list[Path] = []

base_config = Path("configs/train/train_ddpm_mlp.yaml")
if not base_config.exists():
    missing.append(base_config)
source_root = Path("datasets/preprocessed/gaussian_quantile")
for source_name in ("questionnaire", "dietary"):
    source_dir = source_root / source_name
    for split in splits:
        for suffix in (".parquet", "_valid_value_mask.parquet"):
            path = source_dir / f"{split}{suffix}"
            if not path.exists():
                missing.append(path)

for disease in diseases:
    target_dir = source_root / disease
    for split in splits:
        for suffix in (".parquet", "_valid_value_mask.parquet"):
            target_path = target_dir / f"{split}{suffix}"
            if not target_path.exists():
                missing.append(target_path)

if missing:
    print("missing required files:")
    for path in missing:
        print(f"  {path}")
    raise SystemExit(1)

print("verified base config and train/valid preprocessed datasets")
PY

for i in "${!DISEASES[@]}"; do
  disease="${DISEASES[$i]}"
  gpu="${GPUS[$i]}"
  output_dir="${OUTPUT_ROOT}/${disease}"
  log_path="${OUTPUT_ROOT}/logs/${disease}.log"

  cmd=(
    env CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH=src PYTHONUNBUFFERED=1
    uv run python -u scripts/train_ddpm/train_mlp.py
    --config "${CONFIG}"
    --target-dataset "${disease}"
    --output-dir "${output_dir}"
  )
  if [[ -n "${STEPS}" ]]; then
    cmd+=(--steps "${STEPS}")
  fi

  printf 'launch disease=%s gpu=%s log=%s\n' "${disease}" "${gpu}" "${log_path}"
  (
    set -o pipefail
    "${cmd[@]}" 2>&1 | tee "${log_path}"
  ) &
  pids+=("$!")
done

failed=0
for i in "${!pids[@]}"; do
  disease="${DISEASES[$i]}"
  pid="${pids[$i]}"
  if wait "${pid}"; then
    printf 'done disease=%s pid=%s\n' "${disease}" "${pid}"
  else
    status="$?"
    printf 'failed disease=%s pid=%s status=%s log=%s\n' \
      "${disease}" "${pid}" "${status}" "${OUTPUT_ROOT}/logs/${disease}.log" >&2
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  exit 1
fi

printf 'all disease DDPM trainings completed: %s\n' "${OUTPUT_ROOT}"
