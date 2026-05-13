#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/mlp_ddpm_disease_parallel}"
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

printf '=== verify configs and preprocessed files ===\n'
env PYTHONPATH=src uv run python - <<'PY'
from pathlib import Path
import yaml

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
kinds = ("num", "cat", "num_mask", "cat_mask")
missing: list[Path] = []

for disease in diseases:
    config_path = Path(f"configs/train_mlp_disease_{disease}.yaml")
    if not config_path.exists():
        missing.append(config_path)
        continue
    config = yaml.safe_load(config_path.read_text())
    data = config["data"]
    condition = data["condition"]
    target = data["target"]
    source_dir = Path(condition.get("processed_dir", data["processed_dir"]))
    target_dir = Path(target.get("processed_dir", data["processed_dir"]))
    for split in splits:
        for kind in kinds:
            source_path = source_dir / condition[f"{kind}_{split}"]
            target_path = target_dir / target[f"{kind}_{split}"]
            if not source_path.exists():
                missing.append(source_path)
            if not target_path.exists():
                missing.append(target_path)

if missing:
    print("missing required files:")
    for path in missing:
        print(f"  {path}")
    raise SystemExit(1)

print("verified disease configs and train/valid arrays")
PY

for i in "${!DISEASES[@]}"; do
  disease="${DISEASES[$i]}"
  gpu="${GPUS[$i]}"
  config="configs/train_mlp_disease_${disease}.yaml"
  output_dir="${OUTPUT_ROOT}/${disease}"
  log_path="${OUTPUT_ROOT}/logs/${disease}.log"

  cmd=(
    env CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH=src
    uv run python scripts/train_mlp.py
    --config "${config}"
    --output-dir "${output_dir}"
  )
  if [[ -n "${STEPS}" ]]; then
    cmd+=(--steps "${STEPS}")
  fi

  printf 'launch disease=%s gpu=%s log=%s\n' "${disease}" "${gpu}" "${log_path}"
  "${cmd[@]}" >"${log_path}" 2>&1 &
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
