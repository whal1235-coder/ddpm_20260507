"""Train disease-specific Conditional VAEs across available GPUs."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

DISEASES = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)


@dataclass(frozen=True)
class PlannedRun:
    disease: str
    output_dir: Path
    log_path: Path
    command: list[str]


def main() -> None:
    args = _parse_args()
    output_root = Path(args.output_root)
    logs_dir = output_root / "logs"
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    gpus = _parse_gpu_list(args.gpus)
    _verify_inputs(Path(args.config), args.diseases)
    planned = _plan_runs(args, output_root=output_root, logs_dir=logs_dir)

    print(f"config: {args.config}")
    print(f"output_root: {output_root}")
    print(f"diseases: {','.join(args.diseases)}")
    print(f"gpus: {','.join(gpus)}")
    print(f"planned_runs: {len(planned)}")

    if args.dry_run:
        for run in planned:
            print(f"[dry-run] {run.disease}: {' '.join(run.command)}")
        return

    _run_parallel(planned, gpus)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/train_conditional_vae.yaml")
    parser.add_argument("--output-root", default="outputs/conditional_vae_disease_parallel")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-rows-per-split", type=int)
    parser.add_argument("--masked-target-dropout", type=float)
    parser.add_argument("--log-every", type=int)
    parser.add_argument("--validate-every", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _verify_inputs(config_path: Path, diseases: list[str]) -> None:
    missing: list[Path] = []
    if not config_path.exists():
        missing.append(config_path)
    root = Path("datasets/preprocessed/gaussian_quantile")
    for source_name in ("questionnaire", "dietary"):
        for split in ("train", "valid"):
            for suffix in (".parquet", "_valid_value_mask.parquet"):
                path = root / source_name / f"{split}{suffix}"
                if not path.exists():
                    missing.append(path)
    for disease in diseases:
        for split in ("train", "valid"):
            for suffix in (".parquet", "_valid_value_mask.parquet"):
                path = root / disease / f"{split}{suffix}"
                if not path.exists():
                    missing.append(path)
    if missing:
        print("missing required files:")
        for path in missing:
            print(f"  {path}")
        raise SystemExit(1)


def _plan_runs(
    args: argparse.Namespace,
    *,
    output_root: Path,
    logs_dir: Path,
) -> list[PlannedRun]:
    planned: list[PlannedRun] = []
    for disease in args.diseases:
        output_dir = output_root / disease
        if output_dir.exists() and args.overwrite and not args.dry_run:
            shutil.rmtree(output_dir)
        if output_dir.exists() and not args.overwrite and any(output_dir.glob("checkpoint_*.pt")):
            print(f"[skip existing] {disease}: {output_dir}")
            continue
        command = [
            sys.executable,
            "-u",
            "scripts/train_vae/train_conditional_vae.py",
            "--config",
            str(args.config),
            "--target-dataset",
            disease,
            "--output-dir",
            str(output_dir),
        ]
        _append_optional(command, "--steps", args.steps)
        _append_optional(command, "--batch-size", args.batch_size)
        _append_optional(command, "--num-workers", args.num_workers)
        _append_optional(command, "--max-rows-per-split", args.max_rows_per_split)
        _append_optional(command, "--masked-target-dropout", args.masked_target_dropout)
        _append_optional(command, "--log-every", args.log_every)
        _append_optional(command, "--validate-every", args.validate_every)
        _append_optional(command, "--checkpoint-every", args.checkpoint_every)
        planned.append(
            PlannedRun(
                disease=disease,
                output_dir=output_dir,
                log_path=logs_dir / f"{disease}.log",
                command=command,
            )
        )
    return planned


def _append_optional(command: list[str], flag: str, value: int | float | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def _run_parallel(planned: list[PlannedRun], gpus: list[str]) -> None:
    pending = list(planned)
    running: dict[subprocess.Popen[bytes], tuple[PlannedRun, str]] = {}
    failures: list[tuple[PlannedRun, str, int]] = []

    try:
        while pending or running:
            while pending and len(running) < len(gpus):
                gpu = _first_free_gpu(gpus, running)
                run = pending.pop(0)
                process = _start_one(run, gpu)
                running[process] = (run, gpu)

            for process, (run, gpu) in list(running.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                del running[process]
                if return_code == 0:
                    print(f"[done gpu={gpu}] {run.disease}")
                else:
                    print(f"[failed gpu={gpu} code={return_code}] {run.disease} log={run.log_path}")
                    failures.append((run, gpu, return_code))

            if running:
                time.sleep(5)
    finally:
        for process, (run, gpu) in list(running.items()):
            if process.poll() is None:
                print(f"[stop gpu={gpu}] {run.disease}")
                process.terminate()

    if failures:
        print("failed runs:")
        for run, gpu, return_code in failures:
            print(f"- {run.disease}: gpu={gpu} exit_code={return_code} log={run.log_path}")
        raise SystemExit(1)


def _start_one(run: PlannedRun, gpu: str) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_pythonpath("src", env.get("PYTHONPATH"))
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    run.output_dir.mkdir(parents=True, exist_ok=True)
    run.log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[start gpu={gpu}] {run.disease} log={run.log_path}")
    command = " ".join(shlex.quote(part) for part in run.command)
    shell_command = f"set -o pipefail; {command} 2>&1 | tee {shlex.quote(str(run.log_path))}"
    process = subprocess.Popen(
        ["bash", "-lc", shell_command],
        cwd=REPO_ROOT,
        env=env,
    )
    return process


def _first_free_gpu(
    gpus: list[str],
    running: dict[subprocess.Popen[bytes], tuple[PlannedRun, str]],
) -> str:
    busy = {gpu for _, gpu in running.values()}
    for gpu in gpus:
        if gpu not in busy:
            return gpu
    raise RuntimeError("No free GPU available.")


def _parse_gpu_list(value: str) -> list[str]:
    parsed = [item.strip() for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("Expected at least one GPU id.")
    return parsed


def _prepend_pythonpath(path: str, current: str | None) -> str:
    if not current:
        return path
    return f"{path}{os.pathsep}{current}"


if __name__ == "__main__":
    main()
