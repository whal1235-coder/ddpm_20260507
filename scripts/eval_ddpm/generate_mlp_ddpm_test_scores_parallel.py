"""Generate MLP DDPM disease scores across multiple GPUs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import DISEASES  # noqa: E402


@dataclass(frozen=True)
class PlannedDisease:
    disease: str
    output_path: Path
    log_path: Path
    command: list[str]


def main() -> None:
    args = _parse_args()
    gpus = _parse_gpu_list(args.gpus)
    jobs = _plan_jobs(args)

    print(f"model_root: {args.model_root}", flush=True)
    print(f"output_dir: {args.output_dir}", flush=True)
    print(f"split: {args.split}", flush=True)
    print(f"diseases: {','.join(args.diseases)}", flush=True)
    print(f"num_samples: {args.num_samples}", flush=True)
    print(f"batch_size: {args.batch_size}", flush=True)
    print(f"planned_diseases: {len(jobs)}", flush=True)
    print(f"gpus: {','.join(gpus)}", flush=True)

    if args.dry_run:
        for job in jobs:
            print(f"[dry-run] {job.disease}: {' '.join(job.command)}", flush=True)
        return

    _run_parallel(jobs, gpus)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="outputs/mlp_ddpm_disease_parallel")
    parser.add_argument("--output-dir", default="outputs/mlp_ddpm_disease_parallel/test_scores")
    parser.add_argument("--logs-dir", help="Defaults to <output-dir>/logs.")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--state", choices=["model", "ema"], default="model")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, help="Optional per-disease row cap for smoke runs.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _plan_jobs(args: argparse.Namespace) -> list[PlannedDisease]:
    output_dir = Path(args.output_dir)
    logs_dir = Path(args.logs_dir) if args.logs_dir else output_dir / "logs"
    jobs: list[PlannedDisease] = []
    for disease in args.diseases:
        output_path = output_dir / f"{disease}.csv"
        if output_path.exists() and not args.overwrite:
            print(f"[skip existing] {disease}: {output_path}", flush=True)
            continue

        command = [
            sys.executable,
            "scripts/eval_ddpm/generate_mlp_ddpm_test_scores.py",
            "--model-root",
            str(args.model_root),
            "--output-dir",
            str(args.output_dir),
            "--labels-path",
            str(args.labels_path),
            "--metadata-path",
            str(args.metadata_path),
            "--skip-years-path",
            str(args.skip_years_path),
            "--data-path-template",
            str(args.data_path_template),
            "--years",
            *[str(year) for year in args.years],
            "--sas-encoding",
            str(args.sas_encoding),
            "--diseases",
            disease,
            "--split",
            str(args.split),
            "--state",
            str(args.state),
            "--batch-size",
            str(args.batch_size),
            "--num-samples",
            str(args.num_samples),
            "--seed",
            str(args.seed),
            "--device",
            "cuda",
        ]
        if args.max_rows is not None:
            command.extend(["--max-rows", str(args.max_rows)])
        if args.overwrite:
            command.append("--overwrite")

        jobs.append(
            PlannedDisease(
                disease=disease,
                output_path=output_path,
                log_path=logs_dir / f"{disease}.log",
                command=command,
            )
        )
    return jobs


def _run_parallel(jobs: list[PlannedDisease], gpus: list[str]) -> None:
    if len(jobs) > len(gpus):
        print(
            f"warning: {len(jobs)} diseases planned for {len(gpus)} GPUs; "
            "remaining diseases will start as GPUs free up.",
            flush=True,
        )

    pending = list(jobs)
    running: dict[subprocess.Popen[bytes], tuple[PlannedDisease, str, object]] = {}
    failures: list[tuple[PlannedDisease, str, int]] = []

    try:
        while pending or running:
            while pending and len(running) < len(gpus):
                gpu = _first_free_gpu(gpus, running)
                job = pending.pop(0)
                process, log_file = _start_one(job, gpu)
                running[process] = (job, gpu, log_file)

            for process, (job, gpu, log_file) in list(running.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                log_file.close()
                del running[process]
                if return_code == 0:
                    print(f"[done gpu={gpu}] {job.disease} output={job.output_path}", flush=True)
                else:
                    print(
                        f"[failed gpu={gpu} code={return_code}] {job.disease} log={job.log_path}",
                        flush=True,
                    )
                    failures.append((job, gpu, return_code))

            if running:
                time.sleep(5)
    finally:
        for process, (job, gpu, log_file) in list(running.items()):
            if process.poll() is None:
                print(f"[stop gpu={gpu}] {job.disease}", flush=True)
                process.terminate()
            log_file.close()

    if failures:
        print("failed diseases:", flush=True)
        for job, gpu, return_code in failures:
            print(
                f"- {job.disease}: gpu={gpu} exit_code={return_code} log={job.log_path}",
                flush=True,
            )
        raise SystemExit(1)


def _start_one(job: PlannedDisease, gpu: str) -> tuple[subprocess.Popen[bytes], object]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_pythonpath("src", env.get("PYTHONPATH"))
    env["CUDA_VISIBLE_DEVICES"] = gpu
    job.output_path.parent.mkdir(parents=True, exist_ok=True)
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = job.log_path.open("wb")
    print(f"[start gpu={gpu}] {job.disease} log={job.log_path}", flush=True)
    process = subprocess.Popen(
        job.command,
        cwd=REPO_ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return process, log_file


def _first_free_gpu(
    gpus: list[str],
    running: dict[subprocess.Popen[bytes], tuple[PlannedDisease, str, object]],
) -> str:
    busy = {gpu for _, gpu, _ in running.values()}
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
