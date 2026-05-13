"""Generate disease-specific Conditional VAE scores across GPUs."""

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
    model_dir: Path
    output_path: Path
    log_path: Path
    command: list[str]


def main() -> None:
    args = _parse_args()
    model_root = Path(args.model_root)
    score_dir = Path(args.output_dir)
    logs_dir = score_dir / "logs"
    score_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    gpus = _parse_gpu_list(args.gpus)
    planned = _plan_diseases(args, model_root=model_root, score_dir=score_dir, logs_dir=logs_dir)

    print(f"model_root: {model_root}")
    print(f"output_dir: {score_dir}")
    print(f"diseases: {','.join(args.diseases)}")
    print(f"num_samples: {args.num_samples}")
    print(f"batch_size: {args.batch_size}")
    print(f"planned_diseases: {len(planned)}")
    print(f"gpus: {','.join(gpus)}")

    if args.dry_run:
        for job in planned:
            print(f"[dry-run] {job.disease}: {' '.join(job.command)}")
        return

    _run_parallel(planned, gpus)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--categorical-mode", choices=["sample", "argmax"], default="sample")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _plan_diseases(
    args: argparse.Namespace,
    *,
    model_root: Path,
    score_dir: Path,
    logs_dir: Path,
) -> list[PlannedDisease]:
    jobs: list[PlannedDisease] = []
    for disease in args.diseases:
        model_dir = model_root / disease
        output_path = score_dir / f"{disease}.csv"
        if not args.dry_run:
            _verify_model_dir(model_dir, checkpoint=args.checkpoint)
        if output_path.exists() and not args.overwrite:
            print(f"[skip existing] {disease}: {output_path}")
            continue

        command = [
            sys.executable,
            "scripts/eval_vae/generate_conditional_vae_test_scores.py",
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(score_dir),
            "--checkpoint",
            str(args.checkpoint),
            "--labels-path",
            str(args.labels_path),
            "--metadata-path",
            str(args.metadata_path),
            "--skip-years-path",
            str(args.skip_years_path),
            "--data-path-template",
            str(args.data_path_template),
            "--sas-encoding",
            str(args.sas_encoding),
            "--years",
            *[str(year) for year in args.years],
            "--diseases",
            disease,
            "--batch-size",
            str(args.batch_size),
            "--num-samples",
            str(args.num_samples),
            "--seed",
            str(args.seed),
            "--device",
            "cuda",
            "--categorical-mode",
            str(args.categorical_mode),
            "--overwrite",
        ]
        if args.max_rows is not None:
            command.extend(["--max-rows", str(args.max_rows)])

        jobs.append(
            PlannedDisease(
                disease=disease,
                model_dir=model_dir,
                output_path=output_path,
                log_path=logs_dir / f"{disease}.log",
                command=command,
            )
        )
    return jobs


def _verify_model_dir(model_dir: Path, *, checkpoint: str) -> None:
    missing = [
        path
        for path in (
            model_dir,
            model_dir / checkpoint,
        )
        if not path.exists()
    ]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Missing required Conditional VAE artifact(s):\n{formatted}")


def _run_parallel(jobs: list[PlannedDisease], gpus: list[str]) -> None:
    if len(jobs) > len(gpus):
        print(
            f"warning: {len(jobs)} diseases planned for {len(gpus)} GPUs; "
            "remaining diseases will start as GPUs free up."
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
                    print(f"[done gpu={gpu}] {job.disease} output={job.output_path}")
                else:
                    print(f"[failed gpu={gpu} code={return_code}] {job.disease} log={job.log_path}")
                    failures.append((job, gpu, return_code))

            if running:
                time.sleep(5)
    finally:
        for process, (job, gpu, log_file) in list(running.items()):
            if process.poll() is None:
                print(f"[stop gpu={gpu}] {job.disease}")
                process.terminate()
            log_file.close()

    if failures:
        print("failed diseases:")
        for job, gpu, return_code in failures:
            print(f"- {job.disease}: gpu={gpu} exit_code={return_code} log={job.log_path}")
        raise SystemExit(1)


def _start_one(job: PlannedDisease, gpu: str) -> tuple[subprocess.Popen[bytes], object]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_pythonpath("src", env.get("PYTHONPATH"))
    env["CUDA_VISIBLE_DEVICES"] = gpu
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = job.log_path.open("wb")
    print(f"[start gpu={gpu}] {job.disease} log={job.log_path}")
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
