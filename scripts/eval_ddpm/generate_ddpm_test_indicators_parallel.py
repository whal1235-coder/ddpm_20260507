"""Generate one DDPM model's test indicator samples across GPUs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PlannedSample:
    sample: int
    total: int
    output_path: Path
    log_path: Path
    command: list[str]


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir) if args.output_dir else model_dir / args.output_subdir
    samples_dir = output_dir / "samples"
    logs_dir = output_dir / "logs"
    samples_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    _verify_model_dir(model_dir, checkpoint=args.checkpoint)
    gpus = _parse_gpu_list(args.gpus)
    planned = _plan_samples(
        args,
        model_dir=model_dir,
        output_dir=output_dir,
        samples_dir=samples_dir,
        logs_dir=logs_dir,
    )

    print(f"model_dir: {model_dir}")
    print(f"output_dir: {output_dir}")
    print(f"num_samples: {args.num_samples}")
    print(f"batch_size: {args.batch_size}")
    print(f"planned_samples: {len(planned)}")
    print(f"gpus: {','.join(gpus)}")

    if args.dry_run:
        for sample in planned:
            print(f"[dry-run] sample={sample.sample}: {' '.join(sample.command)}")
        return

    _run_parallel(planned, gpus)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", help="Exact output directory. Defaults to model-dir/output-subdir.")
    parser.add_argument("--output-subdir", default="generated_test_indicators")
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--state", choices=["model", "ema"], default="model")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _plan_samples(
    args: argparse.Namespace,
    *,
    model_dir: Path,
    output_dir: Path,
    samples_dir: Path,
    logs_dir: Path,
) -> list[PlannedSample]:
    planned: list[PlannedSample] = []
    for sample in range(1, args.num_samples + 1):
        output_path = samples_dir / f"sample_{sample:03d}.parquet"
        if output_path.exists() and not args.overwrite:
            print(f"[skip existing] sample={sample}: {output_path}")
            continue

        command = [
            sys.executable,
            "scripts/eval_ddpm/generate_ddpm_test_indicators.py",
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(output_dir),
            "--checkpoint",
            str(args.checkpoint),
            "--metadata-path",
            str(args.metadata_path),
            "--state",
            str(args.state),
            "--batch-size",
            str(args.batch_size),
            "--num-samples",
            str(args.num_samples),
            "--sample-start",
            str(sample),
            "--sample-end",
            str(sample),
            "--seed",
            str(args.seed),
            "--device",
            "cuda",
        ]
        if args.overwrite:
            command.append("--overwrite")

        planned.append(
            PlannedSample(
                sample=sample,
                total=args.num_samples,
                output_path=output_path,
                log_path=logs_dir / f"sample_{sample:03d}.log",
                command=command,
            )
        )
    return planned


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
        raise FileNotFoundError(f"Missing required DDPM artifact(s):\n{formatted}")
    if not any(model_dir.glob("train_ddpm*.yaml")) and not any(model_dir.glob("*.yaml")):
        raise FileNotFoundError(f"DDPM config not found in {model_dir}")


def _run_parallel(planned: list[PlannedSample], gpus: list[str]) -> None:
    pending = list(planned)
    running: dict[subprocess.Popen[bytes], tuple[PlannedSample, str, object]] = {}
    failures: list[tuple[PlannedSample, str, int]] = []

    try:
        while pending or running:
            while pending and len(running) < len(gpus):
                gpu = _first_free_gpu(gpus, running)
                sample = pending.pop(0)
                process, log_file = _start_one(sample, gpu)
                running[process] = (sample, gpu, log_file)

            for process, (sample, gpu, log_file) in list(running.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                log_file.close()
                del running[process]
                if return_code == 0:
                    print(f"[done gpu={gpu}] sample={sample.sample}/{sample.total}")
                else:
                    print(
                        f"[failed gpu={gpu} code={return_code}] "
                        f"sample={sample.sample}/{sample.total} log={sample.log_path}"
                    )
                    failures.append((sample, gpu, return_code))

            if running:
                time.sleep(5)
    finally:
        for process, (sample, gpu, log_file) in list(running.items()):
            if process.poll() is None:
                print(f"[stop gpu={gpu}] sample={sample.sample}/{sample.total}")
                process.terminate()
            log_file.close()

    if failures:
        print("failed samples:")
        for sample, gpu, return_code in failures:
            print(
                f"- sample={sample.sample}/{sample.total} "
                f"gpu={gpu} exit_code={return_code} log={sample.log_path}"
            )
        raise SystemExit(1)


def _start_one(sample: PlannedSample, gpu: str) -> tuple[subprocess.Popen[bytes], object]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_pythonpath("src", env.get("PYTHONPATH"))
    env["CUDA_VISIBLE_DEVICES"] = gpu
    sample.log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = sample.log_path.open("wb")
    print(
        f"[start gpu={gpu}] sample={sample.sample}/{sample.total} "
        f"log={sample.log_path}"
    )
    process = subprocess.Popen(
        sample.command,
        cwd=REPO_ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return process, log_file


def _first_free_gpu(
    gpus: list[str],
    running: dict[subprocess.Popen[bytes], tuple[PlannedSample, str, object]],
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
