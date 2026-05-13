"""Run transformer size experiments from a base YAML config."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_N_LAYERS = [8, 7, 6, 5, 4, 3]
DEFAULT_D_MODELS = [2048, 1024, 512, 256, 128]


@dataclass(frozen=True)
class PlannedRun:
    index: int
    total: int
    name: str
    n_layers: int
    d_model: int
    config_path: Path
    command: list[str]


def main() -> None:
    args = _parse_args()
    base_config_path = Path(args.base_config)
    output_root = Path(args.output_root)
    generated_config_dir = output_root / "_generated_configs"

    base_config = _load_yaml(base_config_path)
    output_root.mkdir(parents=True, exist_ok=True)
    generated_config_dir.mkdir(parents=True, exist_ok=True)

    n_layers_values = _parse_int_list(args.n_layers)
    d_model_values = _parse_int_list(args.d_models)

    runs = [
        (n_layers, d_model)
        for n_layers in n_layers_values
        for d_model in d_model_values
    ]

    print(f"base_config: {base_config_path}")
    print(f"output_root: {output_root}")
    print(f"num_runs: {len(runs)}")
    gpus = _parse_gpu_list(args.gpus)
    print(f"gpus: {','.join(gpus)}")
    print(f"parallel: {args.parallel}")

    planned_runs: list[PlannedRun] = []
    for run_index, (n_layers, d_model) in enumerate(runs, start=1):
        run_name = f"n_layer{n_layers}_d_model{d_model}"
        run_dir = output_root / run_name
        generated_config_path = generated_config_dir / f"{run_name}.yaml"

        config = deepcopy(base_config)
        config["output_dir"] = str(run_dir)
        config.setdefault("model", {})
        config["model"]["type"] = "transformer"
        config["model"]["n_layers"] = int(n_layers)
        config["model"]["d_model"] = int(d_model)
        config["model"]["dim_feedforward"] = int(4 * d_model)
        config.setdefault("logging", {})
        config["logging"]["save_best"] = True

        if run_dir.exists() and not args.overwrite:
            existing_checkpoints = list(run_dir.glob("checkpoint_*.pt"))
            if existing_checkpoints:
                print(f"[{run_index}/{len(runs)}] skip existing: {run_dir}")
                continue

        if args.overwrite and run_dir.exists():
            shutil.rmtree(run_dir)

        _write_yaml(generated_config_path, config)

        command = [
            sys.executable,
            "scripts/train_ddpm/train_transformer.py",
            "--config",
            str(generated_config_path),
        ]
        if args.extra_args:
            command.extend(args.extra_args)

        planned_runs.append(
            PlannedRun(
                index=run_index,
                total=len(runs),
                name=run_name,
                n_layers=n_layers,
                d_model=d_model,
                config_path=generated_config_path,
                command=command,
            )
        )

        print(
            f"[{run_index}/{len(runs)}] planned {run_name}: "
            f"layers={n_layers}, d_model={d_model}, ff={4 * d_model}"
        )
        print(" ".join(command))

    if args.dry_run:
        return

    if args.parallel:
        _run_parallel(planned_runs, gpus)
    else:
        _run_sequential(planned_runs, gpus[0])


def _run_sequential(planned_runs: list[PlannedRun], gpu: str) -> None:
    failures: list[tuple[PlannedRun, int]] = []
    for planned_run in planned_runs:
        return_code = _run_one(planned_run, gpu)
        if return_code != 0:
            failures.append((planned_run, return_code))
            break
    _raise_if_failures(failures)


def _run_parallel(planned_runs: list[PlannedRun], gpus: list[str]) -> None:
    pending = list(planned_runs)
    running: dict[subprocess.Popen[bytes], tuple[PlannedRun, str]] = {}
    failures: list[tuple[PlannedRun, int]] = []

    while pending or running:
        while pending and len(running) < len(gpus):
            gpu = _first_free_gpu(gpus, running)
            planned_run = pending.pop(0)
            process = _start_one(planned_run, gpu)
            running[process] = (planned_run, gpu)

        for process, (planned_run, gpu) in list(running.items()):
            return_code = process.poll()
            if return_code is None:
                continue
            del running[process]
            if return_code == 0:
                print(f"[done gpu={gpu}] {planned_run.name}")
            else:
                print(f"[failed gpu={gpu} code={return_code}] {planned_run.name}")
                failures.append((planned_run, return_code))

        if running:
            try:
                next(iter(running)).wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    _raise_if_failures(failures)


def _run_one(planned_run: PlannedRun, gpu: str) -> int:
    process = _start_one(planned_run, gpu)
    return process.wait()


def _start_one(planned_run: PlannedRun, gpu: str) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["PYTHONPATH"] = _prepend_pythonpath("src", env.get("PYTHONPATH"))
    env["CUDA_VISIBLE_DEVICES"] = gpu
    print(
        f"[start {planned_run.index}/{planned_run.total} gpu={gpu}] "
        f"{planned_run.name}: layers={planned_run.n_layers}, "
        f"d_model={planned_run.d_model}, ff={4 * planned_run.d_model}"
    )
    return subprocess.Popen(planned_run.command, cwd=REPO_ROOT, env=env)


def _first_free_gpu(
    gpus: list[str],
    running: dict[subprocess.Popen[bytes], tuple[PlannedRun, str]],
) -> str:
    busy_gpus = {gpu for _, gpu in running.values()}
    for gpu in gpus:
        if gpu not in busy_gpus:
            return gpu
    raise RuntimeError("No free GPU available.")


def _raise_if_failures(failures: list[tuple[PlannedRun, int]]) -> None:
    if not failures:
        return
    print("failed runs:")
    for planned_run, return_code in failures:
        print(f"- {planned_run.name}: exit code {return_code}")
    raise SystemExit(1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-config",
        default="configs/train/train_ddpm_transformer.yaml",
        help="Base transformer experiment YAML.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs/transformer_experiments",
        help="Root directory for size grid outputs.",
    )
    parser.add_argument(
        "--n-layers",
        default=",".join(str(value) for value in DEFAULT_N_LAYERS),
        help="Comma-separated n_layers values.",
    )
    parser.add_argument(
        "--d-models",
        default=",".join(str(value) for value in DEFAULT_D_MODELS),
        help="Comma-separated d_model values.",
    )
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU ids.")
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run one experiment per listed GPU in parallel.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing run directory before training.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned runs and write generated configs without training.",
    )
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra args passed to scripts/train_ddpm/train_transformer.py after '--'.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return config


def _write_yaml(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def _parse_int_list(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise ValueError("Expected at least one integer value.")
    return parsed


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
