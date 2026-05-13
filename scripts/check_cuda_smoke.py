"""Small CUDA smoke test for checking whether a GPU runs and releases work."""

from __future__ import annotations

import argparse
import time

import torch


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")

    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(device)}")
    print(f"visible_cuda_devices: {torch.cuda.device_count()}")
    print(f"matrix_size: {args.matrix_size}")
    print(f"iterations: {args.iterations}")

    torch.manual_seed(args.seed)
    x = torch.randn(args.matrix_size, args.matrix_size, device=device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for index in range(args.iterations):
        x = x @ x.T
        x = x / x.norm().clamp_min(1.0)
        if args.log_every and (index + 1) % args.log_every == 0:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            allocated_mib = torch.cuda.memory_allocated(device) / 1024**2
            print(
                f"iter={index + 1}/{args.iterations} "
                f"elapsed={elapsed:.2f}s allocated={allocated_mib:.1f}MiB",
                flush=True,
            )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"ok elapsed={elapsed:.2f}s peak_allocated={peak_mib:.1f}MiB")

    del x
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print(
        "after_empty_cache "
        f"allocated={torch.cuda.memory_allocated(device) / 1024**2:.1f}MiB "
        f"reserved={torch.cuda.memory_reserved(device) / 1024**2:.1f}MiB"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-size", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    main()
