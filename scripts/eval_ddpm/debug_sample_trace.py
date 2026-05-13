"""Trace numerical DDPM sampling magnitudes for debugging."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scripts.train_ddpm.train_mlp import _build_model_stack


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--state", choices=("ema", "model"), default="ema")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_checkpoint_state(Path(args.checkpoint), args.state)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    with Path(config["data"]["info_path"]).open("r", encoding="utf-8") as file:
        info = json.load(file)

    _, diffusion = _build_model_stack(config, info)
    state_key = "ema_model_state_dict" if args.state == "ema" else "model_state_dict"
    diffusion.denoise_fn.load_state_dict(checkpoint[state_key])

    device = torch.device(
        "cpu" if args.device.startswith("cuda") and not torch.cuda.is_available() else args.device
    )
    diffusion.to(device).eval()
    batch_size = int(args.batch_size)
    num = torch.randn((batch_size, diffusion.target_n_num_features), device=device)
    log_cat = diffusion._empty_cat(batch_size, device)
    watch = {999, 990, 950, 900, 800, 700, 500, 300, 100, 50, 10, 1, 0}

    with torch.no_grad():
        for step in reversed(range(diffusion.num_timesteps)):
            timesteps = torch.full(
                (batch_size,),
                step,
                device=device,
                dtype=torch.long,
            )
            model_input = torch.cat([num, log_cat], dim=1)
            model_out = diffusion._call_denoise_fn(
                model_input,
                timesteps,
                condition=None,
                model_kwargs=None,
            )
            model_out_num = model_out[:, : diffusion.target_n_num_features]
            out = diffusion.gaussian_p_mean_variance(model_out_num, num, timesteps)
            if step in watch:
                print(
                    f"t={step} "
                    f"x_abs_max={float(num.abs().max()):.6f} "
                    f"x_std={float(num.std()):.6f} "
                    f"eps_abs_mean={float(model_out_num.abs().mean()):.6f} "
                    f"pred_x0_abs_max={float(out['pred_xstart'].abs().max()):.6f} "
                    f"mean_abs_max={float(out['mean'].abs().max()):.6f}"
                )
            num = diffusion.gaussian_p_sample(model_out_num, num, timesteps)

    print(
        "final "
        f"x0_min={float(num[:, 0].min()):.6f} "
        f"x0_max={float(num[:, 0].max()):.6f} "
        f"x1_min={float(num[:, 1].min()):.6f} "
        f"x1_max={float(num[:, 1].max()):.6f}"
    )


def validate_checkpoint_state(checkpoint_path: Path, state: str) -> None:
    checkpoint_name = checkpoint_path.name
    expected_by_checkpoint = {
        "checkpoint_best.pt": "model",
        "checkpoint_latest.pt": "ema",
    }
    expected = expected_by_checkpoint.get(checkpoint_name)
    if expected is None:
        return
    if state != expected:
        raise ValueError(
            f"{checkpoint_name} must be evaluated with --state {expected}, "
            f"got --state {state}."
        )


if __name__ == "__main__":
    main()
