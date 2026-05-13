# Transformer Experiments

## Current Base Config

Config: `configs/train/train_ddpm_transformer.yaml`

- Model: decoder transformer DDPM, `d_model=2048`, `n_layers=8`, `n_heads=16`, `ff=8192`, `dropout=0.1`, `gelu`
- Diffusion: `T=1000`, cosine schedule, Gaussian `eps/mse`, categorical `x0/vb_stochastic`
- Training: `batch_size=1024`, `accumulation=1`, `steps=2000`, `lr=1e-5`, `weight_decay=0.05`, `ema=0.9999`
- LR schedule: cosine decay, `warmup_steps=100`, `min_lr=1e-6`
- Logging: `validate_every=10`, `checkpoint_every=1000`, `save_best=false`

### Command

```bash
PYTHONPATH=src uv run python scripts/train_ddpm/train_transformer.py \
  --config configs/train/train_ddpm_transformer.yaml
```

## Experiment Log

### Run 1: 3000 steps, 300 warmup

- Command override: `--steps 3000 --warmup-steps 300`
- Result: saturated around `300` steps
- Loss: approximately `0.7`
- Note: first pilot suggests the current large transformer reaches its early plateau quickly under this schedule.

### Size Grid: depth and width

- Variables: `n_layers = 8,7,6,5,4,3`, `d_model = 2048,1024,512,256,128`
- Rule: `dim_feedforward = 4 * d_model`
- Output root: `outputs/transformer_experiments`
- Runner: `scripts/experiments/run_transformer_size_grid.py`
- Loss plot: `outputs/transformer_experiments/loss_by_model_size.png`
