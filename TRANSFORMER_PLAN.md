# Transformer DDPM Decoder Redesign Plan

## Summary
- Replace the existing `model.type: transformer` implementation with the agreed decoder-style architecture.
- Keep YAML/config interfaces compatible: existing transformer configs still use `d_model`, `n_heads`, `n_layers`, `dim_feedforward`, `dropout`, and `activation`.
- Do not change DDPM target dimensions, preprocessing arrays, or disease evaluation scripts.

## Key Implementation Changes
- Tokenization:
  - Change token grouping to `source_num | source_cat` and `target_num | target_cat`.
  - Remove `role_embedding`, `kind_embedding`, and `mask_embedding`.
  - Numerical token per feature: `value * value_embedding_i + valid_mask * identifier_embedding_i`.
  - Categorical token per feature: embedding lookup with an added missing class index `K`; apply this to both source and target tokenizer inputs.
  - Missing class is tokenizer-only; target categorical output logits remain original `K` classes to match diffusion.

- Decoder transformer:
  - Add target timestep embedding only to target tokens.
  - Build source K/V once per forward pass and reuse them in every decoder layer.
  - Each target decoder layer runs: pre-LayerNorm target self-attention, source cross-attention if source exists, then FFN, each with residual connection.
  - Q/K/V projections use bias, then projected tensors are multiplied by valid masks.
  - Apply `-inf` key masking in target self-attention and source cross-attention so missing key tokens receive zero attention probability.
  - If a row has no valid source tokens, cross-attention returns a zero update for that row instead of producing NaNs.
  - If no source condition exists, run self-attention + FFN only.

- Output heads:
  - Replace shared target heads with separate `Linear` heads per target feature.
  - Numerical targets: one `Linear(d_model, 1)` per numerical target.
  - Categorical targets: one `Linear(d_model, K)` per categorical target, excluding the tokenizer missing class.
  - Record later comparison against shared heads as an experiment note.

## Interfaces And Compatibility
- Keep `TransformerDenoiser` constructor and `model.type: transformer` config behavior stable.
- Internal tokenizer return shape can change to split source/target tokens plus masks, because it is only used by the transformer denoiser path.
- Existing transformer checkpoints will not be compatible after this architecture change.
- MLP DDPM, CatBoost scripts, preprocessing outputs, and DDPM evaluation output format should remain unchanged.

## Test Plan
- Run `uv sync`.
- Run a small CPU forward smoke test with mixed numerical/categorical source and target, missing source masks, and assert output shape equals `target_dim` and contains no NaNs.
- Smoke-test source-absent mode with a target-only transformer config.
- Run short training checks:
  - `PYTHONPATH=src uv run python scripts/train_ddpm/train_transformer.py --config configs/train/train_ddpm_transformer.yaml --steps 1 --batch-size 8 --device cpu --num-timesteps 10 --output-dir outputs/smoke_transformer_decoder`
  - `PYTHONPATH=src uv run python scripts/train_ddpm/train_transformer.py --config configs/train/train_ddpm_transformer.yaml --steps 1 --batch-size 8 --device cpu --num-timesteps 10 --output-dir outputs/smoke_transformer_decoder_joint`
- If CPU smoke is too slow, fall back to direct model-forward tests only and report that training smoke was skipped.

## Assumptions
- Timestep embedding should condition target denoising only; source K/V stays pure source condition.
- Target self-attention masks missing keys, while target loss masking remains handled by the existing diffusion loss.
- Categorical missing class is used for token embeddings, not as a generated output class.
- First implementation uses `LayerNorm`; `BatchNorm` remains a later ablation.
