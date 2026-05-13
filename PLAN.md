# Mixed-Type Partial VAE for KNHANES

## Summary

- Implement a PyTorch Partial VAE over `questionnaire + dietary + disease_indicator`.
- Treat all selected datasets as one feature universe inside the model.
- Use numerical MSE and feature-wise categorical cross entropy reconstruction losses.

## Design

- Encoder numerical token: `value_i * e_value_i + mask_i * e_bias_i`.
- Encoder categorical token: `feature_embedding_i + class_embedding_i[value]`.
- Missing or unobserved tokens are zeroed before summing.
- Encoder maps the summed observed token vector to `mu, logvar`.
- Decoder maps latent samples to numerical means and categorical logits.

## Artificial Missingness

- `original_mask` is the real valid-value mask from preprocessing.
- `encoder_mask = original_mask * artificial_keep`.
- Real missing values are always excluded from reconstruction loss.
- `train.reconstruction_mask` controls artificial missing loss behavior:
  - `encoder_observed`: reference EDDI default.
  - `original_observed`: denoising/imputation-style objective.

## Verification

- Unit tests cover numerical zero identity, missing-token masking, categorical range checks, and reconstruction-mask behavior.
- Smoke training should write `metrics.csv`, `schema.json`, `checkpoint_latest.pt`, and `checkpoint_best.pt`.
