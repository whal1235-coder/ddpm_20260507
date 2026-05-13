# Data

This module prepares preprocessed tabular data for DDPM model training and
evaluation.

Typical responsibilities:

- Load outputs produced by the preprocessing pipeline.
- Create reproducible train and validation splits.
- Keep valid-value masks aligned with each split.
- Fit Gaussian quantile transforms on training valid numerical values.
- Apply numerical transforms to train and validation, then keep missing
  numerical values imputed as `0.0`.
- Gather variable groups into source and target datasets.
- Save dataset artifacts used by training, validation, sampling, or evaluation.

In short:

```text
clean tabular data -> model-ready dataset
```

Default outputs are written to `datasets/gaussian_quantile_transformed/default/`:

```text
source_num_train.npy
source_cat_train.npy
source_num_mask_train.npy
source_cat_mask_train.npy
source_num_valid.npy
source_cat_valid.npy
source_num_mask_valid.npy
source_cat_mask_valid.npy
target_num_train.npy
target_cat_train.npy
target_num_mask_train.npy
target_cat_mask_train.npy
target_num_valid.npy
target_cat_valid.npy
target_num_mask_valid.npy
target_cat_mask_valid.npy
source_gaussian_quantile_transformers.joblib
target_gaussian_quantile_transformers.joblib
info.json
```

For each role, numerical and categorical features are saved separately. The
categorical arrays contain integer class ids, not one-hot vectors. Missing
categorical values are class `0`, observed values are `1..n_class`, and missing
numerical values remain `0.0`. The matching mask arrays use `1` for valid
values and `0` for missing values.

Numerical columns are fit with a Gaussian quantile transformer using training
rows where the corresponding valid-value mask is `1`.

The `.joblib` files store the fitted per-column Gaussian quantile transformers
needed to inverse-transform numerical columns back toward their original scale.

`info.json` stores the final source/target schema, including numerical feature
names, categorical feature names, and observed categorical cardinalities as
`category_sizes`. `category_sizes` excludes categorical missing class `0`.

The default role mapping is configured in `configs/preprocess/all_plain.yaml`:

```yaml
variables:
  roles:
    source:
      - questionnaire
      - dietary
    target:
      - blood_test
      - urine_test
```
