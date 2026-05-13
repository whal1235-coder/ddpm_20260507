# Preprocessing

This module converts one KNHANES variable group into clean, analysis-ready
tabular data.

Typical responsibilities:

- Receive a variable group name, variable list, metadata, and loaded raw data.
- Apply metadata-driven cleaning rules, including missing-value codes and
  variable type handling.
- Exclude unsupported year-variable combinations when configured.
- Merge yearly data into one group-specific preprocessed output.

In short:

```text
variable group + metadata + raw KNHANES files -> group preprocessed table
```

The package code does not read YAML directly. The project script reads the YAML
config and calls this module once per variable group.

Run from the project root:

```powershell
$env:PYTHONPATH = "src"
python scripts/preprocess/preprocess.py --config configs/preprocess/all_plain.yaml
```

The config schema is:

```yaml
datasets:
  years:
    - 2013
  data_path_template: datasets/raw/hn{year_short}_all.sas7bdat
  metadata_path: datasets/raw/metadata.csv
  skip_years_path: datasets/raw/skip_years.csv

variables:
  variable_groups:
    - questionnaire
    - dietary
    - blood_test
    - urine_test
  variables_path_template: datasets/raw/{variable}_variables.txt
  roles:
    source:
      - questionnaire
      - dietary
    target:
      - blood_test
      - urine_test

output:
  output_dir: datasets/gaussian_quantile_transformed/_intermediate/default
  processed_dir: datasets/gaussian_quantile_transformed/default
  keep_intermediate: false

split:
  seed: 42
  train_ratio: 0.9
  validation_ratio: 0.05
  test_ratio: 0.05

transform:
  numerical: gaussian_quantile

sas_encoding: cp949
```

`year_short` formats years as two digits, so `2013` becomes `13`.
`variable_groups` are expanded through `variables_path_template`, so
`blood_test` becomes `datasets/raw/blood_test_variables.txt`.

Only metadata types `numerical` and `categorical` are included. Other types are
ignored by the preprocessing output.

Categorical variables are mapped from metadata `classes` to `0..n_class-1`.
Missing, flagged, or skipped categorical values are encoded as `-1`. If an
observed categorical value is outside both metadata `classes` and `flags`,
preprocessing raises an error instead of silently treating it as missing.

Numerical variables keep their raw numeric values. Missing, flagged, skipped, or
nonnumeric values are imputed as `0.0`.

Each variable group also writes a valid-value mask parquet. The mask uses the
same row and column layout as the preprocessed value parquet, with `1` for valid
values and `0` for missing, flagged, skipped, or invalid values.

When `keep_intermediate` is `true`, the group-level preprocessing outputs are:

```text
datasets/gaussian_quantile_transformed/_intermediate/default/questionnaire_preprocessed.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/questionnaire_valid_value_mask.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/dietary_preprocessed.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/dietary_valid_value_mask.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/blood_test_preprocessed.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/blood_test_valid_value_mask.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/urine_test_preprocessed.parquet
datasets/gaussian_quantile_transformed/_intermediate/default/urine_test_valid_value_mask.parquet
```

The same script then prepares model-facing train/validation files under
`datasets/gaussian_quantile_transformed/default/`, gathered into `source` and `target` datasets. Each role
is split into numerical values, categorical values, numerical masks, and
categorical masks for both train and validation splits. By default, intermediate
`datasets/gaussian_quantile_transformed/_intermediate/default/` files are removed after the final files are created.
