# Research Record

## 2026-05-08

### CatBoost joint indicator baseline

Status: failed baseline.

Output directories:

- `outputs/indicator_prediction/catboost_disease_joint_split`
- `outputs/indicator_prediction/catboost_disease_joint_split_10000`

Notes:

- Goal:
  - Use questionnaire and dietary variables as input.
  - Predict the disease-rule indicators jointly per disease.
  - Apply the same clinical threshold rules to the predicted indicators.
  - Compare this `source -> indicators -> disease` baseline against DDPM-generated indicators.
- Disease-wise target groups:
  - `diabetes`: `HE_glu`, `HE_HbA1c`
  - `hypertension`: `HE_sbp`, `HE_dbp`
  - `dyslipidemia`: `HE_chol`, `HE_TG`, `HE_HDL_st2`
  - `liver_disease`: `HE_ast`, `HE_alt`
  - `hepatitis_b`: `HE_hepaB`
  - `hepatitis_c`: `HE_hepaC`
  - `kidney_disease`: `HE_crea`, `HE_Upro`
  - `anemia`: `HE_HB`
- Implementation:
  - Numerical indicators were trained with CatBoost multi-target regression (`MultiRMSE`) when a disease needed more than one numerical indicator.
  - Categorical indicators were trained with CatBoost classifiers using balanced class weights.
  - No Gaussian quantile transform was used for the CatBoost targets in this joint-indicator experiment.
- Main failure mode:
  - Numerical indicator regression learned conditional mean-like predictions.
  - The predicted distributions were too narrow and did not reproduce high-risk threshold-crossing tails.
  - This is especially problematic because disease labels are threshold rules, not smooth regression metrics.
- Hypertension failure:
  - Rule: `HE_sbp >= 140 OR HE_dbp >= 90`.
  - In the test set, the true data had 521 hypertension-positive rows among 3967 rows with observed SBP/DBP.
  - The 2000-iteration joint model in `outputs/indicator_prediction/catboost_disease_joint_split` predicted zero hypertension-positive rows.
  - The 10000-iteration run in `outputs/indicator_prediction/catboost_disease_joint_split_10000` stopped at best iteration 2706 by early stopping.
  - Increasing iterations from 2000 to 10000 only slightly improved validation `MultiRMSE`:
    - 2000-run validation `MultiRMSE`: about `16.3478`
    - 10000-run validation `MultiRMSE`: about `16.3298`
  - However, disease-rule performance remained essentially failed:
    - validation predicted hypertension-positive rows: `0`
    - test predicted hypertension-positive rows: `1`
    - test sensitivity: about `0.0019`
    - test balanced accuracy: about `0.5010`
  - The predicted blood-pressure range was still mostly below the rule thresholds:
    - test predicted `HE_sbp` max: about `140.91`
    - test predicted `HE_dbp` max: about `88.61`
- Interpretation:
  - More boosting iterations are not enough to solve the problem.
  - The issue is not only underfitting by iteration count.
  - The key issue is that point regression with RMSE/MultiRMSE is misaligned with threshold-based disease evaluation.
  - For threshold disease labels, this baseline needs either threshold-exceedance classifiers, quantile/probabilistic prediction, weighted/asymmetric losses, or direct disease classifiers.
- Decision:
  - CatBoost joint indicator prediction should be treated as an unsuccessful experiment.
  - It should not be used as the fixed main baseline for comparison against DDPM.

### CatBoost direct disease classification baseline

Status: useful baseline.

Output directory:

- `outputs/disease_prediction/catboost_direct_balanced_split_hepatitis_10000`

Notes:

- Evaluation uses AUROC, AUPRC, accuracy, balanced accuracy, precision, sensitivity, specificity, and confusion matrix at fixed threshold `0.5`.
- The direct classifiers are clearly stronger than the joint-indicator regression baseline for threshold diseases.
- This direct disease-classification setup is an appropriate baseline for comparison against DDPM disease-generation/evaluation.
- Main caveat:
  - `auto_class_weights=Balanced` improves sensitivity but produces many false positives, especially for rare hepatitis B/C labels.
  - Accuracy is not a useful primary metric under rare prevalence; prefer AUROC, AUPRC, balanced accuracy, and sensitivity/specificity tradeoff.
- Naming caveat:
  - The current `best_valid_accuracy` columns are per-split best-accuracy thresholds, not a threshold selected on validation and then applied to test.
  - Treat those columns as diagnostic only, not as the main model comparison metric.

Source-variable analysis:

- Important source variables are listed in `configs/important_disease_source_variables.csv`.
- Model probability plots:
  - Script: `scripts/plot/plot_disease_probability_by_source_variables.py`
  - Output: `outputs/disease_prediction/source_probability_plots`
  - For each disease, the top two predefined source variables are plotted side by side against predicted disease probability.
  - Plots show grouped mean and variance only, not raw scatter.
- Dataset disease-rate plots:
  - Script: `scripts/plot/plot_dataset_disease_rate_by_source_variables.py`
  - Output: `outputs/data_analyse/disease_rate_by_source_variables`
  - For each disease, the same predefined source variables are plotted against observed disease rate in the dataset.
  - This is useful as a baseline sanity check: the model-probability trend should be compared with the empirical dataset trend.
- Interpretation note:
  - `LW_wh_a` has low usable support for hepatitis B/C, so those panels should be treated cautiously.

### MLP DDPM disease-generation setup

Status: active experiment.

Key data split decision:

- Disease DDPM preprocessing now uses `train/validation/test = 0.9/0.05/0.05`.
- Test split is reserved for final evaluation and plots.
- Validation split is used for checkpoint selection only.

Preprocessing structure:

- Source preprocessing was consolidated because all disease targets share the same source variables.
- Shared source directory:
  - `datasets/gaussian_quantile_transformed/disease_source`
  - Config: `configs/preprocess/all_gaussian_quantile.yaml`
- Disease target directories are target-only:
  - `datasets/gaussian_quantile_transformed/disease_diabetes`
  - `datasets/gaussian_quantile_transformed/disease_hypertension`
  - `datasets/gaussian_quantile_transformed/disease_dyslipidemia`
  - `datasets/gaussian_quantile_transformed/disease_liver_disease`
  - `datasets/gaussian_quantile_transformed/disease_hepatitis_b`
  - `datasets/gaussian_quantile_transformed/disease_hepatitis_c`
  - `datasets/gaussian_quantile_transformed/disease_kidney_disease`
  - `datasets/gaussian_quantile_transformed/disease_anemia`
- Wrapper scripts:
  - `scripts/preprocess/preprocess_mlp_disease_data.sh`
  - `scripts/preprocess/preprocess_disease_ddpm.sh`
  - `scripts/train_ddpm/make_disease_ddpm_train_configs.sh`

Training setup:

- Parallel training script:
  - `scripts/train_ddpm/train_disease_ddpm_parallel.sh`
- Default output directory:
  - `outputs/mlp_ddpm_disease_parallel`
- One disease model is trained per GPU.
- `validate_every` was changed from `1000` to `100` for MLP/Transformer configs, including disease configs, so best checkpoints can be selected at 100-step resolution.
- `checkpoint_every` remains `1000`; this affects latest checkpoint saving, not best checkpoint selection.
- Signal handling was added to the parallel training script so new runs stop child training processes when the main script receives `SIGINT` or `SIGTERM`.

Best checkpoints from the completed first disease MLP run:

- `diabetes`: step `1000`
- `hypertension`: step `6000`
- `dyslipidemia`: step `1000`
- `liver_disease`: step `1000`
- `hepatitis_b`: step `1000`
- `hepatitis_c`: step `9000`
- `kidney_disease`: step `6000`
- `anemia`: step `6000`

### DDPM disease evaluation

Status: preliminary baseline evaluation completed.

Evaluation script:

- `scripts/eval_ddpm/evaluate_disease_ddpm.py`

Important implementation notes:

- DDPM does not directly output `predict_proba` like CatBoost.
- For a given source row, DDPM repeatedly samples target indicators and applies the disease rule to each generated target sample.
- Disease probability is estimated as:
  - `disease_probability = positive_generated_samples / num_samples`
- `num_samples=32` was used for the current evaluation.
- Hard disease prediction uses threshold `0.5` by default.
- The script supports `--split valid|test`; final comparison should use `--split test`.

Validation evaluation output:

- `outputs/mlp_ddpm_disease_parallel/eval_num_samples_32_parallel/summary.csv`
- `outputs/mlp_ddpm_disease_parallel/eval_num_samples_32_parallel/target_metrics.csv`

Test evaluation output:

- `outputs/mlp_ddpm_disease_parallel/eval_test_num_samples_32_parallel/summary.csv`
- `outputs/mlp_ddpm_disease_parallel/eval_test_num_samples_32_parallel/target_metrics.csv`
- Disease-wise prediction files:
  - `outputs/mlp_ddpm_disease_parallel/eval_test_num_samples_32_parallel/parts/*/*/predictions.csv`

Preliminary validation interpretation versus CatBoost direct classifier:

- DDPM has meaningful ranking signal for several diseases, but is weaker than CatBoost overall.
- Validation AUROC was relatively close to CatBoost for some diseases:
  - `diabetes`: CatBoost about `0.814`, DDPM about `0.794`
  - `kidney_disease`: CatBoost about `0.850`, DDPM about `0.804`
  - `liver_disease`: CatBoost about `0.750`, DDPM about `0.717`
- Main DDPM failure mode at threshold `0.5`:
  - DDPM predicted-positive rates are too low for many threshold/rare diseases.
  - Sensitivity is therefore much worse than CatBoost even when AUROC shows some signal.
- Examples from validation with `num_samples=32`:
  - `hypertension`: true positive rate about `0.143`, DDPM predicted-positive rate about `0.009`
  - `kidney_disease`: true positive rate about `0.030`, DDPM predicted-positive rate about `0.002`
  - `hepatitis_b` and `hepatitis_c`: DDPM predicted no positives at threshold `0.5`
- Interpretation:
  - DDPM may learn conditional ranking/trend information, but generated disease probabilities need calibration or a different threshold strategy before hard classification metrics are meaningful.
  - Test split, not validation split, should be used for final DDPM-vs-CatBoost comparison.

### Source-variable plots after DDPM evaluation

Important source variable config:

- `configs/important_disease_source_variables.csv`
- The file now includes a `description` column.
- Plot scripts show descriptions in figure panel titles as `description (variable)`.
- A Korean font was added for plot rendering:
  - `assets/fonts/NanumGothic-Regular.ttf`

Dataset observed-rate plots:

- Script:
  - `scripts/plot/plot_dataset_disease_rate_by_source_variables.py`
- Output:
  - `outputs/data_analyse/disease_rate_by_source_variables`
- Split currently used:
  - `all`
- Purpose:
  - Show empirical disease-rate trend by important source variables.
  - This is the reference shape for comparing model probability trends.

CatBoost probability plots:

- Script:
  - `scripts/plot/plot_disease_probability_by_source_variables.py`
- Output:
  - `outputs/disease_prediction/source_probability_plots`
- Split currently used:
  - `test`
- Purpose:
  - Show CatBoost predicted disease probability by the same important source variables.

DDPM probability plots:

- Script:
  - `scripts/plot/plot_ddpm_disease_probability_by_source_variables.py`
- Output:
  - `outputs/mlp_ddpm_disease_parallel/eval_test_num_samples_32_parallel/source_probability_plots`
- Split currently used:
  - `test`
- Purpose:
  - Show DDPM estimated disease probability by the same important source variables.
  - This plot should be visually compared against the dataset observed-rate plots and CatBoost probability plots.

Plot conventions:

- Each disease gets one figure.
- The top two configured source variables are shown side by side.
- Raw scatter is not shown.
- Numerical variables:
  - x-axis is binned by quantiles.
  - points show bin mean.
  - error bars and shading show bin variance.
- Categorical variables:
  - bars show category mean.
  - error bars show category variance.

Source-correlation screening:

- Data-driven source/disease correlations were computed from the dataset itself.
- Outputs:
  - `outputs/data_analyse/source_disease_correlations/all_source_disease_correlations.csv`
  - `outputs/data_analyse/source_disease_correlations/top10_by_abs_spearman.csv`
  - `outputs/data_analyse/source_disease_correlations/top10_by_abs_spearman_min_n1000.csv`
  - `outputs/data_analyse/source_disease_correlations/important_disease_source_variables_by_data_corr_min_n1000.csv`
- The unrestricted top list can be unstable because low-support variables, sometimes around `n=30`, can dominate absolute correlation.
- The `min_n1000` version is a safer candidate list for selecting robust source variables.

### Cleanup decisions

Removed old `he_hb_he_hct` experiment artifacts:

- Dedicated configs and wrapper scripts were deleted.
- Dedicated analysis/debug scripts were deleted.
- Dedicated processed datasets were deleted.
- Dedicated `outputs/analysis/*he_hb_he_hct*`, `*HE_HB*`, and `*HE_HCT*` files were deleted.

Caveat:

- `HE_HB` remains in disease-label code because it is required for anemia.
- `HE_HB` references in anemia/evaluation scripts are not part of the deleted `he_hb_he_hct` experiment.

### Transformer DDPM redesign notes

Status: implemented; active experiment.

Tokenization decisions:

- Remove `role_embedding`, `kind_embedding`, and `mask_embedding`.
- Numerical feature tokenization uses explicit feature-wise parameters:
  - `token_i = value_i * value_embedding_i + valid_mask_i * identifier_embedding_i`
  - This is equivalent to a feature-wise `Linear(1, d_model, bias=True)` followed by mask gating when missing numerical values are encoded as `0.0`.
- Categorical missing values are treated as an additional tokenizer-only class for both source and target categorical features.

Attention architecture decisions:

- Token order was changed to:
  - `source_num | source_cat | target_num | target_cat`
- Source tokens produce key/value tensors once, then all target layers reuse the same source key/value tensors.
- Q/K/V projections use bias, but projected Q/K/V tensors are multiplied by the corresponding valid-value mask so missing tokens do not retain projection-bias signal.
- Target self-attention and source cross-attention apply key masks by setting missing-token attention logits to `-inf` before softmax.
- Rows with no valid source tokens receive a zero cross-attention update instead of NaNs.
- Target tokens produce fresh query/key/value tensors at every layer.
- Each target layer uses a decoder-block structure:
  - target self-attention with residual connection.
  - source cross-attention with residual connection.
  - feed-forward block with residual connection.
- Use `LayerNorm` for the first implementation. `BatchNorm` remains a possible later ablation, but `LayerNorm` is the safer transformer default.

Review item:

- Start with separate output `Linear` heads per target feature.
- Later compare this against shared numerical/categorical output heads to check whether feature-specific heads improve disease-generation quality.

Joint disease-indicator setup:

- Transformer is now trained as one joint model rather than one disease-specific model per disease.
- Target variable file:
  - `datasets/raw/disease_indicator_variables.txt`
- Preprocessing config:
  - `configs/preprocess/all_gaussian_quantile.yaml`
- Experiment config:
  - `configs/train/train_ddpm_transformer.yaml`
- Target indicators:
  - `HE_glu`, `HE_HbA1c`, `HE_sbp`, `HE_dbp`, `HE_chol`, `HE_TG`, `HE_HDL_st2`, `HE_ast`, `HE_alt`, `HE_hepaB`, `HE_hepaC`, `HE_crea`, `HE_Upro`, `HE_HB`
- Current base training config:
  - `d_model=2048`, `n_layers=8`, `n_heads=16`, `dim_feedforward=8192`
  - `batch_size=1024`, `steps=2000`, `learning_rate=1e-5`
  - cosine LR decay with `warmup_steps=100` and `min_learning_rate=1e-6`
  - `mixed_precision=true`, `ema_rate=0.9999`, `weight_decay=0.05`

Transformer size-grid experiment:

- Runner:
  - `scripts/experiments/run_transformer_size_grid.py`
- Output root:
  - `outputs/transformer_experiments`
- Manipulated variables:
  - `n_layers = 8, 7, 6, 5, 4, 3`
  - `d_model = 2048, 1024, 512, 256, 128`
  - `dim_feedforward = 4 * d_model`
- Each run directory follows:
  - `outputs/transformer_experiments/n_layer{n_layers}_d_model{d_model}`
- Each run stores its copied config, `checkpoint_best.pt`, `checkpoint_latest.pt`, and `metrics.csv`.
- Loss summary/plot script:
  - `scripts/experiments/plot_transformer_size_grid_loss.py`
- Outputs:
  - `outputs/transformer_experiments/loss_by_model_size.csv`
  - `outputs/transformer_experiments/loss_by_model_size.png`

Metric note:

- For disease-level evaluation, AUPRC should be interpreted relative to the actual positive rate.
- Record `positive_rate`, `auprc`, and `auprc_lift = auprc / positive_rate` together, especially for rare disease labels.
