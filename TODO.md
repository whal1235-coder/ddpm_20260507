# TODO

- Partial VAE artificial missingness policy: current training uses a fixed entry-wise `artificial_missing_probability`. EDDI/PNP reference samples per-entry dropout probabilities up to `p`. Decide whether to match the reference exactly or keep the current simpler policy as an intentional variant.
- Partial VAE mixed-type loss balance: current objective sums numerical MSE and categorical cross entropy without feature-type weighting or likelihood calibration. Review whether numerical/categorical scales should be normalized or explicitly weighted for KNHANES disease-indicator generation.
