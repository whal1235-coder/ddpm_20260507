from __future__ import annotations

import unittest

import pandas as pd
import torch
import torch.nn as nn

from ddpm_knhanes.diffusion import ConditionalGaussianMultinomialDiffusion
from ddpm_knhanes.preprocessing.pipeline import _encode_categorical


class _ZeroDenoiser(nn.Module):
    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.zeros_like(x)


class CategoricalMissingSchemeTest(unittest.TestCase):
    def test_preprocess_categorical_uses_zero_for_missing_and_positive_observed_ids(self) -> None:
        encoded, mask = _encode_categorical(
            pd.Series(["1", "2", None, "9"]),
            classes=["1", "2"],
            flags=["9"],
            variable_name="x",
            year=2024,
        )

        self.assertEqual(encoded.tolist(), [1, 2, 0, 0])
        self.assertEqual(mask.tolist(), [1, 1, 0, 0])

    def test_ddpm_final_categorical_output_excludes_missing_class_zero(self) -> None:
        diffusion = ConditionalGaussianMultinomialDiffusion(
            target_n_num_features=0,
            target_category_sizes=[3],
            denoise_fn=_ZeroDenoiser(),
            num_timesteps=2,
        )
        log_x = torch.log(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.25, 0.75],
                ]
            ).clamp_min(1e-30)
        )

        output = diffusion._log_onehot_to_observed_index(log_x)

        self.assertEqual(output.tolist(), [[1], [2]])


if __name__ == "__main__":
    unittest.main()
