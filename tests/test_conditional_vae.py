from __future__ import annotations

import unittest

import torch

from ddpm_knhanes.models import ConditionalMixedTypeVAE


class ConditionalMixedTypeVAETest(unittest.TestCase):
    def test_forward_and_loss_are_mask_aware(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[2],
            target_n_num_features=1,
            target_category_sizes=[3],
            source_encoder_config={
                "type": "eddi",
                "embedding_dim": 4,
                "hidden_layers": [],
                "output_dim": 5,
                "aggregation": "sum",
            },
            latent_dim=3,
            encoder_hidden_layers=[6],
            decoder_hidden_layers=[6],
        )
        losses = model.loss(
            source_num=torch.tensor([[0.0], [1.0]]),
            source_cat=torch.tensor([[0], [-1]]),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.tensor([[1.0], [0.0]]),
            target_num=torch.tensor([[0.0], [2.0]]),
            target_cat=torch.tensor([[1], [-1]]),
            target_num_mask=torch.tensor([[1.0], [0.0]]),
            target_cat_mask=torch.tensor([[1.0], [0.0]]),
            beta=0.0,
            sample_latent=False,
        )

        self.assertEqual(tuple(losses["num_mean"].shape), (2, 1))
        self.assertEqual(tuple(losses["cat_logits"].shape), (2, 3))
        self.assertEqual(tuple(losses["prior_mu"].shape), (2, 3))
        self.assertEqual(tuple(losses["prior_logvar"].shape), (2, 3))
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertTrue(torch.allclose(losses["observed_feature_count"], torch.tensor(2.0)))

    def test_invalid_observed_target_category_raises(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[],
            target_n_num_features=0,
            target_category_sizes=[2],
            source_encoder_config={"type": "eddi", "embedding_dim": 4, "output_dim": 4},
            latent_dim=2,
        )
        with self.assertRaises(ValueError):
            model.loss(
                source_num=torch.tensor([[1.0]]),
                source_cat=torch.empty((1, 0), dtype=torch.long),
                source_num_mask=torch.tensor([[1.0]]),
                source_cat_mask=torch.empty((1, 0)),
                target_num=torch.empty((1, 0)),
                target_cat=torch.tensor([[2]]),
                target_num_mask=torch.empty((1, 0)),
                target_cat_mask=torch.tensor([[1.0]]),
            )

    def test_target_context_is_values_plus_masks(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[],
            target_n_num_features=1,
            target_category_sizes=[3],
            source_encoder_config={"type": "eddi", "embedding_dim": 4, "output_dim": 4},
            latent_dim=2,
        )

        context = model.encode_target_context(
            target_num=torch.tensor([[2.0], [0.0]]),
            target_cat=torch.tensor([[2], [-1]]),
            target_num_mask=torch.tensor([[1.0], [0.0]]),
            target_cat_mask=torch.tensor([[1.0], [0.0]]),
        )

        expected = torch.tensor(
            [
                [2.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        self.assertTrue(torch.allclose(context, expected))

    def test_prior_is_conditioned_on_source(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[],
            target_n_num_features=1,
            target_category_sizes=[],
            source_encoder_config={"type": "eddi", "embedding_dim": 4, "output_dim": 4},
            latent_dim=2,
            prior_hidden_layers=[5],
        )
        condition = model.encode_condition(
            source_num=torch.tensor([[0.0], [1.0]]),
            source_cat=torch.empty((2, 0), dtype=torch.long),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.empty((2, 0)),
        )
        prior_mu, prior_logvar = model.encode_prior(condition)
        sample = model.sample_prior(condition, sample=False)

        self.assertEqual(tuple(prior_mu.shape), (2, 2))
        self.assertEqual(tuple(prior_logvar.shape), (2, 2))
        self.assertTrue(torch.allclose(sample, prior_mu))


if __name__ == "__main__":
    unittest.main()
