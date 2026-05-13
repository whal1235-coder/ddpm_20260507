from __future__ import annotations

import unittest

import torch

from ddpm_knhanes.models.partial_vae import MixedTypePartialVAE


class MixedTypePartialVAETest(unittest.TestCase):
    def test_valid_numerical_zero_has_feature_identity(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=1,
            category_sizes=[],
            token_dim=3,
            pnp_identity_dim=2,
            latent_dim=2,
        )
        with torch.no_grad():
            model.num_feature_identity.fill_(7.0)
            model.num_feature_bias.fill_(2.0)

        tokens, masks = model.encode_tokens(
            num=torch.tensor([[0.0], [0.0]]),
            cat=torch.empty((2, 0), dtype=torch.long),
            num_mask=torch.tensor([[1.0], [0.0]]),
            cat_mask=torch.empty((2, 0)),
        )

        self.assertTrue(torch.equal(masks, torch.tensor([[1.0], [0.0]])))
        self.assertTrue(torch.allclose(tokens[0, 0], torch.tensor([0.0, 0.0, 2.0])))
        self.assertTrue(torch.allclose(tokens[1, 0], torch.tensor([0.0, 0.0, 2.0])))

    def test_unobserved_tokens_do_not_affect_encoder_sum(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=1,
            category_sizes=[2],
            token_dim=4,
            pnp_identity_dim=2,
            latent_dim=2,
        )
        tokens, masks = model.encode_tokens(
            num=torch.tensor([[5.0]]),
            cat=torch.tensor([[1]]),
            num_mask=torch.tensor([[0.0]]),
            cat_mask=torch.tensor([[0.0]]),
        )
        hidden = (model.token_network(tokens) * masks.unsqueeze(-1)).sum(dim=1)
        self.assertTrue(torch.allclose(hidden, torch.zeros_like(hidden)))

    def test_encoder_applies_shared_token_network_before_sum(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=2,
            category_sizes=[],
            token_dim=2,
            pnp_identity_dim=1,
            latent_dim=1,
        )
        with torch.no_grad():
            model.num_feature_identity.fill_(1.0)
            model.num_feature_bias.zero_()
            model.token_network[0].weight.copy_(
                torch.tensor([[1.0, 0.0], [0.0, 0.0]])
            )
            model.token_network[0].bias.zero_()
            model.encoder[0].weight.copy_(
                torch.tensor([[1.0, 0.0], [0.0, 0.0]])
            )
            model.encoder[0].bias.zero_()

        mu, logvar = model.encode(
            num=torch.tensor([[1.0, 1.0]]),
            cat=torch.empty((1, 0), dtype=torch.long),
            num_mask=torch.tensor([[1.0, 1.0]]),
            cat_mask=torch.empty((1, 0)),
        )

        self.assertTrue(torch.allclose(mu, torch.tensor([[2.0]])))
        self.assertTrue(torch.allclose(logvar, torch.tensor([[0.0]])))

    def test_categorical_out_of_range_raises(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=0,
            category_sizes=[2],
            token_dim=4,
            latent_dim=2,
        )
        with self.assertRaises(ValueError):
            model.encode_tokens(
                num=torch.empty((1, 0)),
                cat=torch.tensor([[2]]),
                num_mask=torch.empty((1, 0)),
                cat_mask=torch.tensor([[1.0]]),
            )

    def test_real_missing_values_do_not_contribute_to_loss(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=1,
            category_sizes=[3],
            token_dim=4,
            latent_dim=2,
        )
        model.eval()
        losses = model.loss(
            num=torch.tensor([[0.0]]),
            cat=torch.tensor([[-1]]),
            encoder_num_mask=torch.tensor([[0.0]]),
            encoder_cat_mask=torch.tensor([[0.0]]),
            loss_num_mask=torch.tensor([[0.0]]),
            loss_cat_mask=torch.tensor([[0.0]]),
            beta=0.0,
        )
        self.assertTrue(torch.allclose(losses["loss_num"], torch.tensor(0.0)))
        self.assertTrue(torch.allclose(losses["loss_cat"], torch.tensor(0.0)))
        self.assertTrue(torch.allclose(losses["loss"], torch.tensor(0.0)))

    def test_numerical_reconstruction_loss_sums_features_per_instance(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=2,
            category_sizes=[],
            token_dim=4,
            latent_dim=2,
        )

        loss = model._num_reconstruction_loss(
            num_mean=torch.zeros((2, 2)),
            target=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            mask=torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
        )

        self.assertTrue(torch.allclose(loss, torch.tensor(7.0)))

    def test_per_observed_feature_metrics_divide_by_observed_count(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=2,
            category_sizes=[],
            token_dim=4,
            latent_dim=2,
        )

        def fixed_forward(**kwargs):
            num = kwargs["num"]
            batch_size = num.shape[0]
            return {
                "num_mean": torch.zeros_like(num),
                "cat_logits": torch.empty((batch_size, 0)),
                "mu": torch.zeros((batch_size, 2)),
                "logvar": torch.zeros((batch_size, 2)),
                "z": torch.zeros((batch_size, 2)),
            }

        model.forward = fixed_forward
        losses = model.loss(
            num=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            cat=torch.empty((2, 0), dtype=torch.long),
            encoder_num_mask=torch.ones((2, 2)),
            encoder_cat_mask=torch.empty((2, 0)),
            loss_num_mask=torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
            loss_cat_mask=torch.empty((2, 0)),
            beta=0.0,
        )

        self.assertTrue(torch.allclose(losses["loss_num"], torch.tensor(7.0)))
        self.assertTrue(
            torch.allclose(
                losses["loss_num_per_observed_feature"],
                torch.tensor(14.0 / 3.0),
            )
        )
        self.assertTrue(
            torch.allclose(
                losses["loss_reconstruction_per_observed_feature"],
                torch.tensor(14.0 / 3.0),
            )
        )

    def test_artificial_missing_loss_policy_is_mask_controlled(self) -> None:
        model = MixedTypePartialVAE(
            n_num_features=1,
            category_sizes=[],
            token_dim=4,
            latent_dim=2,
        )
        model.eval()
        excluded = model.loss(
            num=torch.tensor([[10.0]]),
            cat=torch.empty((1, 0), dtype=torch.long),
            encoder_num_mask=torch.tensor([[0.0]]),
            encoder_cat_mask=torch.empty((1, 0)),
            loss_num_mask=torch.tensor([[0.0]]),
            loss_cat_mask=torch.empty((1, 0)),
            beta=0.0,
        )
        included = model.loss(
            num=torch.tensor([[10.0]]),
            cat=torch.empty((1, 0), dtype=torch.long),
            encoder_num_mask=torch.tensor([[0.0]]),
            encoder_cat_mask=torch.empty((1, 0)),
            loss_num_mask=torch.tensor([[1.0]]),
            loss_cat_mask=torch.empty((1, 0)),
            beta=0.0,
        )
        self.assertTrue(torch.allclose(excluded["loss_num"], torch.tensor(0.0)))
        self.assertGreater(float(included["loss_num"].detach()), 0.0)


if __name__ == "__main__":
    unittest.main()
