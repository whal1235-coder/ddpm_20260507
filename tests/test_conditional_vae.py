from __future__ import annotations

import unittest

import torch

from ddpm_knhanes.models import (
    ConditionalMixedTypeVAE,
    EDDIAddConcatSourceEncoder,
    EDDICatFeatureOnlySourceEncoder,
    EDDICatConcatSourceEncoder,
    EDDIConcatSourceEncoder,
)
from ddpm_knhanes.training.conditional_vae import _apply_masked_target_dropout


class ConditionalMixedTypeVAETest(unittest.TestCase):
    def test_forward_and_loss_are_mask_aware(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[3],
            target_n_num_features=1,
            target_category_sizes=[4],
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
            source_cat=torch.tensor([[1], [0]]),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.tensor([[1.0], [1.0]]),
            target_num=torch.tensor([[0.0], [2.0]]),
            target_cat=torch.tensor([[1], [0]]),
            target_num_mask=torch.tensor([[1.0], [0.0]]),
            target_cat_mask=torch.tensor([[1.0], [0.0]]),
            beta=0.0,
            sample_latent=False,
        )

        self.assertEqual(tuple(losses["num_mean"].shape), (2, 1))
        self.assertEqual(tuple(losses["cat_logits"].shape), (2, 4))
        self.assertEqual(tuple(losses["prior_mu"].shape), (2, 3))
        self.assertEqual(tuple(losses["prior_logvar"].shape), (2, 3))
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertTrue(torch.allclose(losses["observed_feature_count"], torch.tensor(2.0)))

    def test_concat_source_encoder_variant_uses_double_width_tokens(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[3],
            target_n_num_features=1,
            target_category_sizes=[4],
            source_encoder_config={
                "type": "eddi",
                "variant": "concat",
                "embedding_dim": 4,
                "hidden_layers": [5],
                "output_dim": 6,
                "aggregation": "sum",
            },
            latent_dim=3,
        )

        condition = model.encode_condition(
            source_num=torch.tensor([[0.0], [1.0]]),
            source_cat=torch.tensor([[1], [0]]),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.tensor([[1.0], [1.0]]),
        )

        self.assertIsInstance(model.source_encoder, EDDIConcatSourceEncoder)
        self.assertEqual(model.source_encoder.token_network[0].in_features, 8)
        self.assertEqual(tuple(condition.shape), (2, 6))
        self.assertTrue(torch.all(torch.isfinite(condition)))

    def test_cat_concat_source_encoder_splits_categorical_embedding_halves(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[3],
            target_n_num_features=1,
            target_category_sizes=[4],
            source_encoder_config={
                "type": "eddi",
                "variant": "cat_concat",
                "embedding_dim": 4,
                "hidden_layers": [],
                "output_dim": 6,
                "aggregation": "sum",
            },
            latent_dim=3,
        )

        raw_tokens, masks = model.source_encoder.encode_tokens(
            num_features=torch.tensor([[2.0]]),
            cat_features=torch.tensor([[2]]),
            num_mask=torch.tensor([[1.0]]),
            cat_mask=torch.tensor([[1.0]]),
        )
        feature = model.source_encoder.cat_feature_embedding.weight[0]
        value = model.source_encoder.cat_value_embedding[0, 2]
        expected_cat = model.source_encoder.token_network(
            torch.cat([value, feature]).view(1, 1, -1)
        )

        self.assertIsInstance(model.source_encoder, EDDICatConcatSourceEncoder)
        self.assertEqual(model.source_encoder.cat_feature_embedding.embedding_dim, 2)
        self.assertEqual(model.source_encoder.cat_value_embedding.shape[-1], 2)
        self.assertEqual(model.source_encoder.token_network[0].in_features, 4)
        self.assertTrue(torch.allclose(masks, torch.tensor([[1.0, 1.0]])))
        self.assertTrue(torch.allclose(raw_tokens[:, 1:], expected_cat))

    def test_cat_feature_only_source_encoder_ignores_categorical_class_id(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=0,
            source_category_sizes=[3],
            target_n_num_features=1,
            target_category_sizes=[4],
            source_encoder_config={
                "type": "eddi",
                "variant": "cat_feature_only",
                "embedding_dim": 4,
                "hidden_layers": [],
                "output_dim": 5,
                "aggregation": "sum",
            },
            latent_dim=3,
        )

        first_tokens, first_masks = model.source_encoder.encode_tokens(
            num_features=torch.empty((1, 0)),
            cat_features=torch.tensor([[1]]),
            num_mask=torch.empty((1, 0)),
            cat_mask=torch.tensor([[1.0]]),
        )
        second_tokens, second_masks = model.source_encoder.encode_tokens(
            num_features=torch.empty((1, 0)),
            cat_features=torch.tensor([[2]]),
            num_mask=torch.empty((1, 0)),
            cat_mask=torch.tensor([[1.0]]),
        )
        missing_tokens, missing_masks = model.source_encoder.encode_tokens(
            num_features=torch.empty((1, 0)),
            cat_features=torch.tensor([[0]]),
            num_mask=torch.empty((1, 0)),
            cat_mask=torch.tensor([[0.0]]),
        )
        feature = model.source_encoder.cat_feature_embedding.weight[0]
        expected = model.source_encoder.token_network(feature.view(1, 1, -1))

        self.assertIsInstance(model.source_encoder, EDDICatFeatureOnlySourceEncoder)
        self.assertFalse(
            any(
                "cat_value_embedding" in name
                for name, _ in model.source_encoder.named_parameters()
            )
        )
        self.assertTrue(torch.allclose(first_masks, torch.tensor([[1.0]])))
        self.assertTrue(torch.allclose(second_masks, torch.tensor([[1.0]])))
        self.assertTrue(torch.allclose(first_tokens, expected))
        self.assertTrue(torch.allclose(second_tokens, expected))
        self.assertTrue(torch.allclose(missing_masks, torch.tensor([[0.0]])))
        self.assertTrue(torch.allclose(missing_tokens, torch.zeros_like(missing_tokens)))

    def test_add_concat_source_encoder_variant_uses_double_width_tokens(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[3],
            target_n_num_features=1,
            target_category_sizes=[4],
            source_encoder_config={
                "type": "eddi",
                "variant": "add_concat",
                "embedding_dim": 4,
                "hidden_layers": [5],
                "output_dim": 6,
                "aggregation": "sum",
            },
            latent_dim=3,
        )

        condition = model.encode_condition(
            source_num=torch.tensor([[0.0], [1.0]]),
            source_cat=torch.tensor([[1], [0]]),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.tensor([[1.0], [1.0]]),
        )

        self.assertIsInstance(model.source_encoder, EDDIAddConcatSourceEncoder)
        self.assertEqual(model.source_encoder.token_network[0].in_features, 8)
        self.assertEqual(model.source_encoder.cat_token_network[0].in_features, 4)
        self.assertEqual(tuple(condition.shape), (2, 6))
        self.assertTrue(torch.all(torch.isfinite(condition)))

    def test_add_concat_keeps_categorical_content_additive(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=0,
            source_category_sizes=[3],
            target_n_num_features=1,
            target_category_sizes=[4],
            source_encoder_config={
                "type": "eddi",
                "variant": "add_concat",
                "embedding_dim": 4,
                "hidden_layers": [],
                "output_dim": 5,
                "aggregation": "sum",
            },
            latent_dim=3,
        )

        raw_tokens, masks = model.source_encoder.encode_tokens(
            num_features=torch.empty((1, 0)),
            cat_features=torch.tensor([[2]]),
            num_mask=torch.empty((1, 0)),
            cat_mask=torch.tensor([[1.0]]),
        )
        feature = model.source_encoder.cat_feature_embedding.weight[0]
        value = model.source_encoder.cat_value_embedding[0, 2]
        expected = model.source_encoder.cat_token_network(
            (feature + value).view(1, 1, -1)
        )

        self.assertTrue(torch.allclose(masks, torch.tensor([[1.0]])))
        self.assertTrue(torch.allclose(raw_tokens, expected))

    def test_invalid_observed_target_category_raises(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[],
            target_n_num_features=0,
            target_category_sizes=[3],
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
                target_cat=torch.tensor([[3]]),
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
            target_cat=torch.tensor([[2], [0]]),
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

    def test_context_target_can_be_masked_without_changing_reconstruction_mask(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[],
            target_n_num_features=1,
            target_category_sizes=[4],
            source_encoder_config={"type": "eddi", "embedding_dim": 4, "output_dim": 4},
            latent_dim=2,
        )

        losses = model.loss(
            source_num=torch.tensor([[1.0], [1.0]]),
            source_cat=torch.empty((2, 0), dtype=torch.long),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.empty((2, 0)),
            target_num=torch.tensor([[2.0], [3.0]]),
            target_cat=torch.tensor([[1], [2]]),
            target_num_mask=torch.tensor([[1.0], [1.0]]),
            target_cat_mask=torch.tensor([[1.0], [1.0]]),
            context_target_num=torch.zeros((2, 1)),
            context_target_cat=torch.zeros((2, 1), dtype=torch.long),
            context_target_num_mask=torch.zeros((2, 1)),
            context_target_cat_mask=torch.zeros((2, 1)),
            beta=0.0,
            sample_latent=False,
        )

        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertTrue(
            torch.allclose(losses["observed_feature_count"], torch.tensor(4.0))
        )

    def test_loss_weights_scale_observed_feature_count(self) -> None:
        model = ConditionalMixedTypeVAE(
            source_n_num_features=1,
            source_category_sizes=[],
            target_n_num_features=1,
            target_category_sizes=[4],
            target_num_loss_weights=[2.0],
            target_cat_loss_weights=[0.5],
            source_encoder_config={"type": "eddi", "embedding_dim": 4, "output_dim": 4},
            latent_dim=2,
        )

        losses = model.loss(
            source_num=torch.tensor([[1.0], [1.0]]),
            source_cat=torch.empty((2, 0), dtype=torch.long),
            source_num_mask=torch.tensor([[1.0], [1.0]]),
            source_cat_mask=torch.empty((2, 0)),
            target_num=torch.tensor([[2.0], [3.0]]),
            target_cat=torch.tensor([[1], [2]]),
            target_num_mask=torch.tensor([[1.0], [1.0]]),
            target_cat_mask=torch.tensor([[1.0], [1.0]]),
            beta=0.0,
            sample_latent=False,
        )

        self.assertTrue(
            torch.allclose(losses["observed_num_count"], torch.tensor(4.0))
        )
        self.assertTrue(
            torch.allclose(losses["observed_cat_count"], torch.tensor(1.0))
        )
        self.assertTrue(
            torch.allclose(losses["observed_feature_count"], torch.tensor(5.0))
        )

    def test_artificial_target_dropout_zeroes_context_but_keeps_data_missing_missing(self) -> None:
        batch = {
            "target_num": torch.tensor([[2.0, 3.0]]),
            "target_cat": torch.tensor([[1, 2]]),
            "target_num_mask": torch.tensor([[1.0, 0.0]]),
            "target_cat_mask": torch.tensor([[1.0, 0.0]]),
        }

        context = _apply_masked_target_dropout(batch, probability=1.0)

        self.assertTrue(torch.allclose(context["target_num"], torch.zeros((1, 2))))
        self.assertEqual(context["target_cat"].tolist(), [[0, 0]])
        self.assertTrue(
            torch.allclose(context["target_num_mask"], torch.zeros((1, 2)))
        )
        self.assertTrue(
            torch.allclose(context["target_cat_mask"], torch.zeros((1, 2)))
        )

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
