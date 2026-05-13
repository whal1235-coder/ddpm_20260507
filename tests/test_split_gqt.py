from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ddpm_knhanes.preprocessing.split_gqt import (
    gaussian_quantile_transform_splits,
    split_and_transform_preprocessed_dataset,
)


class SplitGaussianQuantileTest(unittest.TestCase):
    def test_gqt_uses_flags_to_keep_missing_zero_but_transform_valid_zero(self) -> None:
        split_frames = {
            "train": {
                "identifiers": pd.DataFrame({"id": ["a", "b", "c"]}),
                "numerical_feature_flag": pd.DataFrame({"x": [1, 1, 0]}),
                "numerical_feature_value": pd.DataFrame({"x": [0.0, 10.0, 0.0]}),
                "categorical_feature": pd.DataFrame(),
            },
            "valid": {
                "identifiers": pd.DataFrame({"id": ["d", "e"]}),
                "numerical_feature_flag": pd.DataFrame({"x": [1, 0]}),
                "numerical_feature_value": pd.DataFrame({"x": [0.0, 0.0]}),
                "categorical_feature": pd.DataFrame(),
            },
        }
        info = {
            "numerical_features": ["x"],
            "numerical": {"x": {"valid_value_flag": 1}},
        }

        transformed, transform_info, transformers = gaussian_quantile_transform_splits(
            split_frames=split_frames,
            preprocessed_info=info,
            seed=42,
        )

        self.assertIn("x", transformers)
        train_values = transformed["train"]["numerical_feature_value"]["x"].tolist()
        valid_values = transformed["valid"]["numerical_feature_value"]["x"].tolist()
        self.assertNotEqual(train_values[0], 0.0)
        self.assertEqual(train_values[2], 0.0)
        self.assertNotEqual(valid_values[0], 0.0)
        self.assertEqual(valid_values[1], 0.0)
        self.assertEqual(transform_info["features"]["x"]["n_train_valid"], 2)

    def test_split_and_transform_writes_expected_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            preprocessed = root / "preprocessed"
            output = root / "out"
            preprocessed.mkdir()
            pd.DataFrame({"id": ["a", "b", "c", "d"]}).to_parquet(
                preprocessed / "identifiers.parquet",
                index=False,
            )
            pd.DataFrame({"x": [1, 1, 1, 0]}).to_parquet(
                preprocessed / "numerical_feature_flag.parquet",
                index=False,
            )
            pd.DataFrame({"x": [0.0, 1.0, 2.0, 0.0]}).to_parquet(
                preprocessed / "numerical_feature_value.parquet",
                index=False,
            )
            pd.DataFrame({"cat": [1, 2, 0, 1]}).to_parquet(
                preprocessed / "categorical_feature.parquet",
                index=False,
            )
            (preprocessed / "info.json").write_text(
                """{
  "n_rows": 4,
  "identifier_features": ["id"],
  "numerical_features": ["x"],
  "categorical_features": ["cat"],
  "numerical": {"x": {"valid_value_flag": 1}}
}
""",
                encoding="utf-8",
            )

            result = split_and_transform_preprocessed_dataset(
                preprocessed_dir=preprocessed,
                output_dir=output,
                seed=7,
                train_ratio=0.5,
                validation_ratio=0.25,
                test_ratio=0.25,
                overwrite=True,
            )

            self.assertEqual(result["split_sizes"], {"train": 2, "valid": 1, "test": 1})
            for branch in ["splits", "gaussian_transformed"]:
                self.assertTrue((output / branch / "info.json").exists())
                for split in ["train", "valid", "test"]:
                    for name in [
                        "identifiers.parquet",
                        "numerical_feature_flag.parquet",
                        "numerical_feature_value.parquet",
                        "numerical_loss_mask.parquet",
                        "categorical_feature.parquet",
                        "categorical_loss_mask.parquet",
                    ]:
                        self.assertTrue((output / branch / split / name).exists())

            train_num_mask = pd.read_parquet(
                output / "splits" / "train" / "numerical_loss_mask.parquet"
            )
            train_cat_mask = pd.read_parquet(
                output / "splits" / "train" / "categorical_loss_mask.parquet"
            )
            self.assertEqual(train_num_mask.columns.tolist(), ["x"])
            self.assertEqual(train_cat_mask.columns.tolist(), ["cat"])


if __name__ == "__main__":
    unittest.main()
