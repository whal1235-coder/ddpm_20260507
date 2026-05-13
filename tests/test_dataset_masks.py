from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ddpm_knhanes.training.dataset import load_conditional_tabular_dataset


class ConditionalDatasetMaskTest(unittest.TestCase):
    def test_preprocessed_source_categorical_mask_preserves_data_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source_dir = root / "source"
            target_dir = root / "target"
            source_dir.mkdir()
            target_dir.mkdir()

            (source_dir / "info.json").write_text(
                json.dumps(
                    {
                        "numerical_features": [],
                        "categorical_features": ["sx"],
                        "category_sizes": [2],
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame({"sx": [0, 1, 2]}).to_parquet(
                source_dir / "train.parquet",
                index=False,
            )
            pd.DataFrame({"sx": [0, 1, 1]}).to_parquet(
                source_dir / "train_valid_value_mask.parquet",
                index=False,
            )

            (target_dir / "info.json").write_text(
                json.dumps(
                    {
                        "numerical_features": ["ty"],
                        "categorical_features": [],
                        "category_sizes": [],
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame({"ty": [1.0, 2.0, 3.0]}).to_parquet(
                target_dir / "train.parquet",
                index=False,
            )
            pd.DataFrame({"ty": [1, 1, 1]}).to_parquet(
                target_dir / "train_valid_value_mask.parquet",
                index=False,
            )

            dataset = load_conditional_tabular_dataset(
                {
                    "data": {
                        "dataset_root": str(root),
                        "require_complete_target": True,
                        "condition": {"datasets": ["source"]},
                        "target": {"dataset": "target"},
                    }
                },
                split="train",
            )

            self.assertEqual(dataset.source_cat.tolist(), [[0], [1], [2]])
            self.assertEqual(dataset.source_cat_mask.tolist(), [[0.0], [1.0], [1.0]])


if __name__ == "__main__":
    unittest.main()
