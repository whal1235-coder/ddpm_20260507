from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from scripts.train_boost.train_disease_catboost import (
    _normalize_categorical_columns,
    _validate_current_categorical_missing_scheme,
)


class CatBoostPreprocessingTest(unittest.TestCase):
    def test_categorical_missing_uses_zero_not_legacy_negative_one(self) -> None:
        frame = pd.DataFrame({"cat": [0, 1, 2, None]})

        _normalize_categorical_columns(frame, ["cat"])

        self.assertEqual(frame["cat"].tolist(), ["0", "1", "2", "0"])

    def test_legacy_negative_one_categorical_missing_raises(self) -> None:
        frame = pd.DataFrame({"cat": [1, -1, 2]})

        with self.assertRaisesRegex(ValueError, "negative ids"):
            _normalize_categorical_columns(frame, ["cat"])

    def test_preprocessed_info_must_declare_zero_categorical_missing(self) -> None:
        with self.assertRaisesRegex(ValueError, "categorical_missing_value=0"):
            _validate_current_categorical_missing_scheme(
                {
                    "categorical_features": ["cat"],
                    "categorical_missing_value": -1,
                },
                Path("info.json"),
            )


if __name__ == "__main__":
    unittest.main()
