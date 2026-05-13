from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ddpm_knhanes.preprocessing.harmonized import (
    build_categorical_encoding,
    build_numerical_encoding,
    encode_categorical,
    encode_numerical,
    preprocess_harmonized_dataset,
    preprocess_harmonized_frame,
)


class HarmonizedPreprocessTest(unittest.TestCase):
    def test_preprocess_harmonized_frame_applies_dictionary_rules(self) -> None:
        harmonized = pd.DataFrame(
            {
                "pid": ["a", "b", "c", "d", "e"],
                "num": [1, 99, 88, 100, None],
                "cat": [10, 1, 8, 9, None],
            }
        )
        variable_dictionary = pd.DataFrame(
            {
                "variable_name": ["pid", "num", "cat"],
                "variable_type": ["identifier", "numerical", "categorical"],
            }
        )
        value_dictionary = pd.DataFrame(
            {
                "variable_name": [
                    "num",
                    "num",
                    "num",
                    "num",
                    "cat",
                    "cat",
                    "cat",
                    "cat",
                ],
                "variable_type": [
                    "numerical",
                    "numerical",
                    "numerical",
                    "numerical",
                    "categorical",
                    "categorical",
                    "categorical",
                    "categorical",
                ],
                "value": [99, 88, 0, 10, 10, 1, 8, 9],
                "value_description": [
                    "모름, 무응답",
                    "비해당",
                    "bottom",
                    "top",
                    "열",
                    "하나",
                    "비해당",
                    "모름, 무응답",
                ],
            }
        )

        result = preprocess_harmonized_frame(
            harmonized=harmonized,
            variable_names=["pid", "num", "cat"],
            variable_dictionary=variable_dictionary,
            value_dictionary=value_dictionary,
        )

        self.assertEqual(result.identifiers["pid"].tolist(), ["a", "b", "c", "d", "e"])
        self.assertEqual(result.numerical_feature_flag["num"].tolist(), [2, 0, 1, 2, 0])
        self.assertEqual(
            result.numerical_feature_value["num"].tolist(),
            [1.0, 0.0, 0.0, 10.0, 0.0],
        )
        self.assertEqual(result.numerical_loss_mask["num"].tolist(), [1, 0, 0, 1, 0])
        self.assertEqual(result.categorical_feature["cat"].tolist(), [1, 2, 3, 0, 0])
        self.assertEqual(result.categorical_loss_mask["cat"].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(result.info["numerical"]["num"]["max_flag"], 2)
        self.assertEqual(result.info["categorical"]["cat"]["n_class"], 3)

    def test_categorical_uses_csv_row_order_not_value_sort(self) -> None:
        rows = pd.DataFrame(
            {
                "variable_name": ["cat", "cat"],
                "variable_type": ["categorical", "categorical"],
                "value": [10, 1],
                "value_description": ["ten", "one"],
            }
        )
        encoding = build_categorical_encoding("cat", rows)

        encoded = encode_categorical(pd.Series([10, 1]), encoding, variable_name="cat")

        self.assertEqual(encoded.tolist(), [1, 2])

    def test_numerical_flags_use_csv_row_order_and_skip_bounds(self) -> None:
        rows = pd.DataFrame(
            {
                "variable_name": ["num", "num", "num", "num"],
                "variable_type": ["numerical", "numerical", "numerical", "numerical"],
                "value": [20, 10, 0, 100],
                "value_description": ["flag B", "flag A", "bottom", "top"],
            }
        )
        encoding = build_numerical_encoding("num", rows)

        flags, values = encode_numerical(
            pd.Series([20, 10, 150, -5]),
            encoding,
            variable_name="num",
        )

        self.assertEqual(flags.tolist(), [1, 2, 3, 3])
        self.assertEqual(values.tolist(), [0.0, 0.0, 100.0, 0.0])

    def test_categorical_unknown_observed_value_raises(self) -> None:
        rows = pd.DataFrame(
            {
                "variable_name": ["cat"],
                "variable_type": ["categorical"],
                "value": [1],
                "value_description": ["one"],
            }
        )
        encoding = build_categorical_encoding("cat", rows)

        with self.assertRaisesRegex(ValueError, "outside value_dictionary"):
            encode_categorical(pd.Series([2]), encoding, variable_name="cat")

    def test_preprocess_harmonized_dataset_writes_expected_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "harmonized.parquet"
            variable_dictionary_path = root / "variable_dictionary.csv"
            value_dictionary_path = root / "value_dictionary.csv"
            variable_list_path = root / "variables.txt"
            output_dir = root / "preprocessed"

            pd.DataFrame({"pid": ["a"], "num": [3]}).to_parquet(data_path, index=False)
            pd.DataFrame(
                {
                    "variable_name": ["pid", "num"],
                    "variable_type": ["identifier", "numerical"],
                }
            ).to_csv(variable_dictionary_path, index=False)
            pd.DataFrame(
                {
                    "variable_name": ["num"],
                    "variable_type": ["numerical"],
                    "value": [99],
                    "value_description": ["모름, 무응답"],
                }
            ).to_csv(value_dictionary_path, index=False)
            variable_list_path.write_text("pid\nnum\n", encoding="utf-8")

            info = preprocess_harmonized_dataset(
                data_path=data_path,
                variable_list_paths=[variable_list_path],
                variable_dictionary_path=variable_dictionary_path,
                value_dictionary_path=value_dictionary_path,
                output_dir=output_dir,
                overwrite=True,
            )

            self.assertEqual(info["n_rows"], 1)
            for name in [
                "identifiers.parquet",
                "numerical_feature_flag.parquet",
                "numerical_feature_value.parquet",
                "numerical_loss_mask.parquet",
                "categorical_feature.parquet",
                "categorical_loss_mask.parquet",
                "info.json",
            ]:
                self.assertTrue((output_dir / name).exists())


if __name__ == "__main__":
    unittest.main()
