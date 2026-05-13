from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.harmonize.harmonize_knhanes import (
    HARMONIZATION_IDENTIFIER,
    _apply_skip_years,
    _add_harmonization_columns,
    _build_canonical_names,
    _harmonized_value_dictionary,
    _harmonized_variable_dictionary,
    discover_knhanes_raw_files,
)


class HarmonizeKnHANESTest(unittest.TestCase):
    def test_discovers_supported_sas_file_spellings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "hn13_all.sas7bdat").touch()
            (root / "hn24_all.sas7.bdat").touch()
            (root / "other.sas7bdat").touch()

            discovered = discover_knhanes_raw_files(root)

            self.assertEqual([item.year for item in discovered], [2013, 2024])

    def test_canonical_names_use_latest_raw_column_spelling(self) -> None:
        class Raw:
            def __init__(self, year: int, columns: list[str]) -> None:
                self.year = year
                self.data = pd.DataFrame(columns=columns)

        canonical = _build_canonical_names(
            [
                Raw(2013, ["id", "LF_SECUR_Y"]),
                Raw(2024, ["ID", "LF_secur_y"]),
            ]
        )

        self.assertEqual(canonical["id"], "ID")
        self.assertEqual(canonical["lf_secur_y"], "LF_secur_y")

    def test_apply_skip_years_sets_existing_or_missing_columns_to_missing(self) -> None:
        frame = pd.DataFrame({"BP5": [1, 2, 1], "other": [1, 1, 1]})

        report = _apply_skip_years(
            frame,
            year=2024,
            skip_years={"BP5": {2024}, "missing_var": {2024}},
        )

        self.assertEqual(frame["BP5"].isna().tolist(), [True, True, True])
        self.assertEqual(frame["missing_var"].isna().tolist(), [True, True, True])
        self.assertEqual(len(report), 2)
        self.assertEqual(report[0]["action"], "set_missing")
        self.assertTrue(report[0]["source_column_present"])
        self.assertFalse(report[1]["source_column_present"])

    def test_apply_skip_years_respects_string_columns(self) -> None:
        frame = pd.DataFrame({"LF_secur_y": ["1", "1", None]}, dtype="string")

        _apply_skip_years(
            frame,
            year=2014,
            skip_years={"LF_secur_y": {2014}},
        )

        self.assertEqual(frame["LF_secur_y"].isna().tolist(), [True, True, True])

    def test_apply_skip_years_sets_float_columns_to_missing(self) -> None:
        frame = pd.DataFrame({"N_DUSUAL": [1.0, 2.0, 3.0]})

        report = _apply_skip_years(
            frame,
            year=2022,
            skip_years={"N_DUSUAL": {2022}},
        )

        self.assertEqual(frame["N_DUSUAL"].isna().tolist(), [True, True, True])
        self.assertEqual(report[0]["action"], "set_missing")

    def test_add_harmonization_columns_adds_knhanes_identifier(self) -> None:
        frame = pd.DataFrame({"ID": [b"A159723015", "A159723016"]})

        _add_harmonization_columns(frame, 2013)

        self.assertEqual(
            frame[HARMONIZATION_IDENTIFIER].tolist(),
            ["knhanes-2013-A159723015", "knhanes-2013-A159723016"],
        )

    def test_harmonized_variable_dictionary_prepends_harmonization_columns(self) -> None:
        variable_dictionary = pd.DataFrame(
            {
                "variable_name": ["age"],
                "group": ["1. 기본변수"],
                "questionnaire_number": [""],
                "variable_description": ["나이"],
                "variable_type": ["numerical"],
                "units": [""],
                "etc": [""],
            }
        )

        output = _harmonized_variable_dictionary(variable_dictionary)

        self.assertEqual(
            output["variable_name"].head(4).tolist(),
            [
                "harmonization_is_nhanes",
                "harmonization_knhanes_year",
                "harmonization_nhanes_year",
                "harmonization_identifier",
            ],
        )
        self.assertEqual(output.loc[3, "variable_type"], "identifier")

    def test_harmonized_value_dictionary_prepends_harmonization_values(self) -> None:
        value_dictionary = pd.DataFrame(
            {
                "variable_name": ["region"],
                "variable_type": ["categorical"],
                "value": [1],
                "value_description": ["서울"],
                "source1": [""],
                "source1_multiplier": [""],
                "source2": [""],
                "source2_multiplier": [""],
            }
        )

        output = _harmonized_value_dictionary(value_dictionary, [2013, 2024])

        knhanes = output[output["variable_name"].eq("harmonization_knhanes_year")]
        nhanes = output[output["variable_name"].eq("harmonization_nhanes_year")]
        self.assertIn(2013, knhanes["value"].tolist())
        self.assertIn(2024, knhanes["value"].tolist())
        self.assertIn("2017-2020_prepandemic", nhanes["value"].tolist())


if __name__ == "__main__":
    unittest.main()
