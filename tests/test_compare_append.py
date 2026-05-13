from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.compare.plot_auroc_auprc_summaries import _merge_with_existing_comparison


class CompareAppendTest(unittest.TestCase):
    def test_merges_new_model_into_existing_compare_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            existing_path = Path(directory) / "compare.csv"
            pd.DataFrame(
                [
                    {
                        "model": "old_model",
                        "disease": "diabetes",
                        "n": 10,
                        "auroc": 0.6,
                        "auprc": 0.2,
                    }
                ]
            ).to_csv(existing_path, index=False)

            merged = _merge_with_existing_comparison(
                existing_path=existing_path,
                new_frame=pd.DataFrame(
                    [
                        {
                            "model": "new_model",
                            "disease": "diabetes",
                            "n": 10,
                            "auroc": 0.7,
                            "auprc": 0.3,
                        }
                    ]
                ),
                diseases=["diabetes"],
            )

        self.assertEqual(merged["model"].tolist(), ["old_model", "new_model"])

    def test_new_summary_replaces_same_model_disease(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            existing_path = Path(directory) / "compare.csv"
            pd.DataFrame(
                [
                    {
                        "model": "same_model",
                        "disease": "diabetes",
                        "n": 10,
                        "auroc": 0.6,
                        "auprc": 0.2,
                    }
                ]
            ).to_csv(existing_path, index=False)

            merged = _merge_with_existing_comparison(
                existing_path=existing_path,
                new_frame=pd.DataFrame(
                    [
                        {
                            "model": "same_model",
                            "disease": "diabetes",
                            "n": 11,
                            "auroc": 0.8,
                            "auprc": 0.4,
                        }
                    ]
                ),
                diseases=["diabetes"],
            )

        self.assertEqual(len(merged), 1)
        self.assertEqual(int(merged.loc[0, "n"]), 11)
        self.assertAlmostEqual(float(merged.loc[0, "auroc"]), 0.8)


if __name__ == "__main__":
    unittest.main()
