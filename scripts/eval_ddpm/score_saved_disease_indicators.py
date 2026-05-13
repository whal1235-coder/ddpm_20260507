"""Build disease score CSVs from saved DDPM indicator samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scripts.eval_ddpm.generate_mlp_ddpm_test_scores import (  # noqa: E402
    DISEASES,
    _label_prediction,
    _load_helper,
)


def main() -> None:
    args = _parse_args()
    model_root = Path(args.model_root)
    sample_root = Path(args.sample_root) if args.sample_root else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_parquet(args.labels_path).reset_index(drop=True)
    helper = _load_helper(args)

    for disease in args.diseases:
        frame = _score_one_disease(
            disease=disease,
            model_root=model_root,
            sample_root=sample_root,
            sample_layout=args.sample_layout,
            output_subdir=args.output_subdir,
            labels=labels,
            helper=helper,
            num_samples=args.num_samples,
        )
        output_path = output_dir / f"{disease}.csv"
        frame.to_csv(output_path, index=False)
        print(f"saved {output_path}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument(
        "--sample-root",
        help="Optional generated-output root. Defaults to reading under each model dir.",
    )
    parser.add_argument(
        "--sample-layout",
        choices=["disease", "joint"],
        default="disease",
        help=(
            "disease: read <root>/<disease>/<output-subdir>/samples. "
            "joint: read one shared <root>/<output-subdir>/samples for every disease."
        ),
    )
    parser.add_argument("--output-subdir", default="generated_test_indicators")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--labels-path", default="datasets/derived/disease_labels.parquet")
    parser.add_argument("--metadata-path", default="datasets/raw/metadata.csv")
    parser.add_argument("--skip-years-path", default="datasets/raw/skip_years.csv")
    parser.add_argument("--data-path-template", default="datasets/raw/hn{year_short}_all.sas7bdat")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2025)))
    parser.add_argument("--sas-encoding", default="cp949")
    parser.add_argument("--diseases", nargs="+", default=list(DISEASES))
    parser.add_argument("--num-samples", type=int, default=32)
    return parser.parse_args()


def _score_one_disease(
    *,
    disease: str,
    model_root: Path,
    sample_root: Path | None,
    sample_layout: str,
    output_subdir: str,
    labels: pd.DataFrame,
    helper: pd.DataFrame,
    num_samples: int,
) -> pd.DataFrame:
    samples_dir = _samples_dir(
        disease=disease,
        model_root=model_root,
        sample_root=sample_root,
        sample_layout=sample_layout,
        output_subdir=output_subdir,
    )
    sample_paths = [
        samples_dir / f"sample_{sample:03d}.parquet"
        for sample in range(1, num_samples + 1)
    ]
    missing = [path for path in sample_paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Missing sample file(s) for {disease}:\n{formatted}")

    row_ids: np.ndarray | None = None
    positive_counts: np.ndarray | None = None
    for sample_index, sample_path in enumerate(sample_paths, start=1):
        sample = pd.read_parquet(sample_path)
        if "row_id" not in sample.columns:
            raise ValueError(f"{sample_path} is missing row_id.")
        current_row_ids = sample["row_id"].to_numpy(dtype=np.int64)
        if row_ids is None:
            row_ids = current_row_ids
            positive_counts = np.zeros(len(row_ids), dtype=np.int64)
        elif not np.array_equal(row_ids, current_row_ids):
            raise ValueError(f"row_id order differs in {sample_path}.")

        helper_rows = helper.iloc[current_row_ids].reset_index(drop=True)
        target = sample.drop(columns=[col for col in ("row_id", "sample") if col in sample.columns])
        predicted = _label_prediction(
            disease=disease,
            target=target,
            helper=helper_rows,
        )
        positive_counts += predicted.to_numpy(dtype=np.int64)
        print(f"{disease}: scored sample={sample_index}/{num_samples}", flush=True)

    if row_ids is None or positive_counts is None:
        raise ValueError(f"No samples found for {disease}.")

    return pd.DataFrame(
        {
            "row_id": row_ids,
            "y_true": labels.iloc[row_ids][disease].to_numpy(),
            "disease_probability": positive_counts / float(num_samples),
            "positive_samples": positive_counts,
            "num_samples": int(num_samples),
        }
    )


def _samples_dir(
    *,
    disease: str,
    model_root: Path,
    sample_root: Path | None,
    sample_layout: str,
    output_subdir: str,
) -> Path:
    root = sample_root if sample_root is not None else model_root
    if sample_layout == "joint":
        candidates = [
            root / output_subdir / "samples",
            root / "samples",
        ]
    else:
        candidates = [
            root / disease / output_subdir / "samples",
            root / disease / "samples",
        ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


if __name__ == "__main__":
    main()
