"""Evaluate disease labels after applying rules to predicted indicator values."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)


INDICATOR_TARGETS = (
    "HE_glu",
    "HE_HbA1c",
    "HE_sbp",
    "HE_dbp",
    "HE_chol",
    "HE_TG",
    "HE_HDL_st2",
    "HE_ast",
    "HE_alt",
    "HE_hepaB",
    "HE_hepaC",
    "HE_crea",
    "HE_Upro",
    "HE_HB",
)
DISEASES = (
    "diabetes",
    "hypertension",
    "dyslipidemia",
    "liver_disease",
    "hepatitis_b",
    "hepatitis_c",
    "kidney_disease",
    "anemia",
)


def main() -> None:
    args = _parse_args()
    indicator_data = pd.read_parquet(args.indicator_data_path)
    feature_info = _load_feature_info(args.feature_info_path)
    predictions = _load_predictions(Path(args.prediction_root), len(indicator_data))

    true_labels = _label_diseases(indicator_data, prefix="")
    pred_inputs = _prediction_inputs(indicator_data, predictions)
    pred_labels = _label_diseases(pred_inputs, prefix="")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    true_labels.to_csv(output_dir / "true_disease_labels.csv", index=False)
    pred_labels.to_csv(output_dir / "predicted_disease_labels.csv", index=False)

    summary = _evaluate(true_labels, pred_labels)
    summary.to_csv(output_dir / "summary.csv", index=False)
    if args.important_variables_path:
        important = _analyze_important_variables(
            indicator_data=indicator_data,
            true_labels=true_labels,
            pred_labels=pred_labels,
            feature_info=feature_info,
            important_variables_path=Path(args.important_variables_path),
        )
        important.to_csv(output_dir / "important_variable_associations.csv", index=False)
        print(f"saved important variable associations: {output_dir / 'important_variable_associations.csv'}")
    print(summary.to_string(index=False))
    print(f"saved summary: {output_dir / 'summary.csv'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--indicator-data-path",
        default="datasets/preprocessed/indicators/test.parquet",
    )
    parser.add_argument(
        "--feature-info-path",
        default="datasets/preprocessed/indicators/feature_info.json",
    )
    parser.add_argument(
        "--prediction-root",
        default="outputs/indicator_prediction/catboost_parallel",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/indicator_prediction/catboost_parallel/disease_eval",
    )
    parser.add_argument(
        "--important-variables-path",
        default="configs/important_disease_source_variables.csv",
        help="CSV with disease,variable,rank columns. Use empty string to skip.",
    )
    return parser.parse_args()


def _load_predictions(prediction_root: Path, n_rows: int) -> pd.DataFrame:
    all_path = prediction_root / "test_predictions_all.csv"
    if all_path.exists():
        frame = pd.read_csv(all_path)
        if "row_id" not in frame.columns:
            raise ValueError(f"Prediction file must contain row_id: {all_path}")
        missing = [target for target in INDICATOR_TARGETS if target not in frame.columns]
        if missing:
            raise ValueError(f"Prediction file is missing targets {missing}: {all_path}")
        output = pd.DataFrame(index=np.arange(n_rows), columns=list(INDICATOR_TARGETS), dtype=object)
        row_ids = frame["row_id"].astype(int).to_numpy()
        output.loc[row_ids, list(INDICATOR_TARGETS)] = frame[list(INDICATOR_TARGETS)].to_numpy()
        return output.reset_index(drop=True)

    columns = {}
    for target in INDICATOR_TARGETS:
        path = _find_prediction_path(prediction_root, target)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing all-row prediction file for {target}: {path}. "
                "Rerun scripts/train_boost/train_indicator_catboost_parallel.sh with the updated code."
            )
        frame = pd.read_csv(path)
        if "row_id" not in frame.columns or "y_pred" not in frame.columns:
            raise ValueError(f"Prediction file must contain row_id and y_pred: {path}")
        series = pd.Series(index=np.arange(n_rows), dtype=object)
        series.loc[frame["row_id"].astype(int).to_numpy()] = frame["y_pred"].to_numpy()
        columns[target] = series
    return pd.DataFrame(columns)


def _load_feature_info(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"numerical_features": [], "categorical_features": []}
    import json

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _find_prediction_path(prediction_root: Path, target: str) -> Path:
    candidates = [
        prediction_root / target / "test_predictions_all.csv",
        prediction_root / target / target / "test_predictions_all.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _prediction_inputs(
    indicator_data: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    data = predictions.copy()
    for column in [
        "HE_glu",
        "HE_HbA1c",
        "HE_sbp",
        "HE_dbp",
        "HE_chol",
        "HE_TG",
        "HE_HDL_st2",
        "HE_ast",
        "HE_alt",
        "HE_crea",
        "HE_HB",
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ["HE_hepaB", "HE_hepaC", "HE_Upro"]:
        data[column] = data[column].map(_normalize_cat)
    data["helper__age"] = indicator_data["helper__age"]
    data["helper__sex"] = indicator_data["helper__sex"].map(_normalize_cat)
    return data


def _label_diseases(data: pd.DataFrame, prefix: str) -> pd.DataFrame:
    sex = data[f"{prefix}helper__sex"].map(_normalize_cat)
    age = pd.to_numeric(data[f"{prefix}helper__age"], errors="coerce")
    egfr = _egfr(
        creatinine=pd.to_numeric(data[f"{prefix}HE_crea"], errors="coerce"),
        age=age,
        sex=sex,
    )

    criteria = {
        "diabetes": [
            _ge(data[f"{prefix}HE_glu"], 126.0),
            _ge(data[f"{prefix}HE_HbA1c"], 6.5),
        ],
        "hypertension": [
            _ge(data[f"{prefix}HE_sbp"], 140.0),
            _ge(data[f"{prefix}HE_dbp"], 90.0),
        ],
        "dyslipidemia": [
            _ge(data[f"{prefix}HE_chol"], 240.0),
            _ge(data[f"{prefix}HE_TG"], 200.0),
            _low_hdl(data[f"{prefix}HE_HDL_st2"], sex),
        ],
        "liver_disease": [
            _ge(data[f"{prefix}HE_ast"], 40.0),
            _ge(data[f"{prefix}HE_alt"], 40.0),
        ],
        "hepatitis_b": [
            _eq_cat(data[f"{prefix}HE_hepaB"], "1"),
        ],
        "hepatitis_c": [
            _eq_cat(data[f"{prefix}HE_hepaC"], "1"),
        ],
        "kidney_disease": [
            (egfr < 60.0, egfr.notna()),
            _ge_cat(data[f"{prefix}HE_Upro"], 3.0),
        ],
        "anemia": [
            _anemia(data[f"{prefix}HE_HB"], sex),
        ],
    }

    labels = {}
    for disease, disease_criteria in criteria.items():
        label, observed_count = _combine_or(disease_criteria)
        labels[disease] = label
        labels[f"{disease}_observed_criteria"] = observed_count
    return pd.DataFrame(labels)


def _ge(values: pd.Series, threshold: float) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric >= threshold, numeric.notna()


def _eq_cat(values: pd.Series, target: str) -> tuple[pd.Series, pd.Series]:
    normalized = values.map(_normalize_cat)
    return normalized == target, normalized.notna()


def _ge_cat(values: pd.Series, threshold: float) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(values.map(_normalize_cat), errors="coerce")
    return numeric >= threshold, numeric.notna()


def _low_hdl(hdl: pd.Series, sex: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(hdl, errors="coerce")
    male = sex == "1"
    female = sex == "2"
    observed = numeric.notna() & sex.notna() & (male | female)
    values = (male & (numeric < 40.0)) | (female & (numeric < 50.0))
    return values, observed


def _anemia(hemoglobin: pd.Series, sex: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(hemoglobin, errors="coerce")
    male = sex == "1"
    female = sex == "2"
    observed = numeric.notna() & sex.notna() & (male | female)
    values = (male & (numeric < 13.0)) | (female & (numeric < 12.0))
    return values, observed


def _egfr(creatinine: pd.Series, age: pd.Series, sex: pd.Series) -> pd.Series:
    male = sex == "1"
    female = sex == "2"
    observed = creatinine.notna() & age.notna() & sex.notna() & (male | female)
    kappa = pd.Series(np.where(female, 0.7, 0.9), index=creatinine.index)
    alpha = pd.Series(np.where(female, -0.241, -0.302), index=creatinine.index)
    sex_factor = pd.Series(np.where(female, 1.012, 1.0), index=creatinine.index)
    values = (
        142.0
        * np.minimum(creatinine / kappa, 1.0) ** alpha
        * np.maximum(creatinine / kappa, 1.0) ** -1.200
        * 0.9938 ** age
        * sex_factor
    )
    return values.where(observed)


def _combine_or(criteria: list[tuple[pd.Series, pd.Series]]) -> tuple[pd.Series, pd.Series]:
    values = pd.concat([value.fillna(False) for value, _ in criteria], axis=1)
    observed = pd.concat([obs.fillna(False) for _, obs in criteria], axis=1)
    positive = values.any(axis=1)
    negative = (~positive) & observed.any(axis=1)
    labels = pd.Series(pd.NA, index=positive.index, dtype="Int64")
    labels.loc[positive] = 1
    labels.loc[negative] = 0
    return labels, observed.sum(axis=1).astype("int64")


def _evaluate(true_labels: pd.DataFrame, pred_labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for disease in DISEASES:
        valid = true_labels[disease].notna() & pred_labels[disease].notna()
        y_true = true_labels.loc[valid, disease].astype("int64").to_numpy()
        y_pred = pred_labels.loc[valid, disease].astype("int64").to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "disease": disease,
                "n_eval": int(valid.sum()),
                "n_positive": int(y_true.sum()),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
                "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            }
        )
    return pd.DataFrame(rows)


def _analyze_important_variables(
    *,
    indicator_data: pd.DataFrame,
    true_labels: pd.DataFrame,
    pred_labels: pd.DataFrame,
    feature_info: dict[str, Any],
    important_variables_path: Path,
) -> pd.DataFrame:
    if not important_variables_path.exists():
        raise FileNotFoundError(f"important variable file not found: {important_variables_path}")
    important = pd.read_csv(important_variables_path)
    required = {"disease", "variable", "rank"}
    missing_columns = required - set(important.columns)
    if missing_columns:
        raise ValueError(
            f"important variable CSV is missing columns {sorted(missing_columns)}: "
            f"{important_variables_path}"
        )

    rows = []
    for item in important.itertuples(index=False):
        disease = str(item.disease)
        variable = str(item.variable)
        source_feature = _resolve_source_feature(variable, indicator_data.columns)
        if source_feature is None:
            rows.append(
                {
                    "disease": disease,
                    "variable": variable,
                    "rank": int(item.rank),
                    "source_feature": None,
                    "feature_type": "missing",
                    "n_true": 0,
                    "n_pred": 0,
                    "true_association": np.nan,
                    "pred_association": np.nan,
                    "delta_pred_minus_true": np.nan,
                    "true_aux": np.nan,
                    "pred_aux": np.nan,
                }
            )
            continue
        if disease not in true_labels.columns:
            raise ValueError(f"Unknown disease in important variable file: {disease}")

        feature_type = _feature_type(source_feature, feature_info)
        true_stats = _association(indicator_data[source_feature], true_labels[disease], feature_type)
        pred_stats = _association(indicator_data[source_feature], pred_labels[disease], feature_type)
        rows.append(
            {
                "disease": disease,
                "variable": variable,
                "rank": int(item.rank),
                "source_feature": source_feature,
                "feature_type": feature_type,
                "n_true": true_stats["n"],
                "n_pred": pred_stats["n"],
                "true_association": true_stats["association"],
                "pred_association": pred_stats["association"],
                "delta_pred_minus_true": (
                    pred_stats["association"] - true_stats["association"]
                    if pd.notna(pred_stats["association"]) and pd.notna(true_stats["association"])
                    else np.nan
                ),
                "true_aux": true_stats["aux"],
                "pred_aux": pred_stats["aux"],
            }
        )
    return pd.DataFrame(rows)


def _resolve_source_feature(variable: str, columns: pd.Index) -> str | None:
    candidates = [
        variable,
        f"questionnaire__{variable}",
        f"dietary__{variable}",
    ]
    for candidate in candidates:
        if candidate in columns:
            return candidate
    suffix_matches = [column for column in columns if str(column).endswith(f"__{variable}")]
    if len(suffix_matches) == 1:
        return str(suffix_matches[0])
    return None


def _feature_type(source_feature: str, feature_info: dict[str, Any]) -> str:
    if source_feature in set(feature_info.get("numerical_features", [])):
        return "numerical"
    if source_feature in set(feature_info.get("categorical_features", [])):
        return "categorical"
    return "categorical"


def _association(feature: pd.Series, labels: pd.Series, feature_type: str) -> dict[str, float | int]:
    y = pd.to_numeric(labels, errors="coerce")
    if feature_type == "numerical":
        x = pd.to_numeric(feature, errors="coerce")
        valid = x.notna() & y.notna()
        n = int(valid.sum())
        if n < 3 or y.loc[valid].nunique() < 2 or x.loc[valid].nunique() < 2:
            return {"n": n, "association": np.nan, "aux": np.nan}
        return {
            "n": n,
            "association": float(x.loc[valid].corr(y.loc[valid], method="pearson")),
            "aux": float(x.loc[valid].corr(y.loc[valid], method="spearman")),
        }

    x = feature.astype(str).where(feature.notna(), "__MISSING__")
    valid = y.notna() & (x != "__MISSING__")
    n = int(valid.sum())
    if n < 3 or y.loc[valid].nunique() < 2 or x.loc[valid].nunique() < 2:
        return {"n": n, "association": np.nan, "aux": np.nan}
    x_valid = x.loc[valid]
    y_valid = y.loc[valid].astype(int)
    return {
        "n": n,
        "association": _cramers_v(x_valid, y_valid),
        "aux": _max_rate_gap(x_valid, y_valid),
    }


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    observed = table.to_numpy(dtype=float)
    n = observed.sum()
    row_sum = observed.sum(axis=1, keepdims=True)
    col_sum = observed.sum(axis=0, keepdims=True)
    expected = row_sum @ col_sum / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((observed - expected) ** 2 / expected)
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    return float(np.sqrt(chi2 / denominator)) if denominator > 0 else np.nan


def _max_rate_gap(x: pd.Series, y: pd.Series) -> float:
    base_rate = float(y.mean())
    rates = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"].mean()
    if rates.empty:
        return np.nan
    return float((rates - base_rate).abs().max())


def _normalize_cat(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        return text
    if numeric.is_integer():
        return str(int(numeric))
    return str(numeric)


if __name__ == "__main__":
    main()
