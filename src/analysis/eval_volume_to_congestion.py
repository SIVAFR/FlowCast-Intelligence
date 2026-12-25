
"""
FlowCast - Direction D
Existing traffic-volume model -> PRD congestion classification.

Inference only:
- Does not fit or retrain models.
- Does not access test data.
- Does not modify existing model or data files.
- Writes results only to a new output directory.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


CLASSES = ["Free-flow", "Moderate", "Heavy", "Severe"]

VOLUME_TARGET = "target_traffic_volume_30min"
CLASS_TARGET = "target_congestion_level_derived_30min"

INCUMBENT_MACRO_F1 = 0.7681789301

DEFAULT_MODEL = (
    "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

DEFAULT_VALIDATION = (
    "data/model_ready/30min/validation.csv"
)

DEFAULT_OUTPUT = (
    "outputs/direction_d_volume_rule_30min"
)


def stop(message):
    raise SystemExit(f"\nFAIL SAFE: {message}")


def unwrap_model(obj):
    """Support a fitted pipeline or a dictionary containing one."""

    if isinstance(obj, dict):
        for key in ("pipeline", "model", "estimator", "regressor"):
            if key in obj:
                return obj[key]

        stop(
            "Model artifact is a dictionary but contains no "
            "pipeline/model/estimator/regressor key. "
            f"Available keys: {list(obj.keys())}"
        )

    return obj


def get_model_features(model):
    """Read the exact input columns expected by the fitted model."""

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    steps = getattr(model, "steps", None)

    if steps:
        for _, step in steps:
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)

    stop("Could not determine the model's expected input columns.")


def to_congestion_class(volume_capacity_ratio):
    """
    PRD thresholds:
    < 0.50       Free-flow
    0.50 to <.80 Moderate
    0.80 to <1.0 Heavy
    >= 1.00      Severe
    """

    return np.select(
        [
            volume_capacity_ratio < 0.50,
            volume_capacity_ratio < 0.80,
            volume_capacity_ratio < 1.00,
        ],
        [0, 1, 2],
        default=3,
    ).astype(int)


def normalize_labels(series):
    """Convert supported target representations into class IDs."""

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")

        if values.isna().any():
            stop("Numeric congestion target contains invalid values.")

        if not values.isin([0, 1, 2, 3]).all():
            stop(
                "Numeric congestion target contains values "
                "outside 0, 1, 2, 3."
            )

        return values.astype(int).to_numpy()

    mapping = {
        "free-flow": 0,
        "free flow": 0,
        "moderate": 1,
        "heavy": 2,
        "severe": 3,
    }

    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map(mapping)

    if mapped.isna().any():
        stop(
            "Unknown congestion labels found: "
            f"{series[mapped.isna()].unique().tolist()}"
        )

    return mapped.astype(int).to_numpy()


def calculate_metrics(actual, predicted):
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=[0, 1, 2, 3],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1, 2, 3],
    )

    per_class = pd.DataFrame(
        {
            "class": CLASSES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )

    return {
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(accuracy_score(actual, predicted)),
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


def derive_future_missingness(df):
    """
    Match each input row's target_timestamp to the corresponding
    future row in the SAME validation partition.

    The missingness flag is taken from the future row, not the
    current input row.
    """

    required = [
        "road_id",
        "timestamp",
        "target_timestamp",
        "traffic_volume_was_missing",
    ]

    if any(column not in df.columns for column in required):
        return None, {
            "available": False,
            "reason": "Required timestamp or missingness columns absent.",
        }

    timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
    target_timestamps = pd.to_datetime(
        df["target_timestamp"],
        errors="coerce",
    )

    if timestamps.isna().any() or target_timestamps.isna().any():
        return None, {
            "available": False,
            "reason": "Invalid or missing timestamps.",
        }

    road_ids = df["road_id"].astype(str)

    current_keys = pd.MultiIndex.from_arrays(
        [road_ids, timestamps],
        names=["road_id", "timestamp"],
    )

    if current_keys.has_duplicates:
        return None, {
            "available": False,
            "reason": "Duplicate road_id/timestamp validation keys.",
        }

    future_keys = pd.MultiIndex.from_arrays(
        [road_ids, target_timestamps],
        names=["road_id", "timestamp"],
    )

    lookup = pd.Series(
        pd.to_numeric(
            df["traffic_volume_was_missing"],
            errors="coerce",
        ).to_numpy(),
        index=current_keys,
    )

    future_flags = lookup.reindex(future_keys).to_numpy()

    matched = pd.notna(future_flags)

    if not matched.any():
        return None, {
            "available": False,
            "reason": "No future target rows could be matched.",
        }

    if not np.isin(
        future_flags[matched].astype(float),
        [0.0, 1.0],
    ).all():
        return None, {
            "available": False,
            "reason": "Future missingness flag contains values other than 0/1.",
        }

    real_target_mask = np.zeros(len(df), dtype=bool)

    real_target_mask[matched] = (
        future_flags[matched].astype(float) == 0
    )

    return real_target_mask, {
        "available": True,
        "matched_rows": int(matched.sum()),
        "unmatched_rows": int((~matched).sum()),
        "imputed_future_target_rows": int(
            np.sum(
                matched
                & (future_flags.astype(float, copy=False) == 1)
            )
        ),
        "real_future_target_rows": int(real_target_mask.sum()),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate volume forecasting converted to congestion classes."
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--validation",
        default=DEFAULT_VALIDATION,
    )

    parser.add_argument(
        "--out",
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    model_path = Path(args.model)
    validation_path = Path(args.validation)
    output_path = Path(args.out)

    # --------------------------------------------------------
    # PATH SAFETY
    # --------------------------------------------------------

    if not model_path.is_file():
        stop(f"Model file not found: {model_path}")

    if not validation_path.is_file():
        stop(f"Validation file not found: {validation_path}")

    if any(
        "test" in part.lower()
        for part in validation_path.parts
    ):
        stop("Validation path contains a test-related path component.")

    if any(
        "test" in part.lower()
        for part in output_path.parts
    ):
        stop("Output path contains a test-related path component.")

    if output_path.exists() and any(output_path.iterdir()):
        stop(
            f"Output folder already contains files: {output_path}"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # LOAD EXISTING MODEL
    # --------------------------------------------------------

    print("Loading existing volume model...")

    model = unwrap_model(joblib.load(model_path))

    if not callable(getattr(model, "predict", None)):
        stop("Loaded model does not provide a predict() method.")

    features = get_model_features(model)

    if len(features) != len(set(features)):
        stop("Model contains duplicate expected input feature names.")

    print(f"Model: {model_path}")
    print(f"Expected input features: {len(features)}")

    # --------------------------------------------------------
    # LOAD VALIDATION DATA
    # --------------------------------------------------------

    print("\nLoading validation data...")

    df = pd.read_csv(validation_path)

    # Some FlowCast CSV exports contain duplicate road_id/road_name
    # headers. Keep the first occurrence, matching model inspection.
    duplicate_columns = df.columns[df.columns.duplicated()].tolist()

    if duplicate_columns:
        print(
            "Warning: duplicate CSV headers detected; "
            f"keeping first occurrence: {duplicate_columns}"
        )

        df = df.loc[:, ~df.columns.duplicated()].copy()

    print(f"Validation rows: {len(df):,}")

    if df.empty:
        stop("Validation file is empty.")

    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        stop(
            "Validation data is missing model input columns: "
            f"{missing_features}"
        )

    required_columns = [
        VOLUME_TARGET,
        CLASS_TARGET,
        "road_capacity",
    ]

    for column in required_columns:
        if column not in df.columns:
            stop(f"Required validation column missing: {column}")

    # --------------------------------------------------------
    # VALIDATE CAPACITY
    # --------------------------------------------------------

    capacity = pd.to_numeric(
        df["road_capacity"],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.isfinite(capacity).all():
        stop("road_capacity contains missing or non-finite values.")

    if (capacity <= 0).any():
        stop("road_capacity contains zero or negative values.")

    capacity_check = (
        df.assign(_capacity=capacity)
        .groupby("road_id")["_capacity"]
        .nunique()
    )

    if capacity_check.empty or (capacity_check > 1).any():
        stop(
            "road_capacity is not constant within every road. "
            "The static-capacity assumption needs investigation."
        )

    print("Road capacity: valid and constant within each road.")

    # --------------------------------------------------------
    # VOLUME PREDICTION - INFERENCE ONLY
    # --------------------------------------------------------

    print("\nPredicting validation traffic volume...")

    X_validation = df[features]

    predictions = np.asarray(
        model.predict(X_validation),
        dtype=float,
    ).reshape(-1)

    if len(predictions) != len(df):
        stop(
            f"Prediction row mismatch: {len(predictions)} predictions "
            f"for {len(df)} validation rows."
        )

    if not np.isfinite(predictions).all():
        stop("Model generated NaN or infinite predictions.")

    # Traffic volume cannot be negative.
    predictions = np.maximum(predictions, 0.0)

    actual_volume = pd.to_numeric(
        df[VOLUME_TARGET],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.isfinite(actual_volume).all():
        stop("Future traffic-volume target contains invalid values.")

    positive_actual = actual_volume > 0

    if not positive_actual.any():
        stop("No positive actual volume values available for MAPE.")

    volume_mape = float(
        np.mean(
            np.abs(
                actual_volume[positive_actual]
                - predictions[positive_actual]
            )
            / actual_volume[positive_actual]
        ) * 100
    )

    print(f"Validation volume MAPE: {volume_mape:.2f}%")

    if volume_mape > 30:
        stop(
            "Volume MAPE exceeds 30%. Do not interpret the class score. "
            "Investigate target transformation and model inputs first."
        )

    # --------------------------------------------------------
    # CONVERT PREDICTED VOLUME INTO PRD CLASSES
    # --------------------------------------------------------

    predicted_vc = predictions / (capacity / 2.0)

    if not np.isfinite(predicted_vc).all():
        stop("Predicted V/C ratio contains non-finite values.")

    predicted_classes = to_congestion_class(predicted_vc)

    actual_classes = normalize_labels(df[CLASS_TARGET])

    # --------------------------------------------------------
    # ALL VALIDATION ROWS
    # --------------------------------------------------------

    all_metrics = calculate_metrics(
        actual_classes,
        predicted_classes,
    )

    # --------------------------------------------------------
    # REAL FUTURE TARGET ROWS ONLY
    # --------------------------------------------------------

    real_target_mask, missingness_info = derive_future_missingness(df)

    real_metrics = None

    if real_target_mask is not None and real_target_mask.any():

        real_metrics = calculate_metrics(
            actual_classes[real_target_mask],
            predicted_classes[real_target_mask],
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    all_metrics["per_class"].to_csv(
        output_path / "per_class_metrics_all_rows.csv",
        index=False,
    )

    pd.DataFrame(
        all_metrics["confusion_matrix"],
        index=[f"Actual_{name}" for name in CLASSES],
        columns=[f"Predicted_{name}" for name in CLASSES],
    ).to_csv(
        output_path / "confusion_matrix_all_rows.csv"
    )

    if real_metrics is not None:

        real_metrics["per_class"].to_csv(
            output_path / "per_class_metrics_real_targets.csv",
            index=False,
        )

        pd.DataFrame(
            real_metrics["confusion_matrix"],
            index=[f"Actual_{name}" for name in CLASSES],
            columns=[f"Predicted_{name}" for name in CLASSES],
        ).to_csv(
            output_path / "confusion_matrix_real_targets.csv"
        )

    summary = {
        "experiment": "Direction D - volume forecast to PRD classes",
        "model_file": str(model_path),
        "validation_file": str(validation_path),
        "rows": int(len(df)),
        "volume_mape_percent": volume_mape,
        "all_validation_rows": {
            "macro_f1": all_metrics["macro_f1"],
            "accuracy": all_metrics["accuracy"],
        },
        "real_future_target_rows": (
            {
                "macro_f1": real_metrics["macro_f1"],
                "accuracy": real_metrics["accuracy"],
            }
            if real_metrics is not None
            else None
        ),
        "future_target_missingness": missingness_info,
        "incumbent_hybrid_validation_macro_f1": INCUMBENT_MACRO_F1,
        "difference_vs_incumbent": (
            all_metrics["macro_f1"] - INCUMBENT_MACRO_F1
        ),
        "real_target_difference_vs_incumbent": (
            real_metrics["macro_f1"] - INCUMBENT_MACRO_F1
            if real_metrics is not None
            else None
        ),
        "trained_or_modified_anything": False,
        "test_data_used": False,
        "negative_predictions_clipped_to_zero": True,
        "capacity_source": "road_capacity from current validation row",
        "note": (
            "Validation has been used repeatedly for model selection. "
            "Results are selection-conditioned and potentially optimistic."
        ),
    }

    with open(
        output_path / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DIRECTION D - RESULTS")
    print("=" * 60)

    print(
        f"\nVolume MAPE: {volume_mape:.2f}%"
    )

    print(
        f"All-row Macro-F1: {all_metrics['macro_f1']:.6f}"
    )

    print(
        f"Incumbent hybrid: {INCUMBENT_MACRO_F1:.6f}"
    )

    print(
        "Difference: "
        f"{all_metrics['macro_f1'] - INCUMBENT_MACRO_F1:+.6f}"
    )

    print("\nAll-row per-class metrics:")
    print(all_metrics["per_class"].round(4).to_string(index=False))

    print("\nAll-row confusion matrix:")
    print(
        pd.DataFrame(
            all_metrics["confusion_matrix"],
            index=CLASSES,
            columns=CLASSES,
        )
    )

    print("\nFuture-target missingness check:")
    print(json.dumps(missingness_info, indent=4))

    if real_metrics is not None:

        print(
            "\nReal-target-only Macro-F1: "
            f"{real_metrics['macro_f1']:.6f}"
        )

        print("\nReal-target-only per-class metrics:")
        print(real_metrics["per_class"].round(4).to_string(index=False))

    else:
        print(
            "\nReal-target-only score unavailable. "
            "Future-target missingness could not be established reliably."
        )

    print(f"\nResults saved to: {output_path.resolve()}")
    print("\nEvaluation complete. No model was trained or modified.")


if __name__ == "__main__":
    main()
