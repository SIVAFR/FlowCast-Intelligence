
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore")

# ============================================================
# FLOWCAST - CONGESTION PROBABILITY CALIBRATION EXPERIMENT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "model_ready"
MODEL_DIR = ROOT / "outputs" / "advanced_models_extended" / "models"
BASELINE_REPORT = (
    ROOT / "outputs" / "advanced_models_extended"
    / "advanced_models_report.json"
)

OUTPUT_DIR = ROOT / "outputs" / "congestion_calibration_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["60min", "120min"]

LABELS = [
    "Free-flow",
    "Heavy",
    "Moderate",
    "Severe",
]

TARGET_PREFIX = "target_congestion_level_derived_"

EXCLUDED_COLUMNS = {
    "timestamp",
    "target_timestamp",
    "road_name",
    "road_id.1",
    "road_name.1",
    "vehicle_count",
}

CALIBRATION_FRACTION = 0.20
RANDOM_STATE = 42

# Decision offsets are added to class probabilities.
BIAS_CANDIDATES = np.round(
    np.arange(-0.25, 0.251, 0.025),
    3,
)

COORDINATE_PASSES = 4


# ============================================================
# DATA PREPARATION
# ============================================================

def get_feature_columns(df):
    return [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
        and not column.startswith("target_")
    ]


def sort_chronologically(df):
    if "timestamp" not in df.columns:
        print(
            "WARNING: timestamp column not found. "
            "Using existing CSV row order."
        )
        return df.reset_index(drop=True)

    result = df.copy()
    parsed = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
    )

    if parsed.notna().all():
        result["_experiment_sort_timestamp"] = parsed
        result = result.sort_values(
            "_experiment_sort_timestamp",
            kind="stable",
        )
        result = result.drop(
            columns=["_experiment_sort_timestamp"]
        )

    else:
        print(
            "WARNING: Some timestamps could not be parsed. "
            "Using existing CSV row order."
        )

    return result.reset_index(drop=True)


def load_data(horizon):
    horizon_dir = DATA_DIR / horizon

    train_path = horizon_dir / "train.csv"
    validation_path = horizon_dir / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    train_df = sort_chronologically(train_df)
    validation_df = sort_chronologically(validation_df)

    return train_df, validation_df


# ============================================================
# MODEL AND LABEL MAPPING
# ============================================================

def load_existing_model(horizon):
    model_path = MODEL_DIR / f"best_congestion_{horizon}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Existing model not found: {model_path}"
        )

    pipeline = joblib.load(model_path)

    if not hasattr(pipeline, "predict_proba"):
        raise RuntimeError(
            f"{model_path.name} does not support predict_proba()."
        )

    return pipeline, model_path


def load_label_mapping(horizon, pipeline):
    model = pipeline.named_steps["model"]
    model_classes = np.asarray(model.classes_)

    # XGBoost was trained with integer-encoded labels.
    if np.issubdtype(model_classes.dtype, np.number):
        mapping_path = (
            MODEL_DIR / f"congestion_label_map_{horizon}.json"
        )

        if not mapping_path.exists():
            raise FileNotFoundError(
                f"Encoded model requires label map: {mapping_path}"
            )

        with open(mapping_path, "r", encoding="utf-8") as file:
            raw_mapping = json.load(file)

        index_to_label = {
            int(index): str(label)
            for index, label in raw_mapping.items()
        }

        label_to_index = {
            label: index
            for index, label in index_to_label.items()
        }

        return index_to_label, label_to_index, True

    # Random Forest uses the original string labels.
    index_to_label = {
        index: str(label)
        for index, label in enumerate(model_classes)
    }

    return index_to_label, None, False


def encode_targets(y, label_to_index, encoded):
    if not encoded:
        return y.astype(str).to_numpy()

    unknown = sorted(
        set(y.astype(str).unique()) - set(label_to_index)
    )

    if unknown:
        raise ValueError(
            f"Unknown training labels: {unknown}"
        )

    return (
        y.astype(str)
        .map(label_to_index)
        .to_numpy(dtype=int)
    )


def get_probability_matrix(
    pipeline,
    X,
    index_to_label,
):
    raw_probabilities = pipeline.predict_proba(X)

    model_classes = np.asarray(
        pipeline.named_steps["model"].classes_
    )

    probabilities = np.zeros(
        (len(X), len(LABELS)),
        dtype=float,
    )

    label_to_column = {
        label: index
        for index, label in enumerate(LABELS)
    }

    for probability_column, model_class in enumerate(model_classes):
        if np.issubdtype(model_classes.dtype, np.number):
            label = index_to_label[int(model_class)]
        else:
            label = str(model_class)

        if label not in label_to_column:
            raise ValueError(
                f"Unexpected model class: {label}"
            )

        destination_column = label_to_column[label]

        probabilities[:, destination_column] = (
            raw_probabilities[:, probability_column]
        )

    return probabilities


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS,
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


# ============================================================
# CALIBRATION
# ============================================================

def predict_with_bias(probabilities, biases):
    adjusted = probabilities + np.asarray(biases)
    predicted_indices = np.argmax(adjusted, axis=1)

    return np.asarray(LABELS)[predicted_indices]


def optimize_class_biases(probabilities, y_true):
    biases = np.zeros(len(LABELS), dtype=float)

    best_score = f1_score(
        y_true,
        predict_with_bias(probabilities, biases),
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    print(
        f"Initial calibration Macro-F1: {best_score:.6f}"
    )

    for pass_number in range(COORDINATE_PASSES):
        changes = 0

        for class_index in range(len(LABELS)):
            original_bias = biases[class_index]

            local_best_bias = original_bias
            local_best_score = best_score

            for candidate in BIAS_CANDIDATES:
                trial_biases = biases.copy()
                trial_biases[class_index] = candidate

                predictions = predict_with_bias(
                    probabilities,
                    trial_biases,
                )

                score = f1_score(
                    y_true,
                    predictions,
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )

                if score > local_best_score + 1e-10:
                    local_best_score = score
                    local_best_bias = candidate

            if local_best_bias != original_bias:
                biases[class_index] = local_best_bias
                best_score = local_best_score
                changes += 1

        print(
            f"Calibration pass {pass_number + 1}: "
            f"Macro-F1={best_score:.6f}, "
            f"changed classes={changes}"
        )

        if changes == 0:
            break

    return biases, float(best_score)


# ============================================================
# BASELINE REPORT
# ============================================================

def get_original_baseline(horizon):
    if not BASELINE_REPORT.exists():
        return None

    with open(BASELINE_REPORT, "r", encoding="utf-8") as file:
        report = json.load(file)

    for result in report.get("results", []):
        if (
            result.get("task") == "congestion_classification"
            and result.get("horizon") == horizon
        ):
            winner = result.get("winner")
            model_metrics = result.get(
                "models", {}
            ).get(winner, {})

            return {
                "model": winner,
                "macro_f1": model_metrics.get("f1_macro"),
            }

    return None


# ============================================================
# RUN ONE HORIZON
# ============================================================

def run_experiment(horizon):
    print("\n" + "=" * 70)
    print(f"CONGESTION CALIBRATION: {horizon}")
    print("=" * 70)

    train_df, validation_df = load_data(horizon)

    target_column = TARGET_PREFIX + horizon

    if target_column not in train_df.columns:
        raise KeyError(
            f"Missing target column in train: {target_column}"
        )

    if target_column not in validation_df.columns:
        raise KeyError(
            f"Missing target column in validation: {target_column}"
        )

    features = get_feature_columns(train_df)

    missing_features = sorted(
        set(features) - set(validation_df.columns)
    )

    if missing_features:
        raise ValueError(
            f"Validation is missing features: {missing_features}"
        )

    train_df = train_df.dropna(
        subset=[target_column]
    ).reset_index(drop=True)

    validation_df = validation_df.dropna(
        subset=[target_column]
    ).reset_index(drop=True)

    y_train_all = train_df[target_column].astype(str)
    y_validation = validation_df[target_column].astype(str).to_numpy()

    if set(y_train_all.unique()) != set(LABELS):
        raise ValueError(
            "Training data does not contain exactly the expected "
            f"four classes. Found: {sorted(y_train_all.unique())}"
        )

    if set(y_validation) != set(LABELS):
        raise ValueError(
            "Validation data does not contain exactly the expected "
            f"four classes. Found: {sorted(set(y_validation))}"
        )

    split_index = int(
        len(train_df) * (1 - CALIBRATION_FRACTION)
    )

    if split_index <= 0 or split_index >= len(train_df):
        raise ValueError("Invalid chronological calibration split.")

    fit_df = train_df.iloc[:split_index].copy()
    calibration_df = train_df.iloc[split_index:].copy()

    print(f"Training rows: {len(fit_df):,}")
    print(f"Calibration rows: {len(calibration_df):,}")
    print(f"Validation rows: {len(validation_df):,}")

    print("\nTraining class distribution:")
    print(
        fit_df[target_column]
        .astype(str)
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    # Load existing winning model and preserve its hyperparameters.
    original_pipeline, original_model_path = (
        load_existing_model(horizon)
    )

    index_to_label, label_to_index, encoded = (
        load_label_mapping(horizon, original_pipeline)
    )

    # Clone ensures the original saved model is not modified.
    experiment_pipeline = clone(original_pipeline)

    X_fit = fit_df[features]
    X_calibration = calibration_df[features]
    X_validation = validation_df[features]

    y_fit = encode_targets(
        fit_df[target_column],
        label_to_index,
        encoded,
    )

    y_calibration = (
        calibration_df[target_column]
        .astype(str)
        .to_numpy()
    )

    print("\nFitting experiment model...")
    experiment_pipeline.fit(X_fit, y_fit)

    # --------------------------------------------------------
    # CALIBRATION SECTION
    # --------------------------------------------------------

    calibration_probabilities = get_probability_matrix(
        experiment_pipeline,
        X_calibration,
        index_to_label,
    )

    calibration_baseline_predictions = predict_with_bias(
        calibration_probabilities,
        np.zeros(len(LABELS)),
    )

    calibration_baseline_score = f1_score(
        y_calibration,
        calibration_baseline_predictions,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    biases, calibrated_training_score = optimize_class_biases(
        calibration_probabilities,
        y_calibration,
    )

    # --------------------------------------------------------
    # VALIDATION SECTION - ONE FINAL EVALUATION
    # --------------------------------------------------------

    validation_probabilities = get_probability_matrix(
        experiment_pipeline,
        X_validation,
        index_to_label,
    )

    validation_uncalibrated_predictions = predict_with_bias(
        validation_probabilities,
        np.zeros(len(LABELS)),
    )

    validation_calibrated_predictions = predict_with_bias(
        validation_probabilities,
        biases,
    )

    uncalibrated_metrics = calculate_metrics(
        y_validation,
        validation_uncalibrated_predictions,
    )

    calibrated_metrics = calculate_metrics(
        y_validation,
        validation_calibrated_predictions,
    )

    original_baseline = get_original_baseline(horizon)

    print("\n" + "-" * 60)
    print("VALIDATION RESULTS")
    print("-" * 60)

    print(
        "Same-fit uncalibrated Macro-F1:",
        round(uncalibrated_metrics["f1_macro"], 6),
    )

    print(
        "Calibrated Macro-F1:",
        round(calibrated_metrics["f1_macro"], 6),
    )

    if original_baseline:
        print(
            "Original full-training baseline:",
            original_baseline["model"],
            round(original_baseline["macro_f1"], 6),
        )

    print("\nClass decision offsets:")
    for label, bias in zip(LABELS, biases):
        print(f"  {label}: {bias:+.3f}")

    print("\nCalibrated classification report:")
    print(
        classification_report(
            y_validation,
            validation_calibrated_predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    print("Calibrated confusion matrix:")
    print(
        confusion_matrix(
            y_validation,
            validation_calibrated_predictions,
            labels=LABELS,
        )
    )

    # --------------------------------------------------------
    # SAVE NEW OUTPUTS ONLY
    # --------------------------------------------------------

    horizon_output = OUTPUT_DIR / horizon
    horizon_output.mkdir(parents=True, exist_ok=True)

    candidate_model_path = (
        horizon_output / f"calibrated_candidate_{horizon}.joblib"
    )

    joblib.dump(
        experiment_pipeline,
        candidate_model_path,
    )

    result = {
        "experiment": "congestion_probability_calibration",
        "horizon": horizon,
        "target": target_column,
        "classes": LABELS,
        "original_model_path": str(original_model_path),
        "candidate_model_path": str(candidate_model_path),
        "training_rows": len(fit_df),
        "calibration_rows": len(calibration_df),
        "validation_rows": len(validation_df),
        "calibration_fraction": CALIBRATION_FRACTION,
        "calibration_baseline_macro_f1": float(
            calibration_baseline_score
        ),
        "calibration_optimized_macro_f1": float(
            calibrated_training_score
        ),
        "class_biases": {
            label: float(bias)
            for label, bias in zip(LABELS, biases)
        },
        "same_fit_uncalibrated_validation": uncalibrated_metrics,
        "calibrated_validation": calibrated_metrics,
        "original_full_training_baseline": original_baseline,
        "prd_target_macro_f1": 0.80,
        "prd_target_met": (
            calibrated_metrics["f1_macro"] >= 0.80
        ),
        "test_data_used": False,
    }

    result_path = horizon_output / "experiment_results.json"

    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    # Save validation predictions for later audit.
    predictions_df = pd.DataFrame({
        "actual": y_validation,
        "uncalibrated_prediction": (
            validation_uncalibrated_predictions
        ),
        "calibrated_prediction": (
            validation_calibrated_predictions
        ),
    })

    predictions_df.to_csv(
        horizon_output / "validation_predictions.csv",
        index=False,
    )

    print("\nSaved experiment results:", result_path)
    print("Saved candidate model:", candidate_model_path)

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    all_results = []

    for horizon in HORIZONS:
        result = run_experiment(horizon)
        all_results.append(result)

    summary = []

    for result in all_results:
        summary.append({
            "horizon": result["horizon"],
            "same_fit_uncalibrated_f1": (
                result["same_fit_uncalibrated_validation"]["f1_macro"]
            ),
            "calibrated_f1": (
                result["calibrated_validation"]["f1_macro"]
            ),
            "original_baseline_f1": (
                result["original_full_training_baseline"]["macro_f1"]
                if result["original_full_training_baseline"]
                else None
            ),
            "prd_target": 0.80,
            "prd_target_met": result["prd_target_met"],
        })

    summary_df = pd.DataFrame(summary)

    summary_path = OUTPUT_DIR / "experiment_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("\nSummary saved:", summary_path)


if __name__ == "__main__":
    main()
