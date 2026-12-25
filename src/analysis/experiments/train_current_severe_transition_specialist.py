
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


# ============================================================
# FLOWCAST - CURRENT SEVERE TRANSITION SPECIALIST
#
# Binary task:
#   1 = Current Severe -> Future Severe
#   0 = Current Severe -> Future Heavy
#
# Train: training split only
# Evaluate: validation split only
#
# No final test data.
# No existing model modification.
# No validation threshold tuning.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready" / "30min"

TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "severe_transition_specialist_experiment_01"
)

MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

CURRENT_CLASS = "congestion_level_derived"
FUTURE_CLASS = "target_congestion_level_derived_30min"

RANDOM_SEED = 42

# Use the same five hours investigated in the previous
# diagnostic, so this experiment has a clearly defined scope.
HOURS = [7, 8, 9, 17, 18]

# Conservative first experiment: numeric traffic features only.
FEATURES = [
    "hour",
    "minute",
    "hour_sin",
    "hour_cos",
    "traffic_volume",
    "avg_speed",
    "occupancy",
    "travel_time",
    "accident_count",
    "signal_timing",
    "road_capacity",
    "temperature",
    "rainfall",
    "visibility",
    "vehicle_share_2W",
    "vehicle_share_Car",
    "vehicle_share_HCV",
    "vehicle_share_LCV",
    "volume_capacity_ratio",
]


def normalize_class(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
    )


def load_data(path, name):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} data: {path}"
        )

    df = pd.read_csv(path, low_memory=False)

    required = [
        CURRENT_CLASS,
        FUTURE_CLASS,
        "timestamp",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["analysis_hour"] = df["timestamp"].dt.hour

    df["current_normalized"] = normalize_class(
        df[CURRENT_CLASS]
    )

    df["future_normalized"] = normalize_class(
        df[FUTURE_CLASS]
    )

    return df


def prepare_subset(df, split_name, feature_columns):
    subset = df[
        (df["current_normalized"] == "severe")
        & (
            df["future_normalized"].isin(
                ["heavy", "severe"]
            )
        )
        & (df["analysis_hour"].isin(HOURS))
    ].copy()

    # Positive = future Severe.
    # Negative = future Heavy.
    subset["binary_target"] = (
        subset["future_normalized"] == "severe"
    ).astype(int)

    X = subset[feature_columns].copy()

    for column in feature_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return subset, X, subset["binary_target"]


def main():
    print("=" * 72)
    print("FLOWCAST - CURRENT SEVERE TRANSITION SPECIALIST")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    train = load_data(TRAIN_PATH, "TRAIN")
    validation = load_data(
        VALIDATION_PATH,
        "VALIDATION"
    )

    # Do not silently discard missing expected features.
    missing_features = [
        col for col in FEATURES
        if col not in train.columns
        or col not in validation.columns
    ]

    if missing_features:
        raise ValueError(
            "Expected specialist features are missing. "
            "No training performed.\n"
            f"Missing: {missing_features}"
        )

    train_subset, X_train, y_train = prepare_subset(
        train,
        "train",
        FEATURES
    )

    validation_subset, X_validation, y_validation = (
        prepare_subset(
            validation,
            "validation",
            FEATURES
        )
    )

    print("\n===== DATASET SIZES =====")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")

    print("\n===== TRAINING CLASS COUNTS =====")
    print(y_train.value_counts().sort_index())

    print("\n===== VALIDATION CLASS COUNTS =====")
    print(y_validation.value_counts().sort_index())

    if y_train.nunique() != 2:
        raise ValueError(
            "Training subset does not contain both classes."
        )

    if y_validation.nunique() != 2:
        raise ValueError(
            "Validation subset does not contain both classes."
        )

    if len(X_train) < 100 or len(X_validation) < 30:
        raise ValueError(
            "Insufficient samples for this experiment."
        )

    # Drop features that are completely missing in training.
    usable_features = [
        col for col in FEATURES
        if X_train[col].notna().any()
    ]

    X_train = X_train[usable_features]
    X_validation = X_validation[usable_features]

    # Use training medians only. Never fit preprocessing on validation.
    medians = X_train.median()

    X_train = X_train.fillna(medians)
    X_validation = X_validation.fillna(medians)

    if X_train.isna().any().any():
        raise ValueError(
            "Training still contains missing values."
        )

    if X_validation.isna().any().any():
        raise ValueError(
            "Validation still contains missing values."
        )

    print("\n===== FEATURES =====")
    print(f"Feature count: {len(usable_features)}")
    print(usable_features)

    # Class weighting is calculated from training data only.
    class_counts = y_train.value_counts()

    class_weights = [
        1.0,
        float(class_counts[0] / class_counts[1])
    ]

    model = CatBoostClassifier(
        iterations=900,
        depth=6,
        learning_rate=0.035,
        loss_function="Logloss",
        eval_metric="AUC",
        class_weights=class_weights,
        random_seed=RANDOM_SEED,
        verbose=100,
        allow_writing_files=False,
        thread_count=-1,
    )

    print("\n===== TRAINING SPECIALIST =====")

    # No validation early stopping or threshold optimization.
    # Validation is reserved for evaluation.
    model.fit(
        X_train,
        y_train
    )

    model_path = MODEL_DIR / (
        "current_severe_transition_specialist.cbm"
    )

    model.save_model(str(model_path))

    # Fixed probability threshold: 0.50.
    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    print("\n===== VALIDATION RESULTS =====")

    print(
        "Accuracy:",
        round(
            accuracy_score(
                y_validation,
                predictions
            ),
            6
        )
    )

    print(
        "Binary Macro-F1:",
        round(
            f1_score(
                y_validation,
                predictions,
                average="macro"
            ),
            6
        )
    )

    print(
        "Severe F1:",
        round(
            f1_score(
                y_validation,
                predictions,
                pos_label=1
            ),
            6
        )
    )

    print(
        "ROC-AUC:",
        round(
            roc_auc_score(
                y_validation,
                probabilities
            ),
            6
        )
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_validation,
            predictions,
            labels=[0, 1],
            target_names=[
                "Future Heavy",
                "Future Severe"
            ],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        )
    )

    # Preserve validation predictions with identifying columns
    # where available, to support a later safe comparison.
    identity_columns = [
        col for col in [
            "road_id",
            "timestamp",
            "target_timestamp",
            "analysis_hour",
            CURRENT_CLASS,
            FUTURE_CLASS,
        ]
        if col in validation_subset.columns
    ]

    prediction_output = (
        validation_subset[identity_columns].copy()
    )

    prediction_output["actual_binary"] = (
        y_validation.to_numpy()
    )

    prediction_output["specialist_probability_severe"] = (
        probabilities
    )

    prediction_output["specialist_prediction"] = (
        predictions
    )

    prediction_output.to_csv(
        PREDICTION_DIR / "validation_predictions.csv",
        index=False
    )

    importance = pd.DataFrame({
        "feature": usable_features,
        "importance": model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    summary = {
        "experiment": "current_severe_transition_specialist",
        "target": "future Severe versus future Heavy",
        "hours": HOURS,
        "features": usable_features,
        "training_samples": int(len(X_train)),
        "validation_samples": int(len(X_validation)),
        "threshold": 0.50,
        "binary_macro_f1": float(
            f1_score(
                y_validation,
                predictions,
                average="macro"
            )
        ),
        "severe_f1": float(
            f1_score(
                y_validation,
                predictions,
                pos_label=1
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_validation,
                probabilities
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        ).tolist(),
        "class_weights": class_weights,
        "random_seed": RANDOM_SEED,
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n===== SAVED ARTIFACTS =====")
    print(f"Model: {model_path}")
    print(
        f"Predictions: "
        f"{PREDICTION_DIR / 'validation_predictions.csv'}"
    )
    print(
        f"Feature importance: "
        f"{OUTPUT_DIR / 'feature_importance.csv'}"
    )
    print(
        f"Summary: "
        f"{OUTPUT_DIR / 'experiment_summary.json'}"
    )

    print("\nExperiment completed.")
    print("Existing models were not modified.")
    print("Final test data was not accessed.")


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )
    main()
