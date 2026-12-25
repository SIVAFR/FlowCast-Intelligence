
import json
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)


# ============================================================
# FLOWCAST - FINAL CATBOOST CONGESTION ATTEMPT
# TRAINING + VALIDATION ONLY
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"
OUTPUT_DIR = ROOT / "outputs" / "catboost_final_attempt"
MODEL_DIR = OUTPUT_DIR / "models"

HORIZONS = ["30min", "60min", "90min", "120min"]

CLASS_NAMES = [
    "Free-flow",
    "Moderate",
    "Heavy",
    "Severe",
]

CLASS_TO_INT = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

INT_TO_CLASS = {
    index: name
    for name, index in CLASS_TO_INT.items()
}

CAT_FEATURES = [
    "road_id",
    "weather_station_id",
    "weather_condition",
    "congestion_level_derived",
]

EXCLUDED_COLUMNS = {
    "timestamp",
    "target_timestamp",
    "road_name",
    "road_id.1",
    "road_name.1",
    "vehicle_count",
}

# Existing best validation Macro-F1 scores.
PREVIOUS_BEST = {
    "30min": 0.7661,
    "60min": 0.7613,
    "90min": 0.7638,
    "120min": 0.7620,
}

PRD_MACRO_F1_TARGET = 0.80

# Four controlled candidates.
CANDIDATES = [
    {
        "name": "baseline_depth6",
        "depth": 6,
        "auto_class_weights": None,
    },
    {
        "name": "baseline_depth8",
        "depth": 8,
        "auto_class_weights": None,
    },
    {
        "name": "sqrt_balanced_depth7",
        "depth": 7,
        "auto_class_weights": "SqrtBalanced",
    },
    {
        "name": "balanced_depth7",
        "depth": 7,
        "auto_class_weights": "Balanced",
    },
]


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_horizon_data(horizon):

    horizon_dir = DATA_DIR / horizon

    train_path = horizon_dir / "train.csv"
    validation_path = horizon_dir / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    target_column = (
        f"target_congestion_level_derived_{horizon}"
    )

    if target_column not in train_df.columns:
        raise ValueError(
            f"Missing target column: {target_column}"
        )

    if target_column not in validation_df.columns:
        raise ValueError(
            f"Missing validation target: {target_column}"
        )

    feature_columns = [
        column
        for column in train_df.columns
        if column not in EXCLUDED_COLUMNS
        and not column.startswith("target_")
    ]

    missing_features = [
        column
        for column in feature_columns
        if column not in validation_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Validation missing features: {missing_features}"
        )

    if not feature_columns:
        raise ValueError("No input features found.")

    categorical_features = [
        column
        for column in CAT_FEATURES
        if column in feature_columns
    ]

    X_train = train_df[feature_columns].copy()
    X_validation = validation_df[feature_columns].copy()

    for column in categorical_features:

        X_train[column] = (
            X_train[column]
            .where(X_train[column].notna(), "__MISSING__")
            .astype(str)
        )

        X_validation[column] = (
            X_validation[column]
            .where(X_validation[column].notna(), "__MISSING__")
            .astype(str)
        )

    y_train_raw = train_df[target_column].astype(str)
    y_validation_raw = validation_df[target_column].astype(str)

    unknown_train = set(y_train_raw.unique()) - set(CLASS_TO_INT)
    unknown_validation = (
        set(y_validation_raw.unique()) - set(CLASS_TO_INT)
    )

    if unknown_train or unknown_validation:
        raise ValueError(
            f"Unexpected labels. Train={unknown_train}, "
            f"Validation={unknown_validation}"
        )

    y_train = y_train_raw.map(CLASS_TO_INT).to_numpy()
    y_validation = (
        y_validation_raw.map(CLASS_TO_INT).to_numpy()
    )

    if len(np.unique(y_train)) != 4:
        raise ValueError(
            "Training data does not contain all four classes."
        )

    if len(np.unique(y_validation)) != 4:
        raise ValueError(
            "Validation data does not contain all four classes."
        )

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Categorical features: {categorical_features}")

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        categorical_features,
    )


# ============================================================
# 2. EVALUATE MODEL
# ============================================================

def evaluate_model(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                labels=[0, 1, 2, 3],
                zero_division=0,
            )
        ),

        "ordinal_mae": float(
            np.mean(np.abs(y_true - y_pred))
        ),

        "within_one_class_accuracy": float(
            np.mean(np.abs(y_true - y_pred) <= 1)
        ),

        "quadratic_weighted_kappa": float(
            cohen_kappa_score(
                y_true,
                y_pred,
                labels=[0, 1, 2, 3],
                weights="quadratic",
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3],
        ).tolist(),
    }


# ============================================================
# 3. TRAIN CANDIDATE
# ============================================================

def train_candidate(
    candidate,
    X_train,
    X_validation,
    y_train,
    y_validation,
    categorical_features,
    horizon,
):

    print(f"\nCandidate: {candidate['name']}")

    params = {
        "iterations": 1800,
        "learning_rate": 0.03,
        "depth": candidate["depth"],
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "l2_leaf_reg": 5,
        "random_strength": 0.5,
        "random_seed": 42,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": -1,
    }

    if candidate["auto_class_weights"] is not None:
        params["auto_class_weights"] = (
            candidate["auto_class_weights"]
        )

    model = CatBoostClassifier(**params)

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=150,
        use_best_model=True,
        verbose=False,
    )

    predictions = model.predict(
        X_validation
    ).reshape(-1).astype(int)

    metrics = evaluate_model(
        y_validation,
        predictions,
    )

    metrics["candidate"] = candidate["name"]
    metrics["best_iteration"] = int(
        model.get_best_iteration()
    )

    print(
        f"Validation Macro-F1: {metrics['macro_f1']:.4f}"
    )

    print(
        f"Validation Accuracy: {metrics['accuracy']:.4f}"
    )

    print(
        f"Best iteration: {metrics['best_iteration']}"
    )

    model_path = (
        MODEL_DIR
        / horizon
        / f"{candidate['name']}.cbm"
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_model(str(model_path))

    return metrics, predictions


# ============================================================
# 4. RUN ONE HORIZON
# ============================================================

def run_horizon(horizon):

    print("\n" + "=" * 70)
    print(f"CATBOOST FINAL ATTEMPT: {horizon}")
    print("=" * 70)

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        categorical_features,
    ) = load_horizon_data(horizon)

    candidate_results = []
    candidate_predictions = {}

    for candidate in CANDIDATES:

        metrics, predictions = train_candidate(
            candidate,
            X_train,
            X_validation,
            y_train,
            y_validation,
            categorical_features,
            horizon,
        )

        candidate_results.append(metrics)

        candidate_predictions[
            candidate["name"]
        ] = predictions

    # Select exclusively by validation Macro-F1.
    candidate_results.sort(
        key=lambda result: result["macro_f1"],
        reverse=True,
    )

    best = candidate_results[0]

    best_name = best["candidate"]

    best_predictions = candidate_predictions[best_name]

    best_model_path = (
        MODEL_DIR
        / horizon
        / f"{best_name}.cbm"
    )

    # Store the selected model separately.
    selected_model_path = (
        MODEL_DIR
        / horizon
        / "selected_best_model.cbm"
    )

    selected_model_path.write_bytes(
        best_model_path.read_bytes()
    )

    best["horizon"] = horizon

    best["previous_best_macro_f1"] = (
        PREVIOUS_BEST[horizon]
    )

    best["macro_f1_change"] = (
        best["macro_f1"] - PREVIOUS_BEST[horizon]
    )

    best["prd_target"] = PRD_MACRO_F1_TARGET

    best["prd_target_met"] = (
        best["macro_f1"] >= PRD_MACRO_F1_TARGET
    )

    best["previous_best_beaten"] = (
        best["macro_f1"] > PREVIOUS_BEST[horizon]
    )

    best["class_names"] = CLASS_NAMES

    best["confusion_matrix"] = confusion_matrix(
        y_validation,
        best_predictions,
        labels=[0, 1, 2, 3],
    ).tolist()

    print("\nBEST VALIDATION CANDIDATE")
    print("-" * 50)

    print(f"Model: {best_name}")
    print(f"Macro-F1: {best['macro_f1']:.4f}")
    print(f"Previous best: {PREVIOUS_BEST[horizon]:.4f}")
    print(f"PRD target: {PRD_MACRO_F1_TARGET:.2f}")
    print(f"PRD target met: {best['prd_target_met']}")
    print(
        f"Previous best beaten: "
        f"{best['previous_best_beaten']}"
    )

    print("\nCandidate ranking:")

    for result in candidate_results:
        print(
            f"{result['candidate']}: "
            f"Macro-F1={result['macro_f1']:.4f}"
        )

    best["all_candidate_results"] = candidate_results

    return best


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FLOWCAST - FINAL CATBOOST CONGESTION ATTEMPT")
    print("TRAINING + VALIDATION ONLY")
    print("FROZEN TEST DATA WILL NOT BE ACCESSED")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for horizon in HORIZONS:

        result = run_horizon(horizon)

        results.append(result)

    summary_rows = []

    for result in results:

        summary_rows.append({
            "horizon": result["horizon"],
            "selected_model": result["candidate"],
            "macro_f1": result["macro_f1"],
            "previous_best": result["previous_best_macro_f1"],
            "macro_f1_change": result["macro_f1_change"],
            "accuracy": result["accuracy"],
            "balanced_accuracy": result["balanced_accuracy"],
            "ordinal_mae": result["ordinal_mae"],
            "within_one_class_accuracy": (
                result["within_one_class_accuracy"]
            ),
            "quadratic_weighted_kappa": (
                result["quadratic_weighted_kappa"]
            ),
            "prd_target_met": result["prd_target_met"],
            "previous_best_beaten": (
                result["previous_best_beaten"]
            ),
        })

    comparison = pd.DataFrame(summary_rows)

    comparison_path = (
        OUTPUT_DIR / "catboost_final_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    report_path = (
        OUTPUT_DIR / "catboost_final_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            default=str,
        )

    print("\n" + "=" * 70)
    print("FINAL CATBOOST COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(index=False)
    )

    print(f"\nReport saved: {report_path}")
    print(f"Comparison saved: {comparison_path}")
    print(f"Models saved: {MODEL_DIR}")

    print("\nExperiment completed.")
    print("Frozen test data was not accessed.")


if __name__ == "__main__":
    main()
