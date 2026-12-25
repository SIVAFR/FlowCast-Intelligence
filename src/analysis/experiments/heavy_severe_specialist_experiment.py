import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/model_ready/30min"
TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

ORDINAL_DIR = ROOT / "outputs/ordinal_congestion_v2/models"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_congestion_30min.joblib"
)

OUTPUT_DIR = ROOT / "outputs/congestion_heavy_severe_specialist"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_congestion_level_derived_30min"

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]

CLASS_TO_ID = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}


def macro_f1(y_true, predictions):
    return f1_score(
        y_true,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )


def cumulative_to_class(q):
    q = np.minimum.accumulate(q, axis=1)

    probabilities = np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])

    probabilities = np.clip(probabilities, 0, 1)

    probabilities /= np.maximum(
        probabilities.sum(axis=1, keepdims=True),
        1e-12,
    )

    return probabilities


def prepare_catboost_features(data, feature_names, cat_indices):
    missing = set(feature_names) - set(data.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = data[feature_names].copy()

    for index in cat_indices:
        column = feature_names[index]

        X[column] = (
            X[column]
            .where(X[column].notna(), "__MISSING__")
            .astype(str)
        )

    return X


def main():

    print("=" * 70)
    print("FLOWCAST - HEAVY VS SEVERE SPECIALIST")
    print("=" * 70)

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    y_train = train[TARGET].map(CLASS_TO_ID)
    y_validation = validation[TARGET].map(CLASS_TO_ID)

    if y_train.isna().any() or y_validation.isna().any():
        raise ValueError("Unknown or missing congestion labels.")

    y_train = y_train.to_numpy(dtype=int)
    y_validation = y_validation.to_numpy(dtype=int)

    # --------------------------------------------------
    # 1. LOAD EXISTING CATBOOST MODEL AND FEATURES
    # --------------------------------------------------

    print("\nLoading existing CatBoost model...")

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(CATBOOST_PATH))

    feature_names = list(cat_model.feature_names_)
    cat_indices = cat_model.get_cat_feature_indices()

    X_train = prepare_catboost_features(
        train, feature_names, cat_indices
    )

    X_validation = prepare_catboost_features(
        validation, feature_names, cat_indices
    )

    # --------------------------------------------------
    # 2. TRAIN HEAVY-SEVERE SPECIALIST
    # --------------------------------------------------

    print("\nPreparing specialist training data...")

    train_mask = np.isin(y_train, [2, 3])
    validation_mask = np.isin(y_validation, [2, 3])

    X_train_specialist = X_train.loc[train_mask]
    X_validation_specialist = X_validation.loc[validation_mask]

    y_train_specialist = (
        y_train[train_mask] == 3
    ).astype(int)

    y_validation_specialist = (
        y_validation[validation_mask] == 3
    ).astype(int)

    print("Training Heavy examples:",
          int((y_train[train_mask] == 2).sum()))

    print("Training Severe examples:",
          int((y_train[train_mask] == 3).sum()))

    print("Validation Heavy/Severe examples:",
          int(validation_mask.sum()))

    print("\nTraining specialist model...")

    specialist = CatBoostClassifier(
        iterations=1800,
        learning_rate=0.03,
        depth=7,
        loss_function="Logloss",
        eval_metric="Logloss",
        l2_leaf_reg=5,
        random_strength=0.5,
        random_seed=42,
        verbose=200,
        allow_writing_files=False,
        thread_count=-1,
    )

    specialist.fit(
        X_train_specialist,
        y_train_specialist,
        cat_features=cat_indices,
        eval_set=(
            X_validation_specialist,
            y_validation_specialist,
        ),
        early_stopping_rounds=150,
        use_best_model=True,
    )

    specialist.save_model(
        str(OUTPUT_DIR / "heavy_severe_specialist.cbm")
    )

    # --------------------------------------------------
    # 3. GET EXISTING CATBOOST PROBABILITIES
    # --------------------------------------------------

    print("\nGenerating existing CatBoost probabilities...")

    raw_cat = cat_model.predict_proba(X_validation)

    cat_probabilities = np.zeros(
        (len(validation), 4),
        dtype=float,
    )

    for index, class_id in enumerate(cat_model.classes_):
        cat_probabilities[:, int(class_id)] = raw_cat[:, index]

    # --------------------------------------------------
    # 4. GET EXISTING ORDINAL XGBOOST PROBABILITIES
    # --------------------------------------------------

    print("\nGenerating ordinal XGBoost probabilities...")

    base_model = joblib.load(BASE_MODEL_PATH)
    feature_names_xgb = list(base_model.feature_names_in_)

    X_xgb = validation[feature_names_xgb]

    preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    X_transformed = preprocessor.transform(X_xgb)

    cumulative = []

    for threshold in [1, 2, 3]:

        model = joblib.load(
            ORDINAL_DIR / f"ordinal_model_ge_{threshold}.joblib"
        )

        cumulative.append(
            model.predict_proba(X_transformed)[:, 1]
        )

    ordinal_probabilities = cumulative_to_class(
        np.column_stack(cumulative)
    )

    # --------------------------------------------------
    # 5. RECREATE CURRENT BEST 60/40 ENSEMBLE
    # --------------------------------------------------

    print("\nRecreating existing 60/40 ensemble...")

    baseline_probabilities = (
        0.60 * cat_probabilities
        + 0.40 * ordinal_probabilities
    )

    baseline_predictions = np.argmax(
        baseline_probabilities,
        axis=1,
    )

    baseline_score = macro_f1(
        y_validation,
        baseline_predictions,
    )

    # --------------------------------------------------
    # 6. SPECIALIST PROBABILITIES
    # --------------------------------------------------

    print("\nApplying Heavy-Severe specialist...")

    specialist_raw = specialist.predict_proba(X_validation)

    specialist_classes = [
        int(value) for value in specialist.classes_
    ]

    severe_index = specialist_classes.index(1)

    severe_probability = specialist_raw[:, severe_index]

    # Preserve the existing combined Heavy + Severe mass.
    # Only redistribute that mass using specialist probabilities.

    adjusted_probabilities = baseline_probabilities.copy()

    heavy_severe_mass = (
        baseline_probabilities[:, 2]
        + baseline_probabilities[:, 3]
    )

    adjusted_probabilities[:, 2] = (
        heavy_severe_mass * (1 - severe_probability)
    )

    adjusted_probabilities[:, 3] = (
        heavy_severe_mass * severe_probability
    )

    adjusted_predictions = np.argmax(
        adjusted_probabilities,
        axis=1,
    )

    adjusted_score = macro_f1(
        y_validation,
        adjusted_predictions,
    )

    # --------------------------------------------------
    # 7. RESULTS
    # --------------------------------------------------

    specialist_auc = roc_auc_score(
        y_validation[validation_mask] == 3,
        severe_probability[validation_mask],
    )

    improvement = adjusted_score - baseline_score

    print("\n" + "=" * 70)
    print("SPECIALIST EXPERIMENT RESULTS")
    print("=" * 70)

    print("Existing ensemble Macro-F1:",
          round(baseline_score, 6))

    print("Specialist ensemble Macro-F1:",
          round(adjusted_score, 6))

    print("Improvement:",
          round(improvement, 6))

    print("Heavy-Severe specialist ROC-AUC:",
          round(specialist_auc, 6))

    print("\nAdjusted classification report:")

    print(
        classification_report(
            y_validation,
            adjusted_predictions,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("\nAdjusted confusion matrix:")

    print(
        confusion_matrix(
            y_validation,
            adjusted_predictions,
            labels=[0, 1, 2, 3],
        )
    )

    # --------------------------------------------------
    # 8. SAVE EXPERIMENT RESULTS
    # --------------------------------------------------

    comparison = pd.DataFrame({
        "actual": y_validation,
        "baseline_prediction": baseline_predictions,
        "specialist_prediction": adjusted_predictions,
        "specialist_severe_probability": severe_probability,
    })

    comparison.to_csv(
        OUTPUT_DIR / "specialist_predictions.csv",
        index=False,
    )

    np.save(
        OUTPUT_DIR / "specialist_adjusted_probabilities.npy",
        adjusted_probabilities,
    )

    summary = {
        "experiment": "Heavy-Severe binary specialist",
        "baseline_macro_f1": float(baseline_score),
        "specialist_macro_f1": float(adjusted_score),
        "improvement": float(improvement),
        "specialist_pairwise_roc_auc": float(specialist_auc),
        "target": 0.80,
        "target_reached": bool(adjusted_score >= 0.80),
        "baseline_ensemble_weights": {
            "catboost": 0.60,
            "ordinal_xgboost": 0.40,
        },
        "test_set_used": False,
        "original_models_modified": False,
    }

    with open(
        OUTPUT_DIR / "specialist_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nFINAL SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()