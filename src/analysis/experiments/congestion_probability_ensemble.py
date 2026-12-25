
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
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/model_ready/30min/validation.csv"

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

ORDINAL_DIR = ROOT / "outputs/ordinal_congestion_v2/models"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/best_congestion_30min.joblib"
)

OUTPUT_DIR = ROOT / "outputs/congestion_probability_ensemble"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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


def main():

    print("=" * 65)
    print("FLOWCAST - CATBOOST + ORDINAL XGBOOST ENSEMBLE")
    print("=" * 65)

    data = pd.read_csv(DATA_PATH)

    y = data[
        "target_congestion_level_derived_30min"
    ].map(CLASS_TO_ID).to_numpy()

    if pd.isna(y).any():
        raise ValueError("Unknown or missing target labels.")

    y = y.astype(int)

    # --------------------------------------------------
    # 1. LOAD CATBOOST MODEL
    # --------------------------------------------------

    print("\nLoading CatBoost...")

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(CATBOOST_PATH))

    cat_features = list(cat_model.feature_names_)

    missing = set(cat_features) - set(data.columns)

    if missing:
        raise ValueError(f"Missing CatBoost features: {missing}")

    X_cat = data[cat_features].copy()

    cat_indices = cat_model.get_cat_feature_indices()

    for index in cat_indices:
        column = cat_features[index]
        X_cat[column] = (
            X_cat[column]
            .where(X_cat[column].notna(), "__MISSING__")
            .astype(str)
        )

    cat_probabilities_raw = cat_model.predict_proba(X_cat)

    cat_class_order = [int(value) for value in cat_model.classes_]

    cat_probabilities = np.zeros(
        (len(data), 4),
        dtype=float,
    )

    for column_index, class_id in enumerate(cat_class_order):
        cat_probabilities[:, class_id] = (
            cat_probabilities_raw[:, column_index]
        )

    cat_predictions = np.argmax(cat_probabilities, axis=1)
    cat_score = macro_f1(y, cat_predictions)

    print("CatBoost Macro-F1:", round(cat_score, 5))

    # --------------------------------------------------
    # 2. LOAD ORDINAL XGBOOST MODELS
    # --------------------------------------------------

    print("\nLoading ordinal XGBoost...")

    base_model = joblib.load(BASE_MODEL_PATH)
    feature_names = list(base_model.feature_names_in_)

    missing = set(feature_names) - set(data.columns)

    if missing:
        raise ValueError(f"Missing ordinal features: {missing}")

    X = data[feature_names]

    preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    X_transformed = preprocessor.transform(X)

    cumulative_probabilities = []

    for threshold in [1, 2, 3]:

        model = joblib.load(
            ORDINAL_DIR / f"ordinal_model_ge_{threshold}.joblib"
        )

        probability = model.predict_proba(
            X_transformed
        )[:, 1]

        cumulative_probabilities.append(probability)

    q = np.column_stack(cumulative_probabilities)

    ordinal_probabilities = cumulative_to_class(q)

    ordinal_predictions = np.argmax(
        ordinal_probabilities,
        axis=1,
    )

    ordinal_score = macro_f1(y, ordinal_predictions)

    print("Ordinal XGBoost Macro-F1:", round(ordinal_score, 5))

    # --------------------------------------------------
    # 3. TEST PROBABILITY BLENDS
    # --------------------------------------------------

    print("\nTesting probability combinations...")

    results = []

    best_score = -1
    best_weight = None
    best_predictions = None

    for cat_weight in np.arange(0, 1.01, 0.10):

        xgb_weight = 1.0 - cat_weight

        blended = (
            cat_weight * cat_probabilities
            + xgb_weight * ordinal_probabilities
        )

        predictions = np.argmax(blended, axis=1)

        score = macro_f1(y, predictions)

        results.append({
            "catboost_weight": round(float(cat_weight), 2),
            "ordinal_xgboost_weight": round(float(xgb_weight), 2),
            "validation_macro_f1": float(score),
        })

        print(
            f"CatBoost {cat_weight:.1f} | "
            f"Ordinal XGBoost {xgb_weight:.1f} | "
            f"Macro-F1 {score:.5f}"
        )

        if score > best_score:
            best_score = score
            best_weight = float(cat_weight)
            best_predictions = predictions

    # --------------------------------------------------
    # 4. SAVE RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "ensemble_weight_comparison.csv",
        index=False,
    )

    pd.DataFrame(
        confusion_matrix(
            y,
            best_predictions,
            labels=[0, 1, 2, 3],
        ),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "best_ensemble_confusion_matrix.csv"
    )

    summary = {
        "experiment": "CatBoost + ordinal XGBoost probability ensemble",
        "catboost_macro_f1": float(cat_score),
        "ordinal_xgboost_macro_f1": float(ordinal_score),
        "best_catboost_weight": best_weight,
        "best_ordinal_weight": 1.0 - best_weight,
        "best_ensemble_macro_f1": float(best_score),
        "improvement_over_catboost": float(best_score - cat_score),
        "target": 0.80,
        "target_reached": bool(best_score >= 0.80),
        "test_set_used": False,
    }

    with open(
        OUTPUT_DIR / "ensemble_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    print("CatBoost:", round(cat_score, 5))
    print("Ordinal XGBoost:", round(ordinal_score, 5))
    print("Best ensemble:", round(best_score, 5))
    print("CatBoost weight:", best_weight)
    print("Ordinal weight:", 1.0 - best_weight)
    print("Target reached:", best_score >= 0.80)

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
