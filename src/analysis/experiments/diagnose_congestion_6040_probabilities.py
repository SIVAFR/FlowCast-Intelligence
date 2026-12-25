
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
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

OUTPUT_DIR = (
    ROOT / "outputs/congestion_probability_ensemble_6040_diagnostic"
)

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]

CLASS_TO_ID = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}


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
    print("FLOWCAST - FIXED 60:40 CONGESTION PROBABILITY DIAGNOSTIC")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_PATH)

    y = data[
        "target_congestion_level_derived_30min"
    ].map(CLASS_TO_ID)

    if y.isna().any():
        raise ValueError("Unknown or missing target labels.")

    y = y.to_numpy(dtype=int)

    # 1. CatBoost probabilities
    print("\nLoading CatBoost...")

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(CATBOOST_PATH))

    cat_features = list(cat_model.feature_names_)
    missing = set(cat_features) - set(data.columns)

    if missing:
        raise ValueError(f"Missing CatBoost features: {missing}")

    X_cat = data[cat_features].copy()

    for index in cat_model.get_cat_feature_indices():
        column = cat_features[index]
        X_cat[column] = (
            X_cat[column]
            .where(X_cat[column].notna(), "__MISSING__")
            .astype(str)
        )

    raw_cat_probabilities = cat_model.predict_proba(X_cat)

    cat_probabilities = np.zeros((len(data), 4), dtype=float)

    for column_index, class_id in enumerate(
        [int(value) for value in cat_model.classes_]
    ):
        cat_probabilities[:, class_id] = (
            raw_cat_probabilities[:, column_index]
        )

    # 2. Ordinal XGBoost probabilities
    print("Loading ordinal XGBoost...")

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

        cumulative_probabilities.append(
            model.predict_proba(X_transformed)[:, 1]
        )

    ordinal_probabilities = cumulative_to_class(
        np.column_stack(cumulative_probabilities)
    )

    # 3. Fixed 60:40 blend - no weight search
    blend_probabilities = (
        0.60 * cat_probabilities
        + 0.40 * ordinal_probabilities
    )

    predictions = np.argmax(blend_probabilities, axis=1)

    # 4. Build row-level probability output
    output = data.copy()

    output["actual_class_id"] = y
    output["actual_class"] = [
        CLASS_NAMES[value] for value in y
    ]

    for index, class_name in enumerate(CLASS_NAMES):
        safe_name = class_name.replace("-", "_").replace(" ", "_")

        output[f"cat_{safe_name}"] = cat_probabilities[:, index]
        output[f"ordinal_{safe_name}"] = ordinal_probabilities[:, index]
        output[f"blend_{safe_name}"] = blend_probabilities[:, index]

    sorted_probabilities = np.sort(blend_probabilities, axis=1)

    output["predicted_class_id"] = predictions
    output["predicted_class"] = [
        CLASS_NAMES[value] for value in predictions
    ]

    output["blend_confidence"] = sorted_probabilities[:, -1]
    output["second_highest_probability"] = sorted_probabilities[:, -2]
    output["probability_margin"] = (
        sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    )

    output["correct"] = predictions == y

    output.to_csv(
        OUTPUT_DIR / "fixed_6040_row_probabilities.csv",
        index=False,
    )

    # 5. Metrics
    report = classification_report(
        y,
        predictions,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(y, predictions, labels=[0, 1, 2, 3])

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(OUTPUT_DIR / "fixed_6040_confusion_matrix.csv")

    with open(
        OUTPUT_DIR / "fixed_6040_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    summary = {
        "experiment": "Fixed 60:40 CatBoost + Ordinal XGBoost probability diagnostic",
        "validation_rows": int(len(data)),
        "catboost_weight": 0.60,
        "ordinal_weight": 0.40,
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        ),
        "test_set_used": False,
        "models_retrained": False,
        "weight_search_performed": False,
    }

    with open(
        OUTPUT_DIR / "fixed_6040_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("FIXED 60:40 DIAGNOSTIC COMPLETE")
    print("=" * 65)
    print("Validation rows:", len(data))
    print("Accuracy:", round(summary["accuracy"], 6))
    print("Macro-F1:", round(summary["macro_f1"], 6))
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
