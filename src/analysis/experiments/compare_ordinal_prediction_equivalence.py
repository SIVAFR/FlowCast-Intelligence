
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import f1_score


# ============================================================
# FLOWCAST — ORDINAL PREDICTION EQUIVALENCE
# Read-only comparison of original and V2 ordinal artifacts
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/model_ready/30min/validation.csv"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_congestion_30min.joblib"
)

MODEL_DIRS = {
    "ORIGINAL": (
        ROOT / "outputs/ordinal_congestion_experiment/models"
    ),
    "V2": (
        ROOT / "outputs/ordinal_congestion_v2/models"
    ),
}

TARGET = "target_congestion_level_derived_30min"

CLASS_TO_ID = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}


def macro_f1(y, predictions):
    return f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )


def reconstruct_probabilities(cumulative):
    """
    Reconstruct four class probabilities from three
    cumulative ordinal probabilities.
    """

    q = np.clip(cumulative, 0, 1)

    return np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])


def main():

    print("=" * 70)
    print("FLOWCAST — ORDINAL PREDICTION EQUIVALENCE")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOAD VALIDATION DATA
    # --------------------------------------------------------

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    if TARGET not in data.columns:
        raise ValueError(
            f"Target column missing: {TARGET}"
        )

    y = data[TARGET].map(CLASS_TO_ID)

    if y.isna().any():
        unknown = data.loc[y.isna(), TARGET].value_counts(
            dropna=False
        )

        raise ValueError(
            "Unknown or missing target labels:\n"
            + unknown.to_string()
        )

    y = y.to_numpy(dtype=int)

    print("\nValidation rows:", len(data))
    print("Target distribution:")
    print(
        pd.Series(y)
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # 2. LOAD AUTHORITATIVE FEATURE NAMES
    # --------------------------------------------------------

    if not BASE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Base model not found: {BASE_MODEL_PATH}"
        )

    base_model = joblib.load(BASE_MODEL_PATH)

    feature_names = list(
        base_model.feature_names_in_
    )

    missing = set(feature_names) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing validation features: {sorted(missing)}"
        )

    X = data[feature_names].copy()

    print("\nRaw input feature count:", len(feature_names))

    # --------------------------------------------------------
    # 3. LOAD AND EVALUATE BOTH ORDINAL VERSIONS
    # --------------------------------------------------------

    results = {}

    for version, directory in MODEL_DIRS.items():

        print("\n" + "-" * 70)
        print(f"INSPECTING {version}")
        print("-" * 70)

        if not directory.exists():
            raise FileNotFoundError(
                f"Model directory not found: {directory}"
            )

        preprocessor_path = (
            directory / "ordinal_preprocessor.joblib"
        )

        if not preprocessor_path.exists():
            raise FileNotFoundError(
                f"Preprocessor missing: {preprocessor_path}"
            )

        preprocessor = joblib.load(
            preprocessor_path
        )

        preprocessor_features = list(
            preprocessor.feature_names_in_
        )

        if preprocessor_features != feature_names:
            raise ValueError(
                f"{version} preprocessor feature order "
                "does not match the base model feature order."
            )

        X_transformed = preprocessor.transform(X)

        cumulative = []

        for threshold in (1, 2, 3):

            model_path = (
                directory
                / f"ordinal_model_ge_{threshold}.joblib"
            )

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model missing: {model_path}"
                )

            model = joblib.load(model_path)

            if model.n_features_in_ != X_transformed.shape[1]:
                raise ValueError(
                    f"{version} ge_{threshold}: "
                    "transformed feature count mismatch."
                )

            probability = model.predict_proba(
                X_transformed
            )[:, 1]

            cumulative.append(probability)

        cumulative = np.column_stack(cumulative)

        class_probabilities = reconstruct_probabilities(
            cumulative
        )

        predictions = np.argmax(
            class_probabilities,
            axis=1,
        )

        results[version] = {
            "cumulative": cumulative,
            "class_probabilities": class_probabilities,
            "predictions": predictions,
        }

        negative_count = int(
            (class_probabilities < -1e-12).sum()
        )

        print("Transformed feature count:", X_transformed.shape[1])

        print(
            "Ordinal Macro-F1:",
            round(macro_f1(y, predictions), 8),
        )

        print(
            "Negative class probabilities:",
            negative_count,
        )

        print(
            "Predicted class distribution:",
            np.bincount(
                predictions,
                minlength=4,
            ).tolist(),
        )

    # --------------------------------------------------------
    # 4. COMPARE ORIGINAL VS V2
    # --------------------------------------------------------

    original = results["ORIGINAL"]
    v2 = results["V2"]

    print("\n" + "=" * 70)
    print("ORIGINAL VS V2 COMPARISON")
    print("=" * 70)

    for index, threshold in enumerate((1, 2, 3)):

        a = original["cumulative"][:, index]
        b = v2["cumulative"][:, index]

        difference = np.abs(a - b)

        print(f"\nThreshold ge_{threshold}")

        print(
            "Maximum probability difference:",
            float(difference.max()),
        )

        print(
            "Mean probability difference:",
            float(difference.mean()),
        )

        print(
            "Identical probabilities:",
            bool(np.array_equal(a, b)),
        )

        print(
            "Identical binary decisions:",
            bool(np.array_equal(a >= 0.5, b >= 0.5)),
        )

    # --------------------------------------------------------
    # 5. COMPARE RECONSTRUCTED CLASS PROBABILITIES
    # --------------------------------------------------------

    class_difference = np.abs(
        original["class_probabilities"]
        - v2["class_probabilities"]
    )

    print("\nClass probability comparison")

    print(
        "Maximum difference:",
        float(class_difference.max()),
    )

    print(
        "Mean difference:",
        float(class_difference.mean()),
    )

    print(
        "Identical class probabilities:",
        bool(
            np.array_equal(
                original["class_probabilities"],
                v2["class_probabilities"],
            )
        ),
    )

    # --------------------------------------------------------
    # 6. COMPARE FINAL ORDINAL PREDICTIONS
    # --------------------------------------------------------

    prediction_changes = (
        original["predictions"] != v2["predictions"]
    )

    print("\nFinal ordinal predictions")

    print(
        "Changed rows:",
        int(prediction_changes.sum()),
    )

    print(
        "Total rows:",
        len(y),
    )

    print(
        "Identical predictions:",
        bool(
            np.array_equal(
                original["predictions"],
                v2["predictions"],
            )
        ),
    )

    print("\nOriginal Macro-F1:",
          round(macro_f1(y, original["predictions"]), 8))

    print("V2 Macro-F1:",
          round(macro_f1(y, v2["predictions"]), 8))

    # --------------------------------------------------------
    # 7. FINISH
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("READ-ONLY COMPARISON COMPLETE")
    print("No models or datasets were modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
