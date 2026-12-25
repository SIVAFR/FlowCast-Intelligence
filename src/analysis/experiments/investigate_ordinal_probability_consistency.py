
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import f1_score


# ============================================================
# FLOWCAST — ORDINAL PROBABILITY CONSISTENCY INVESTIGATION
# READ-ONLY DIAGNOSTIC
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/model_ready/30min/validation.csv"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_congestion_30min.joblib"
)

ORDINAL_DIR = (
    ROOT / "outputs/ordinal_congestion_experiment/models"
)

TARGET = "target_congestion_level_derived_30min"

CLASS_TO_ID = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

THRESHOLDS = (1, 2, 3)


def macro_f1(y, predictions):
    return f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )


def reconstruct_probabilities(cumulative):
    q = np.clip(cumulative, 0, 1)

    return np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])


def main():

    print("=" * 75)
    print("FLOWCAST — ORDINAL PROBABILITY CONSISTENCY")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD VALIDATION DATA
    # --------------------------------------------------------

    data = pd.read_csv(DATA_PATH)

    y = data[TARGET].map(CLASS_TO_ID)

    if y.isna().any():
        raise ValueError("Unknown or missing target labels.")

    y = y.to_numpy(dtype=int)

    print("\nValidation rows:", len(data))

    # --------------------------------------------------------
    # 2. LOAD EXISTING ORDINAL MODELS
    # --------------------------------------------------------

    base_model = joblib.load(BASE_MODEL_PATH)

    feature_names = list(base_model.feature_names_in_)

    missing = set(feature_names) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    X = data[feature_names]

    preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    X_transformed = preprocessor.transform(X)

    cumulative = []

    for threshold in THRESHOLDS:

        model = joblib.load(
            ORDINAL_DIR /
            f"ordinal_model_ge_{threshold}.joblib"
        )

        probability = model.predict_proba(
            X_transformed
        )[:, 1]

        cumulative.append(probability)

    q = np.column_stack(cumulative)

    # --------------------------------------------------------
    # 3. CHECK ORDINAL ORDERING
    # --------------------------------------------------------

    violation_12 = q[:, 0] < q[:, 1]
    violation_23 = q[:, 1] < q[:, 2]
    violation_13 = q[:, 0] < q[:, 2]

    any_violation = (
        violation_12 |
        violation_23 |
        violation_13
    )

    violation_magnitude_12 = np.maximum(
        q[:, 1] - q[:, 0], 0
    )

    violation_magnitude_23 = np.maximum(
        q[:, 2] - q[:, 1], 0
    )

    violation_magnitude_13 = np.maximum(
        q[:, 2] - q[:, 0], 0
    )

    print("\n" + "=" * 75)
    print("ORDERING VIOLATIONS")
    print("=" * 75)

    print(
        "ge_1 < ge_2 violations:",
        int(violation_12.sum())
    )

    print(
        "ge_2 < ge_3 violations:",
        int(violation_23.sum())
    )

    print(
        "ge_1 < ge_3 violations:",
        int(violation_13.sum())
    )

    print(
        "Rows with any violation:",
        int(any_violation.sum())
    )

    print(
        "Violation percentage:",
        round(float(any_violation.mean() * 100), 4),
        "%"
    )

    # --------------------------------------------------------
    # 4. MEASURE VIOLATION SEVERITY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("VIOLATION SEVERITY")
    print("=" * 75)

    violation_pairs = {
        "ge_1_vs_ge_2": violation_magnitude_12,
        "ge_2_vs_ge_3": violation_magnitude_23,
        "ge_1_vs_ge_3": violation_magnitude_13,
    }

    for name, magnitudes in violation_pairs.items():

        active = magnitudes[magnitudes > 0]

        print(f"\n{name}")

        print("Violation count:", len(active))

        if len(active):
            print(
                "Mean magnitude:",
                float(active.mean())
            )

            print(
                "Median magnitude:",
                float(np.median(active))
            )

            print(
                "Maximum magnitude:",
                float(active.max())
            )

            print(
                "95th percentile:",
                float(np.percentile(active, 95))
            )

    # --------------------------------------------------------
    # 5. RAW CLASS PROBABILITIES
    # --------------------------------------------------------

    raw_probabilities = reconstruct_probabilities(q)

    raw_predictions = np.argmax(
        raw_probabilities,
        axis=1
    )

    print("\n" + "=" * 75)
    print("RAW ORDINAL PERFORMANCE")
    print("=" * 75)

    print(
        "Macro-F1:",
        round(macro_f1(y, raw_predictions), 8)
    )

    print(
        "Negative probability cells:",
        int((raw_probabilities < -1e-12).sum())
    )

    print(
        "Minimum class probability:",
        float(raw_probabilities.min())
    )

    # --------------------------------------------------------
    # 6. CONSERVATIVE MONOTONIC ENVELOPE
    # DIAGNOSTIC ONLY — DOES NOT MODIFY THE MODEL
    # --------------------------------------------------------

    monotonic_q = np.minimum.accumulate(
        q,
        axis=1
    )

    monotonic_probabilities = reconstruct_probabilities(
        monotonic_q
    )

    monotonic_predictions = np.argmax(
        monotonic_probabilities,
        axis=1
    )

    prediction_changes = (
        raw_predictions != monotonic_predictions
    )

    print("\n" + "=" * 75)
    print("MONOTONIC ENVELOPE — DIAGNOSTIC ONLY")
    print("=" * 75)

    print(
        "Remaining ordering violations:",
        int(
            (
                (monotonic_q[:, 0] < monotonic_q[:, 1]) |
                (monotonic_q[:, 1] < monotonic_q[:, 2])
            ).sum()
        )
    )

    print(
        "Negative probability cells:",
        int((monotonic_probabilities < -1e-12).sum())
    )

    print(
        "Diagnostic Macro-F1:",
        round(macro_f1(y, monotonic_predictions), 8)
    )

    print(
        "Prediction changes:",
        int(prediction_changes.sum())
    )

    print(
        "Mean absolute probability adjustment:",
        float(
            np.abs(
                monotonic_q - q
            ).mean()
        )
    )

    # --------------------------------------------------------
    # 7. TEMPORAL VIOLATION ANALYSIS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("TEMPORAL VIOLATION ANALYSIS")
    print("=" * 75)

    temporal = pd.DataFrame({
        "timestamp": pd.to_datetime(data["timestamp"]),
        "violation": any_violation,
        "y": y,
        "raw_prediction": raw_predictions,
        "adjusted_prediction": monotonic_predictions,
    })

    temporal = temporal.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    temporal["time_block"] = pd.qcut(
        np.arange(len(temporal)),
        q=4,
        labels=[
            "Block 1",
            "Block 2",
            "Block 3",
            "Block 4",
        ],
    )

    for block, group in temporal.groupby(
        "time_block",
        observed=True
    ):

        print(f"\n{block}")

        print("Rows:", len(group))

        print(
            "Violation rows:",
            int(group["violation"].sum())
        )

        print(
            "Violation percentage:",
            round(
                float(group["violation"].mean() * 100),
                4
            ),
            "%"
        )

        print(
            "Raw Macro-F1:",
            round(
                macro_f1(
                    group["y"].to_numpy(),
                    group["raw_prediction"].to_numpy(),
                ),
                8
            )
        )

        print(
            "Diagnostic Macro-F1:",
            round(
                macro_f1(
                    group["y"].to_numpy(),
                    group["adjusted_prediction"].to_numpy(),
                ),
                8
            )
        )

    # --------------------------------------------------------
    # 8. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("INVESTIGATION COMPLETE")
    print("=" * 75)

    print("Validation rows:", len(data))
    print("Rows with violations:", int(any_violation.sum()))
    print(
        "Raw Macro-F1:",
        round(macro_f1(y, raw_predictions), 8)
    )
    print(
        "Diagnostic Macro-F1:",
        round(macro_f1(y, monotonic_predictions), 8)
    )

    print("\nNo models, datasets, or frozen artifacts modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
