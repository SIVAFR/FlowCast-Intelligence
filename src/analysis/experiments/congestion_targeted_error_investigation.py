
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import f1_score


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

HS_DIR = ROOT / "outputs/congestion_heavy_severe_specialist"
HS_MODEL_PATH = HS_DIR / "heavy_severe_specialist.cbm"
HS_RESULTS_PATH = HS_DIR / "specialist_predictions.csv"
HS_PROBS_PATH = HS_DIR / "specialist_adjusted_probabilities.npy"

MH_MODEL_PATH = (
    ROOT / "outputs/moderate_heavy_specialist/"
    "moderate_heavy_specialist.cbm"
)

OUTPUT_DIR = ROOT / "outputs/congestion_targeted_error_investigation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_congestion_level_derived_30min"

CLASS_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]

HS_THRESHOLD = 0.41
RECOVERY_THRESHOLD = 0.82
MH_LOW = 0.40
MH_HIGH = 0.60

TARGET_PAIRS = [
    (1, 2),  # Moderate predicted as Heavy
    (2, 3),  # Heavy predicted as Severe
    (3, 2),  # Severe predicted as Heavy
]

NUMERIC_FEATURES = [
    "traffic_volume",
    "avg_speed",
    "occupancy",
    "travel_time",
    "accident_count",
    "road_capacity",
    "signal_timing",
    "temperature",
    "rainfall",
    "visibility",
    "hour",
    "minute",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "month",
    "volume_capacity_ratio",
    "vehicle_share_2W",
    "vehicle_share_Car",
    "vehicle_share_LCV",
    "vehicle_share_HCV",
]

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_condition",
    "weather_station_id",
    "roadwork_flag",
    "event_flag",
    "public_holiday",
    "is_weekend",
]


def macro_f1(y, pred):
    return f1_score(
        y,
        pred,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )


def cumulative_to_class(q):
    q = np.minimum.accumulate(q, axis=1)

    probs = np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])

    probs = np.clip(probs, 0, 1)
    probs /= np.maximum(
        probs.sum(axis=1, keepdims=True),
        1e-12,
    )
    return probs


def prepare_cat_features(data, feature_names, cat_indices):
    missing = set(feature_names) - set(data.columns)
    if missing:
        raise ValueError(f"Missing CatBoost features: {sorted(missing)}")

    X = data[feature_names].copy()

    for index in cat_indices:
        column = feature_names[index]
        X[column] = (
            X[column]
            .where(X[column].notna(), "__MISSING__")
            .astype(str)
        )

    return X


def load_base_probabilities(data):
    print("Loading original 60/40 probability ensemble...")

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(CATBOOST_PATH))

    cat_features = list(cat_model.feature_names_)
    cat_indices = cat_model.get_cat_feature_indices()

    X_cat = prepare_cat_features(
        data,
        cat_features,
        cat_indices,
    )

    raw_cat = cat_model.predict_proba(X_cat)
    cat_probs = np.zeros((len(data), 4), dtype=float)

    for index, class_id in enumerate(cat_model.classes_):
        cat_probs[:, int(class_id)] = raw_cat[:, index]

    base_model = joblib.load(BASE_MODEL_PATH)
    xgb_features = list(base_model.feature_names_in_)

    missing = set(xgb_features) - set(data.columns)
    if missing:
        raise ValueError(f"Missing ordinal features: {sorted(missing)}")

    X_xgb = data[xgb_features]

    preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )
    transformed = preprocessor.transform(X_xgb)

    cumulative = []

    for threshold in [1, 2, 3]:
        model = joblib.load(
            ORDINAL_DIR / f"ordinal_model_ge_{threshold}.joblib"
        )
        cumulative.append(
            model.predict_proba(transformed)[:, 1]
        )

    ordinal_probs = cumulative_to_class(
        np.column_stack(cumulative)
    )

    return 0.60 * cat_probs + 0.40 * ordinal_probs, X_cat


def reconstruct_current_best(data, y, base_probs, X_cat):
    print("Loading frozen specialist models...")

    hs_results = pd.read_csv(HS_RESULTS_PATH)
    hs_adjusted = np.load(HS_PROBS_PATH)

    if len(hs_results) != len(data):
        raise ValueError("Heavy-Severe results do not align.")

    if hs_adjusted.shape != (len(data), 4):
        raise ValueError("Unexpected Heavy-Severe probability shape.")

    if not np.array_equal(
        hs_results["actual"].to_numpy(dtype=int),
        y,
    ):
        raise ValueError("Validation labels do not align.")

    original = hs_results[
        "baseline_prediction"
    ].to_numpy(dtype=int)

    severe_probability = hs_results[
        "specialist_severe_probability"
    ].to_numpy(dtype=float)

    # Verify the original ensemble predictions.
    if not np.array_equal(
        np.argmax(base_probs, axis=1),
        original,
    ):
        raise ValueError("Original ensemble predictions do not match.")

    # Verify Heavy-Severe model probabilities.
    hs_model = CatBoostClassifier()
    hs_model.load_model(str(HS_MODEL_PATH))

    hs_classes = [int(v) for v in hs_model.classes_]
    severe_index = hs_classes.index(1)

    hs_raw = hs_model.predict_proba(X_cat)
    hs_probability_check = hs_raw[:, severe_index]

    max_difference = float(
        np.max(np.abs(hs_probability_check - severe_probability))
    )

    if max_difference > 1e-5:
        raise ValueError(
            f"Heavy-Severe probability mismatch: {max_difference}"
        )

    # Verify Moderate-Heavy model.
    mh_model = CatBoostClassifier()
    mh_model.load_model(str(MH_MODEL_PATH))

    mh_features = list(mh_model.feature_names_)
    mh_cat_indices = mh_model.get_cat_feature_indices()

    X_mh = prepare_cat_features(
        data,
        mh_features,
        mh_cat_indices,
    )

    mh_classes = [int(v) for v in mh_model.classes_]
    heavy_index = mh_classes.index(1)

    mh_probability = mh_model.predict_proba(
        X_mh
    )[:, heavy_index]

    # Reconstruct Heavy-Severe threshold intervention.
    current = original.copy()

    hs_mask = np.isin(original, [2, 3])

    current[hs_mask] = np.where(
        severe_probability[hs_mask] >= HS_THRESHOLD,
        3,
        2,
    )

    # Reconstruct Moderate recovery.
    hs_mass = hs_adjusted[:, 2] + hs_adjusted[:, 3]
    moderate_probability = hs_adjusted[:, 1]

    ratio = hs_mass / np.maximum(moderate_probability, 1e-12)

    promote = (
        (current == 1)
        & (ratio >= RECOVERY_THRESHOLD)
    )

    current[promote] = np.where(
        severe_probability[promote] >= HS_THRESHOLD,
        3,
        2,
    )

    # Reconstruct selective Moderate-Heavy intervention.
    eligible = np.isin(current, [1, 2])

    current[eligible & (mh_probability >= MH_HIGH)] = 2
    current[eligible & (mh_probability <= MH_LOW)] = 1

    return current, mh_probability, severe_probability


def main():
    print("=" * 75)
    print("FLOWCAST - TARGETED CONGESTION ERROR INVESTIGATION")
    print("=" * 75)

    data = pd.read_csv(DATA_PATH)

    y = (
        data[TARGET]
        .map(CLASS_MAP)
        .to_numpy(dtype=int)
    )

    if not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError("Invalid validation labels.")

    base_probs, X_cat = load_base_probabilities(data)

    predictions, mh_probability, hs_probability = (
        reconstruct_current_best(
            data,
            y,
            base_probs,
            X_cat,
        )
    )

    score = macro_f1(y, predictions)

    print("\nReconstructed Macro-F1:", round(score, 10))

    if abs(score - 0.7681789301) > 1e-6:
        raise ValueError(
            "Current best benchmark was not reproduced. "
            "Investigation stopped."
        )

    print("Benchmark reproduction: PASSED")

    # --------------------------------------------------
    # BUILD ROW-LEVEL DIAGNOSTIC DATA
    # --------------------------------------------------

    top_two = np.sort(base_probs, axis=1)[:, -2:]

    diagnostic = data.copy()

    diagnostic["actual_class"] = y
    diagnostic["actual_label"] = [
        CLASS_NAMES[value] for value in y
    ]

    diagnostic["baseline_prediction"] = np.argmax(
        base_probs,
        axis=1,
    )

    diagnostic["current_prediction"] = predictions

    diagnostic["current_prediction_label"] = [
        CLASS_NAMES[value] for value in predictions
    ]

    diagnostic["base_max_probability"] = base_probs.max(axis=1)

    diagnostic["base_probability_margin"] = (
        top_two[:, 1] - top_two[:, 0]
    )

    diagnostic["base_probability_actual_class"] = (
        base_probs[np.arange(len(y)), y]
    )

    diagnostic["base_probability_predicted_class"] = (
        base_probs[np.arange(len(y)), predictions]
    )

    diagnostic["mh_specialist_heavy_probability"] = mh_probability
    diagnostic["hs_specialist_severe_probability"] = hs_probability

    diagnostic["is_correct"] = predictions == y

    diagnostic.to_csv(
        OUTPUT_DIR / "all_validation_diagnostics.csv",
        index=False,
    )

    # --------------------------------------------------
    # TARGETED CONFUSION PAIRS
    # --------------------------------------------------

    pair_rows = []
    confidence_rows = []
    feature_rows = []
    category_rows = []

    for actual_class, predicted_class in TARGET_PAIRS:
        pair_name = (
            f"{CLASS_NAMES[actual_class]}_to_"
            f"{CLASS_NAMES[predicted_class]}"
        )

        error_mask = (
            (y == actual_class)
            & (predictions == predicted_class)
        )

        correct_mask = (
            (y == actual_class)
            & (predictions == actual_class)
        )

        errors = diagnostic.loc[error_mask].copy()
        correct = diagnostic.loc[correct_mask].copy()

        pair_rows.append({
            "error_pair": pair_name,
            "actual_class": CLASS_NAMES[actual_class],
            "predicted_class": CLASS_NAMES[predicted_class],
            "error_count": int(error_mask.sum()),
            "correct_count_for_actual_class": int(correct_mask.sum()),
            "error_rate_within_actual_class": float(
                error_mask.sum() / max((y == actual_class).sum(), 1)
            ),
            "mean_base_confidence": float(
                errors["base_max_probability"].mean()
            ) if len(errors) else None,
            "mean_probability_margin": float(
                errors["base_probability_margin"].mean()
            ) if len(errors) else None,
            "mean_mh_heavy_probability": float(
                errors["mh_specialist_heavy_probability"].mean()
            ) if len(errors) else None,
            "mean_hs_severe_probability": float(
                errors["hs_specialist_severe_probability"].mean()
            ) if len(errors) else None,
        })

        # Confidence comparison: errors versus correct predictions
        for group_name, subset in [
            ("targeted_errors", errors),
            ("correct_same_actual_class", correct),
        ]:
            confidence_rows.append({
                "error_pair": pair_name,
                "group": group_name,
                "rows": len(subset),
                "mean_max_probability": (
                    subset["base_max_probability"].mean()
                    if len(subset) else None
                ),
                "median_max_probability": (
                    subset["base_max_probability"].median()
                    if len(subset) else None
                ),
                "mean_probability_margin": (
                    subset["base_probability_margin"].mean()
                    if len(subset) else None
                ),
                "mean_actual_class_probability": (
                    subset["base_probability_actual_class"].mean()
                    if len(subset) else None
                ),
                "mean_predicted_class_probability": (
                    subset["base_probability_predicted_class"].mean()
                    if len(subset) else None
                ),
                "mean_mh_heavy_probability": (
                    subset["mh_specialist_heavy_probability"].mean()
                    if len(subset) else None
                ),
                "mean_hs_severe_probability": (
                    subset["hs_specialist_severe_probability"].mean()
                    if len(subset) else None
                ),
            })

        # Numeric feature comparison.
        available_numeric = [
            feature for feature in NUMERIC_FEATURES
            if feature in data.columns
        ]

        for feature in available_numeric:
            error_values = pd.to_numeric(
                errors[feature], errors="coerce"
            ).dropna()

            correct_values = pd.to_numeric(
                correct[feature], errors="coerce"
            ).dropna()

            if len(error_values) == 0 or len(correct_values) == 0:
                continue

            error_mean = float(error_values.mean())
            correct_mean = float(correct_values.mean())

            pooled_std = np.sqrt(
                (
                    error_values.var(ddof=1)
                    + correct_values.var(ddof=1)
                ) / 2
            )

            effect = (
                (error_mean - correct_mean) / pooled_std
                if pooled_std > 1e-12 else 0.0
            )

            feature_rows.append({
                "error_pair": pair_name,
                "feature": feature,
                "error_rows": len(error_values),
                "correct_rows": len(correct_values),
                "error_mean": error_mean,
                "correct_mean": correct_mean,
                "error_median": float(error_values.median()),
                "correct_median": float(correct_values.median()),
                "mean_difference": error_mean - correct_mean,
                "standardized_mean_difference": float(effect),
                "absolute_effect_size": abs(float(effect)),
            })

        # Categorical frequency comparison.
        for feature in CATEGORICAL_FEATURES:
            if feature not in data.columns:
                continue

            error_counts = (
                errors[feature]
                .fillna("__MISSING__")
                .astype(str)
                .value_counts(normalize=True)
            )

            correct_counts = (
                correct[feature]
                .fillna("__MISSING__")
                .astype(str)
                .value_counts(normalize=True)
            )

            categories = set(error_counts.index) | set(correct_counts.index)

            for category in categories:
                category_rows.append({
                    "error_pair": pair_name,
                    "feature": feature,
                    "category": category,
                    "error_percentage": float(
                        error_counts.get(category, 0.0) * 100
                    ),
                    "correct_percentage": float(
                        correct_counts.get(category, 0.0) * 100
                    ),
                    "percentage_point_difference": float(
                        (
                            error_counts.get(category, 0.0)
                            - correct_counts.get(category, 0.0)
                        ) * 100
                    ),
                })

    # --------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------

    pd.DataFrame(pair_rows).to_csv(
        OUTPUT_DIR / "targeted_error_pair_summary.csv",
        index=False,
    )

    pd.DataFrame(confidence_rows).to_csv(
        OUTPUT_DIR / "confidence_comparison.csv",
        index=False,
    )

    feature_df = pd.DataFrame(feature_rows)

    if not feature_df.empty:
        feature_df = feature_df.sort_values(
            ["error_pair", "absolute_effect_size"],
            ascending=[True, False],
        )

    feature_df.to_csv(
        OUTPUT_DIR / "numeric_feature_comparison.csv",
        index=False,
    )

    pd.DataFrame(category_rows).to_csv(
        OUTPUT_DIR / "categorical_feature_comparison.csv",
        index=False,
    )

    # Focused examples, limited to 100 per error type.
    for actual_class, predicted_class in TARGET_PAIRS:
        name = (
            f"{CLASS_NAMES[actual_class]}_to_"
            f"{CLASS_NAMES[predicted_class]}"
        )

        subset = diagnostic[
            (diagnostic["actual_class"] == actual_class)
            & (diagnostic["current_prediction"] == predicted_class)
        ].copy()

        subset.to_csv(
            OUTPUT_DIR / f"{name}_all_errors.csv",
            index=False,
        )

        subset.sort_values(
            "base_probability_margin",
            ascending=False,
        ).head(100).to_csv(
            OUTPUT_DIR / f"{name}_high_confidence_examples.csv",
            index=False,
        )

    summary = {
        "experiment": "Targeted congestion misclassification investigation",
        "validation_rows": int(len(data)),
        "reconstructed_macro_f1": float(score),
        "targeted_error_pairs": pair_rows,
        "test_set_used": False,
        "models_retrained": False,
        "models_modified": False,
        "purpose": "Diagnose error patterns before selecting a new model experiment",
    }

    with open(
        OUTPUT_DIR / "investigation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 75)
    print("TARGETED ERROR INVESTIGATION COMPLETE")
    print("=" * 75)

    print("\nTargeted error counts:")
    print(pd.DataFrame(pair_rows).to_string(index=False))

    print("\nConfidence comparison:")
    print(pd.DataFrame(confidence_rows).to_string(index=False))

    print("\nLargest numeric feature differences:")
    if not feature_df.empty:
        print(
            feature_df.groupby("error_pair", group_keys=False)
            .head(8)
            .to_string(index=False)
        )

    print("\nSaved reports to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
