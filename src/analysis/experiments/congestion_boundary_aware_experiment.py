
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

DATA_DIR = ROOT / "data/model_ready/30min"
TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

DIAGNOSTICS_PATH = (
    ROOT / "outputs/congestion_targeted_error_investigation/"
    "all_validation_diagnostics.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/congestion_boundary_aware_experiment"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_congestion_level_derived_30min"

CLASS_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

CLASS_NAMES = [
    "Free-flow",
    "Moderate",
    "Heavy",
    "Severe",
]

BASELINE_BENCHMARK = 0.7681789301


def macro_f1(y, predictions):
    return f1_score(
        y,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )


def add_interactions(data):
    """
    All engineered features use current-window information.
    No future target features are used.
    """

    data = data.copy()

    required = [
        "volume_capacity_ratio",
        "avg_speed",
        "occupancy",
        "traffic_volume",
        "road_capacity",
        "travel_time",
        "hour",
        "is_weekend",
        "rainfall",
        "visibility",
        "signal_timing",
        "temperature",
    ]

    numeric = {}

    for column in required:
        if column in data.columns:
            numeric[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

    def get(name):
        return numeric.get(
            name,
            pd.Series(np.nan, index=data.index),
        )

    vc = get("volume_capacity_ratio")
    speed = get("avg_speed")
    occupancy = get("occupancy")
    volume = get("traffic_volume")
    capacity = get("road_capacity")
    travel_time = get("travel_time")
    hour = get("hour")
    weekend = get("is_weekend")
    rainfall = get("rainfall")
    visibility = get("visibility")
    signal = get("signal_timing")
    temperature = get("temperature")

    safe_speed = speed.clip(lower=1)
    safe_capacity = capacity.clip(lower=1)
    safe_visibility = visibility.clip(lower=1)

    interactions = {
        "interaction_vc_speed": vc * speed,
        "interaction_vc_occupancy": vc * occupancy,
        "interaction_vc_volume": vc * volume,
        "interaction_vc_travel_time": vc * travel_time,
        "interaction_occupancy_speed": occupancy / safe_speed,
        "interaction_volume_speed": volume / safe_speed,
        "interaction_volume_capacity": volume / safe_capacity,
        "interaction_signal_occupancy": signal * occupancy,
        "interaction_rain_vc": rainfall * vc,
        "interaction_visibility_vc": vc / safe_visibility,
        "interaction_temperature_vc": temperature * vc,
    }

    if "hour" in numeric:
        peak = (
            ((hour >= 7) & (hour <= 10))
            | ((hour >= 16) & (hour <= 19))
        ).astype(float)

        interactions["interaction_peak_vc"] = peak * vc
        interactions["interaction_peak_occupancy"] = (
            peak * occupancy
        )
        interactions["interaction_peak_speed"] = (
            peak * speed
        )

    if "is_weekend" in numeric:
        interactions["interaction_weekend_vc"] = weekend * vc
        interactions["interaction_weekend_occupancy"] = (
            weekend * occupancy
        )

    for name, values in interactions.items():
        data[name] = values.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    return data, list(interactions.keys())


def prepare_features(
    data,
    feature_names,
    categorical_indices,
):
    missing = set(feature_names) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    X = data[feature_names].copy()

    for index in categorical_indices:
        column = feature_names[index]

        X[column] = (
            X[column]
            .where(X[column].notna(), "__MISSING__")
            .astype(str)
        )

    return X


def train_pairwise_specialist(
    name,
    train,
    validation,
    y_train,
    feature_names,
    categorical_indices,
    lower_class,
    upper_class,
):
    print("\n" + "=" * 70)
    print(f"TRAINING {name}")
    print("=" * 70)

    train_mask = np.isin(
        y_train,
        [lower_class, upper_class],
    )

    X_train = train.loc[
        train_mask,
        feature_names,
    ].copy()

    y_pair = (
        y_train[train_mask] == upper_class
    ).astype(int)

    print("Lower-class examples:", int((y_pair == 0).sum()))
    print("Upper-class examples:", int((y_pair == 1).sum()))

    if len(np.unique(y_pair)) != 2:
        raise ValueError(
            f"{name}: training data does not contain both classes."
        )

    model = CatBoostClassifier(
        iterations=1200,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="Logloss",
        l2_leaf_reg=5,
        random_strength=0.5,
        random_seed=42,
        verbose=200,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        X_train,
        y_pair,
        cat_features=categorical_indices,
    )

    model_path = OUTPUT_DIR / f"{name}.cbm"
    model.save_model(str(model_path))

    print("Saved:", model_path)

    return model


def get_positive_probability(model, X):
    probabilities = model.predict_proba(X)

    classes = [
        int(value) for value in model.classes_
    ]

    return probabilities[:, classes.index(1)]


def chronological_results(y, predictions, timestamps):
    order = np.argsort(
        pd.to_datetime(timestamps).to_numpy()
    )

    blocks = np.array_split(order, 4)

    results = []

    for number, indices in enumerate(blocks, start=1):
        score = macro_f1(
            y[indices],
            predictions[indices],
        )

        results.append({
            "block": number,
            "rows": int(len(indices)),
            "macro_f1": float(score),
        })

    return results


def main():

    print("=" * 70)
    print("FLOWCAST - BOUNDARY-AWARE FEATURE INTERACTIONS")
    print("=" * 70)

    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    print("\nLoading train and validation data...")

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    y_train = (
        train[TARGET]
        .map(CLASS_MAP)
        .to_numpy()
    )

    y_validation = (
        validation[TARGET]
        .map(CLASS_MAP)
        .to_numpy()
    )

    if pd.isna(y_train).any() or pd.isna(y_validation).any():
        raise ValueError("Unknown or missing target labels.")

    y_train = y_train.astype(int)
    y_validation = y_validation.astype(int)

    # --------------------------------------------------
    # 2. LOAD ORIGINAL FEATURE DEFINITION
    # --------------------------------------------------

    print("\nLoading original CatBoost feature definition...")

    base_model = CatBoostClassifier()
    base_model.load_model(str(CATBOOST_PATH))

    original_features = list(base_model.feature_names_)
    categorical_indices = base_model.get_cat_feature_indices()

    # --------------------------------------------------
    # 3. ENGINEER INTERACTION FEATURES
    # --------------------------------------------------

    print("\nCreating current-window interaction features...")

    train, interaction_features = add_interactions(train)
    validation, _ = add_interactions(validation)

    feature_names = (
        original_features
        + [
            name for name in interaction_features
            if name not in original_features
        ]
    )

    X_train = prepare_features(
        train,
        feature_names,
        categorical_indices,
    )

    X_validation = prepare_features(
        validation,
        feature_names,
        categorical_indices,
    )

    print("Original features:", len(original_features))
    print("Interaction features:", len(interaction_features))
    print("Total features:", len(feature_names))

    # --------------------------------------------------
    # 4. LOAD EXACT CURRENT BENCHMARK
    # --------------------------------------------------

    print("\nLoading existing benchmark predictions...")

    diagnostics = pd.read_csv(DIAGNOSTICS_PATH)

    if len(diagnostics) != len(validation):
        raise ValueError(
            "Diagnostic and validation row counts do not match."
        )

    diagnostic_actual = diagnostics[
        "actual_class"
    ].to_numpy(dtype=int)

    if not np.array_equal(
        diagnostic_actual,
        y_validation,
    ):
        raise ValueError(
            "Diagnostic labels do not align with validation data."
        )

    baseline_predictions = diagnostics[
        "current_prediction"
    ].to_numpy(dtype=int)

    baseline_score = macro_f1(
        y_validation,
        baseline_predictions,
    )

    print("Reconstructed benchmark:", f"{baseline_score:.10f}")

    if abs(
        baseline_score - BASELINE_BENCHMARK
    ) > 1e-6:
        raise ValueError(
            "Existing benchmark reproduction failed. "
            "Stopping before training."
        )

    # --------------------------------------------------
    # 5. TRAIN MODERATE-HEAVY SPECIALIST
    # --------------------------------------------------

    mh_model = train_pairwise_specialist(
        "boundary_moderate_heavy",
        X_train,
        X_validation,
        y_train,
        feature_names,
        categorical_indices,
        1,
        2,
    )

    mh_probability = get_positive_probability(
        mh_model,
        X_validation,
    )

    # --------------------------------------------------
    # 6. TRAIN HEAVY-SEVERE SPECIALIST
    # --------------------------------------------------

    hs_model = train_pairwise_specialist(
        "boundary_heavy_severe",
        X_train,
        X_validation,
        y_train,
        feature_names,
        categorical_indices,
        2,
        3,
    )

    hs_probability = get_positive_probability(
        hs_model,
        X_validation,
    )

    # --------------------------------------------------
    # 7. CONTROLLED PREDICTION VARIANTS
    # --------------------------------------------------

    print("\nEvaluating controlled variants...")

    # Variant A: Heavy-Severe specialist only.
    hs_predictions = baseline_predictions.copy()

    hs_eligible = np.isin(
        baseline_predictions,
        [2, 3],
    )

    hs_predictions[hs_eligible] = np.where(
        hs_probability[hs_eligible] >= 0.50,
        3,
        2,
    )

    # Variant B: Moderate-Heavy specialist only.
    mh_predictions = baseline_predictions.copy()

    mh_eligible = np.isin(
        baseline_predictions,
        [1, 2],
    )

    mh_predictions[mh_eligible] = np.where(
        mh_probability[mh_eligible] >= 0.50,
        2,
        1,
    )

    # Variant C: Sequential hierarchical specialists.
    combined_predictions = hs_predictions.copy()

    combined_mh_eligible = np.isin(
        combined_predictions,
        [1, 2],
    )

    combined_predictions[combined_mh_eligible] = np.where(
        mh_probability[combined_mh_eligible] >= 0.50,
        2,
        1,
    )

    variants = {
        "existing_benchmark": baseline_predictions,
        "new_hs_specialist": hs_predictions,
        "new_mh_specialist": mh_predictions,
        "new_hierarchical_combination": combined_predictions,
    }

    scores = {}

    for name, predictions in variants.items():
        score = macro_f1(
            y_validation,
            predictions,
        )

        scores[name] = float(score)

        print(
            f"{name}: {score:.8f} "
            f"({score - baseline_score:+.8f})"
        )

    # --------------------------------------------------
    # 8. SELECT BEST EXPERIMENT VARIANT
    # --------------------------------------------------

    best_name = max(
        scores,
        key=scores.get,
    )

    best_predictions = variants[best_name]
    best_score = scores[best_name]

    print("\nBest variant:", best_name)
    print("Best Macro-F1:", f"{best_score:.8f}")

    # --------------------------------------------------
    # 9. CLASSIFICATION REPORT
    # --------------------------------------------------

    report = classification_report(
        y_validation,
        best_predictions,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_validation,
            best_predictions,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_validation,
        best_predictions,
        labels=[0, 1, 2, 3],
    )

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "best_confusion_matrix.csv"
    )

    # --------------------------------------------------
    # 10. CHRONOLOGICAL STABILITY
    # --------------------------------------------------

    block_results = chronological_results(
        y_validation,
        best_predictions,
        validation["target_timestamp"],
    )

    print("\nChronological validation blocks:")

    for block in block_results:
        print(
            f"Block {block['block']}: "
            f"{block['macro_f1']:.6f}"
        )

    pd.DataFrame(block_results).to_csv(
        OUTPUT_DIR / "chronological_blocks.csv",
        index=False,
    )

    # --------------------------------------------------
    # 11. SAVE PREDICTIONS
    # --------------------------------------------------

    comparison = pd.DataFrame({
        "actual": y_validation,
        "baseline_prediction": baseline_predictions,
        "hs_prediction": hs_predictions,
        "mh_prediction": mh_predictions,
        "combined_prediction": combined_predictions,
        "mh_heavy_probability": mh_probability,
        "hs_severe_probability": hs_probability,
    })

    comparison.to_csv(
        OUTPUT_DIR / "prediction_comparison.csv",
        index=False,
    )

    # --------------------------------------------------
    # 12. SAVE SUMMARY
    # --------------------------------------------------

    summary = {
        "experiment": "Boundary-aware feature interactions",
        "baseline_macro_f1": float(baseline_score),
        "candidate_scores": scores,
        "best_variant": best_name,
        "best_macro_f1": float(best_score),
        "improvement": float(best_score - baseline_score),
        "target_macro_f1": 0.80,
        "target_reached": bool(best_score >= 0.80),
        "interaction_features": interaction_features,
        "total_features": len(feature_names),
        "chronological_blocks": block_results,
        "class_metrics": report,
        "test_set_used": False,
        "training_used_validation_for_early_stopping": False,
        "original_models_modified": False,
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    print("Baseline:", f"{baseline_score:.8f}")
    print("Best candidate:", f"{best_score:.8f}")
    print("Improvement:", f"{best_score - baseline_score:+.8f}")
    print("Target reached:", best_score >= 0.80)

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
