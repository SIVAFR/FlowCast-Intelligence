import json
from pathlib import Path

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

SPECIALIST_DIR = (
    ROOT / "outputs/congestion_heavy_severe_specialist"
)

SPECIALIST_PREDICTIONS = (
    SPECIALIST_DIR / "specialist_predictions.csv"
)

SPECIALIST_PROBABILITIES = (
    SPECIALIST_DIR / "specialist_adjusted_probabilities.npy"
)

OUTPUT_DIR = ROOT / "outputs/moderate_heavy_specialist"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_congestion_level_derived_30min"

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]

CLASS_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

HS_THRESHOLD = 0.41
RECOVERY_THRESHOLD = 0.82


def macro_f1(y, predictions):
    return f1_score(
        y,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )


def prepare_features(data, feature_names, cat_indices):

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


def reconstruct_current_best(validation, specialist_results, probabilities):

    original = specialist_results[
        "baseline_prediction"
    ].to_numpy(dtype=int)

    severe_probability = specialist_results[
        "specialist_severe_probability"
    ].to_numpy(dtype=float)

    predictions = original.copy()

    # Apply the Heavy-Severe specialist threshold.
    hs_mask = np.isin(original, [2, 3])

    predictions[hs_mask] = np.where(
        severe_probability[hs_mask] >= HS_THRESHOLD,
        3,
        2,
    )

    # Recover selected Moderate predictions.
    hs_mass = probabilities[:, 2] + probabilities[:, 3]

    moderate_probability = probabilities[:, 1]

    ratio = hs_mass / np.maximum(
        moderate_probability,
        1e-12,
    )

    promote = (
        (predictions == 1)
        & (ratio >= RECOVERY_THRESHOLD)
    )

    predictions[promote] = np.where(
        severe_probability[promote] >= HS_THRESHOLD,
        3,
        2,
    )

    return predictions


def main():

    print("=" * 70)
    print("FLOWCAST - MODERATE VS HEAVY SPECIALIST")
    print("=" * 70)

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    y_train = (
        train[TARGET]
        .map(CLASS_MAP)
        .to_numpy(dtype=int)
    )

    y_validation = (
        validation[TARGET]
        .map(CLASS_MAP)
        .to_numpy(dtype=int)
    )

    if not np.isin(y_train, [0, 1, 2, 3]).all():
        raise ValueError("Invalid training labels.")

    if not np.isin(y_validation, [0, 1, 2, 3]).all():
        raise ValueError("Invalid validation labels.")

    # --------------------------------------------------
    # 1. LOAD EXISTING FEATURE DEFINITION
    # --------------------------------------------------

    print("\nLoading existing CatBoost model...")

    base_model = CatBoostClassifier()
    base_model.load_model(str(CATBOOST_PATH))

    feature_names = list(base_model.feature_names_)
    cat_indices = base_model.get_cat_feature_indices()

    X_train = prepare_features(
        train,
        feature_names,
        cat_indices,
    )

    X_validation = prepare_features(
        validation,
        feature_names,
        cat_indices,
    )

    # --------------------------------------------------
    # 2. PREPARE MODERATE-HEAVY TRAINING DATA
    # --------------------------------------------------

    train_mask = np.isin(y_train, [1, 2])
    validation_mask = np.isin(y_validation, [1, 2])

    X_train_specialist = X_train.loc[train_mask]
    X_validation_specialist = X_validation.loc[validation_mask]

    y_train_specialist = (
        y_train[train_mask] == 2
    ).astype(int)

    y_validation_specialist = (
        y_validation[validation_mask] == 2
    ).astype(int)

    print("\nTraining examples:")
    print("Moderate:", int((y_train[train_mask] == 1).sum()))
    print("Heavy:", int((y_train[train_mask] == 2).sum()))

    print("\nValidation examples:", int(validation_mask.sum()))

    # --------------------------------------------------
    # 3. TRAIN SPECIALIST
    # --------------------------------------------------

    print("\nTraining Moderate-Heavy specialist...")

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
        str(OUTPUT_DIR / "moderate_heavy_specialist.cbm")
    )

    # --------------------------------------------------
    # 4. RECONSTRUCT CURRENT BEST PREDICTIONS
    # --------------------------------------------------

    print("\nReconstructing current best combined predictions...")

    specialist_results = pd.read_csv(SPECIALIST_PREDICTIONS)
    hs_probabilities = np.load(SPECIALIST_PROBABILITIES)

    if len(validation) != len(specialist_results):
        raise ValueError("Specialist predictions do not align.")

    if hs_probabilities.shape != (len(validation), 4):
        raise ValueError("Unexpected probability array shape.")

    current_best = reconstruct_current_best(
        validation,
        specialist_results,
        hs_probabilities,
    )

    baseline_score = macro_f1(
        y_validation,
        current_best,
    )

    print("Current best Macro-F1:", round(baseline_score, 6))

    # --------------------------------------------------
    # 5. GET MODERATE-HEAVY SPECIALIST PROBABILITIES
    # --------------------------------------------------

    print("\nGenerating specialist probabilities...")

    raw_probabilities = specialist.predict_proba(
        X_validation_specialist
    )

    class_ids = [
        int(value) for value in specialist.classes_
    ]

    heavy_index = class_ids.index(1)

    heavy_probability = raw_probabilities[:, heavy_index]

    pairwise_auc = roc_auc_score(
        y_validation[validation_mask] == 2,
        heavy_probability,
    )

    print("Moderate-Heavy specialist ROC-AUC:",
          round(pairwise_auc, 6))

    # --------------------------------------------------
    # 6. THRESHOLD SWEEP
    # --------------------------------------------------

    print("\nTesting decision thresholds...")

    thresholds = np.round(
        np.arange(0.30, 0.801, 0.01),
        2,
    )

    sweep = []

    best_score = -1
    best_threshold = None
    best_predictions = None

    for threshold in thresholds:

        predictions = current_best.copy()

        # Only reconsider current Moderate/Heavy predictions.
        eligible = np.isin(current_best, [1, 2])

        predictions[eligible] = np.where(
            heavy_probability[
                np.isin(current_best[validation_mask], [1, 2])
            ] >= threshold,
            2,
            1,
        ) if False else predictions[eligible]

        # Explicit alignment of specialist probabilities
        # with eligible validation rows.
        eligible_indices = np.where(eligible)[0]

        eligible_specialist_probability = specialist.predict_proba(
            X_validation.iloc[eligible_indices]
        )[:, heavy_index]

        predictions[eligible_indices] = np.where(
            eligible_specialist_probability >= threshold,
            2,
            1,
        )

        score = macro_f1(
            y_validation,
            predictions,
        )

        sweep.append({
            "threshold": float(threshold),
            "macro_f1": float(score),
            "improvement": float(score - baseline_score),
            "eligible_rows": int(eligible.sum()),
        })

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_predictions = predictions.copy()

    sweep_df = pd.DataFrame(sweep)

    sweep_df.to_csv(
        OUTPUT_DIR / "threshold_sweep.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("MODERATE-HEAVY SPECIALIST RESULTS")
    print("=" * 70)

    print("Current best:", round(baseline_score, 6))
    print("Best threshold:", best_threshold)
    print("New Macro-F1:", round(best_score, 6))
    print("Improvement:", round(best_score - baseline_score, 6))

    print("\nTop 10 thresholds:")

    print(
        sweep_df.sort_values(
            "macro_f1",
            ascending=False,
        ).head(10).to_string(index=False)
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

    print("\nConfusion matrix:")

    print(
        confusion_matrix(
            y_validation,
            best_predictions,
            labels=[0, 1, 2, 3],
        )
    )

    # --------------------------------------------------
    # 8. CHRONOLOGICAL STABILITY
    # --------------------------------------------------

    timestamps = pd.to_datetime(validation["target_timestamp"])

    order = np.argsort(timestamps.to_numpy())
    blocks = np.array_split(order, 4)

    block_results = []

    print("\nChronological block results:")

    for number, indices in enumerate(blocks, start=1):

        before = macro_f1(
            y_validation[indices],
            current_best[indices],
        )

        after = macro_f1(
            y_validation[indices],
            best_predictions[indices],
        )

        change = after - before

        block_results.append({
            "block": number,
            "baseline_macro_f1": float(before),
            "specialist_macro_f1": float(after),
            "improvement": float(change),
        })

        print(
            f"Block {number}: "
            f"{before:.5f} -> {after:.5f} "
            f"({change:+.5f})"
        )

    pd.DataFrame(block_results).to_csv(
        OUTPUT_DIR / "chronological_blocks.csv",
        index=False,
    )

    # --------------------------------------------------
    # 9. SAVE SUMMARY
    # --------------------------------------------------

    summary = {
        "experiment": "Moderate-Heavy binary specialist",
        "baseline_macro_f1": float(baseline_score),
        "specialist_macro_f1": float(best_score),
        "best_threshold": best_threshold,
        "improvement": float(best_score - baseline_score),
        "specialist_pairwise_auc": float(pairwise_auc),
        "target": 0.80,
        "target_reached": bool(best_score >= 0.80),
        "chronological_blocks": block_results,
        "test_set_used": False,
        "original_models_modified": False,
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nFINAL SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()