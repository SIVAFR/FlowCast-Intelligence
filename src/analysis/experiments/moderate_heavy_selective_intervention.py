import json
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, confusion_matrix


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/model_ready/30min/validation.csv"

SPECIALIST_PATH = (
    ROOT / "outputs/moderate_heavy_specialist/"
    "moderate_heavy_specialist.cbm"
)

HS_RESULTS_PATH = (
    ROOT / "outputs/congestion_heavy_severe_specialist/"
    "specialist_predictions.csv"
)

HS_PROBABILITIES_PATH = (
    ROOT / "outputs/congestion_heavy_severe_specialist/"
    "specialist_adjusted_probabilities.npy"
)

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

OUTPUT_DIR = ROOT / "outputs/moderate_heavy_selective_intervention"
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


def macro_f1(y, predictions):
    return f1_score(
        y,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )


def main():

    print("=" * 70)
    print("FLOWCAST - MODERATE/HEAVY SELECTIVE INTERVENTION")
    print("=" * 70)

    data = pd.read_csv(DATA_PATH)

    hs_results = pd.read_csv(HS_RESULTS_PATH)
    hs_probabilities = np.load(HS_PROBABILITIES_PATH)

    if len(data) != len(hs_results):
        raise ValueError("Validation rows do not align.")

    y = (
        data[TARGET]
        .map(CLASS_MAP)
        .to_numpy(dtype=int)
    )

    if hs_probabilities.shape != (len(data), 4):
        raise ValueError("Unexpected probability array shape.")

    # --------------------------------------------------
    # 1. RECONSTRUCT THE CURRENT BEST PREDICTIONS
    # --------------------------------------------------

    original = hs_results[
        "baseline_prediction"
    ].to_numpy(dtype=int)

    severe_probability = hs_results[
        "specialist_severe_probability"
    ].to_numpy(dtype=float)

    current_best = original.copy()

    # Heavy-Severe specialist threshold.
    hs_mask = np.isin(original, [2, 3])

    current_best[hs_mask] = np.where(
        severe_probability[hs_mask] >= HS_THRESHOLD,
        3,
        2,
    )

    # Moderate recovery.
    hs_mass = hs_probabilities[:, 2] + hs_probabilities[:, 3]
    moderate_probability = hs_probabilities[:, 1]

    ratio = hs_mass / np.maximum(
        moderate_probability,
        1e-12,
    )

    promote = (
        (current_best == 1)
        & (ratio >= RECOVERY_THRESHOLD)
    )

    current_best[promote] = np.where(
        severe_probability[promote] >= HS_THRESHOLD,
        3,
        2,
    )

    baseline_score = macro_f1(y, current_best)

    print("\nReconstructed current best:", round(baseline_score, 6))

    # --------------------------------------------------
    # 2. LOAD MODERATE-HEAVY SPECIALIST
    # --------------------------------------------------

    print("\nLoading Moderate-Heavy specialist...")

    specialist = CatBoostClassifier()
    specialist.load_model(str(SPECIALIST_PATH))

    feature_names = list(specialist.feature_names_)
    cat_indices = specialist.get_cat_feature_indices()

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

    # --------------------------------------------------
    # 3. GET HEAVY PROBABILITY
    # --------------------------------------------------

    print("\nGenerating specialist probabilities...")

    raw_probability = specialist.predict_proba(X)

    class_ids = [
        int(value) for value in specialist.classes_
    ]

    heavy_index = class_ids.index(1)

    heavy_probability = raw_probability[:, heavy_index]

    # Only predictions currently classified as Moderate or Heavy.
    eligible = np.isin(current_best, [1, 2])

    eligible_indices = np.where(eligible)[0]

    print("Eligible predictions:", len(eligible_indices))

    # --------------------------------------------------
    # 4. SELECTIVE INTERVENTION SWEEP
    # --------------------------------------------------

    print("\nTesting confidence margins...")

    margins = np.round(np.arange(0.05, 0.451, 0.01), 2)

    sweep = []

    best_score = baseline_score
    best_margin = None
    best_predictions = current_best.copy()

    for margin in margins:

        predictions = current_best.copy()

        # High confidence Heavy.
        predict_heavy = (
            eligible
            & (heavy_probability >= 0.50 + margin)
        )

        # High confidence Moderate.
        predict_moderate = (
            eligible
            & (heavy_probability <= 0.50 - margin)
        )

        predictions[predict_heavy] = 2
        predictions[predict_moderate] = 1

        changed = int(
            np.sum(predictions != current_best)
        )

        score = macro_f1(y, predictions)

        sweep.append({
            "confidence_margin": float(margin),
            "heavy_probability_cutoff": float(0.50 + margin),
            "moderate_probability_cutoff": float(0.50 - margin),
            "changed_predictions": changed,
            "macro_f1": float(score),
            "improvement": float(score - baseline_score),
        })

        if score > best_score:
            best_score = score
            best_margin = float(margin)
            best_predictions = predictions.copy()

    sweep_df = pd.DataFrame(sweep)

    sweep_df.to_csv(
        OUTPUT_DIR / "selective_intervention_sweep.csv",
        index=False,
    )

    # --------------------------------------------------
    # 5. RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("SELECTIVE INTERVENTION RESULTS")
    print("=" * 70)

    print("Current best:", round(baseline_score, 6))
    print("Best margin:", best_margin)
    print("New Macro-F1:", round(best_score, 6))
    print("Improvement:", round(best_score - baseline_score, 6))

    print("\nTop 10 margins:")

    print(
        sweep_df.sort_values(
            "macro_f1",
            ascending=False,
        ).head(10).to_string(index=False)
    )

    print("\nConfusion matrix:")

    print(
        confusion_matrix(
            y,
            best_predictions,
            labels=[0, 1, 2, 3],
        )
    )

    # --------------------------------------------------
    # 6. CHRONOLOGICAL BLOCK CHECK
    # --------------------------------------------------

    timestamps = pd.to_datetime(data["target_timestamp"])

    order = np.argsort(timestamps.to_numpy())
    blocks = np.array_split(order, 4)

    block_results = []

    print("\nChronological block results:")

    for number, indices in enumerate(blocks, start=1):

        before = macro_f1(
            y[indices],
            current_best[indices],
        )

        after = macro_f1(
            y[indices],
            best_predictions[indices],
        )

        change = after - before

        block_results.append({
            "block": number,
            "baseline_macro_f1": float(before),
            "selective_macro_f1": float(after),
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
    # 7. SAVE SUMMARY
    # --------------------------------------------------

    summary = {
        "experiment": "Moderate-Heavy selective intervention",
        "baseline_macro_f1": float(baseline_score),
        "best_macro_f1": float(best_score),
        "best_confidence_margin": best_margin,
        "improvement": float(best_score - baseline_score),
        "target": 0.80,
        "target_reached": bool(best_score >= 0.80),
        "chronological_blocks": block_results,
        "test_set_used": False,
        "specialist_retrained": False,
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