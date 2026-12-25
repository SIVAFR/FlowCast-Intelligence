
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]

BASELINE_PATH = (
    ROOT / "outputs/congestion_error_diagnostics_2026-11-10/"
    "all_validation_predictions.csv"
)
HYBRID_PATH = (
    ROOT / "outputs/congestion_unified_optimization/"
    "validation_predictions.csv"
)
SPECIALIST_PATH = (
    ROOT / "outputs/severe_transition_specialist_experiment_01/"
    "predictions/validation_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/severe_specialist_threshold_calibration"
)

CLASS_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

CLASS_IDS = [0, 1, 2, 3]
CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]
SPECIALIST_HOURS = [7, 8, 9, 17, 18]

EXPECTED_HYBRID_SCORE = 0.7681789300997784
THRESHOLDS = np.round(np.arange(0.20, 0.801, 0.025), 3)


def macro_f1(y, pred):
    return float(
        f1_score(
            y,
            pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        )
    )


def evaluate_threshold(frame, threshold):
    prediction = frame["hybrid_prediction"].to_numpy(dtype=int).copy()

    eligible = frame["eligible"].to_numpy(dtype=bool)
    probabilities = frame[
        "specialist_probability_severe"
    ].to_numpy(dtype=float)

    promote_severe = eligible & (probabilities >= threshold)
    promote_heavy = eligible & (probabilities < threshold)

    prediction[promote_severe] = 3
    prediction[promote_heavy] = 2

    actual = frame["actual"].to_numpy(dtype=int)

    changed = prediction != frame[
        "hybrid_prediction"
    ].to_numpy(dtype=int)

    original_correct = (
        frame["hybrid_prediction"].to_numpy(dtype=int) == actual
    )
    adjusted_correct = prediction == actual

    corrected = (~original_correct) & adjusted_correct
    regressed = original_correct & (~adjusted_correct)

    return {
        "threshold": float(threshold),
        "macro_f1": macro_f1(actual, prediction),
        "changed": int(changed.sum()),
        "corrected": int(corrected.sum()),
        "regressed": int(regressed.sum()),
        "net_correct": int(corrected.sum() - regressed.sum()),
        "predictions": prediction,
    }


def main():

    print("=" * 72)
    print("SEVERE SPECIALIST - CHRONOLOGICAL THRESHOLD CALIBRATION")
    print("=" * 72)

    # 1. Load existing predictions only.

    base = pd.read_csv(BASELINE_PATH)
    hybrid = pd.read_csv(HYBRID_PATH)
    specialist = pd.read_csv(SPECIALIST_PATH)

    keys = ["road_id", "timestamp"]

    if len(base) != len(hybrid):
        raise ValueError("Baseline/hybrid row count mismatch.")

    if base.duplicated(keys).any():
        raise ValueError("Duplicate baseline keys.")

    if specialist.duplicated(keys).any():
        raise ValueError("Duplicate specialist keys.")

    actual = base["actual_class"].map(CLASS_MAP)

    if actual.isna().any():
        raise ValueError("Invalid actual labels.")

    actual = actual.to_numpy(dtype=int)

    if not np.array_equal(
        actual,
        hybrid["actual"].to_numpy(dtype=int),
    ):
        raise ValueError("Actual labels do not align.")

    if not np.array_equal(
        hybrid["legacy_prediction"].to_numpy(dtype=int),
        hybrid["unified_prediction"].to_numpy(dtype=int),
    ):
        raise ValueError("Unified and legacy predictions differ.")

    hybrid_prediction = hybrid[
        "unified_prediction"
    ].to_numpy(dtype=int)

    original_score = macro_f1(actual, hybrid_prediction)

    if abs(original_score - EXPECTED_HYBRID_SCORE) > 1e-8:
        raise ValueError(
            f"Unexpected hybrid score: {original_score}"
        )

    # 2. Create keyed evaluation table.

    evaluation = base[
        [
            "road_id",
            "timestamp",
            "actual_class",
            "congestion_level_derived",
            "hour",
        ]
    ].copy()

    evaluation["actual"] = actual
    evaluation["hybrid_prediction"] = hybrid_prediction

    evaluation = evaluation.merge(
        specialist[
            keys + [
                "actual_binary",
                "specialist_probability_severe",
                "specialist_prediction",
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )

    matched = evaluation["_merge"].eq("both")

    if int(matched.sum()) != len(specialist):
        raise ValueError("Some specialist rows did not match.")

    evaluation.drop(columns=["_merge"], inplace=True)

    # 3. Validate specialist outputs.

    probabilities = evaluation.loc[
        matched, "specialist_probability_severe"
    ]

    if probabilities.isna().any():
        raise ValueError("Missing specialist probabilities.")

    if not probabilities.between(0, 1).all():
        raise ValueError("Invalid specialist probabilities.")

    expected_binary = (
        evaluation.loc[matched, "actual"].to_numpy(dtype=int) == 3
    ).astype(int)

    stored_binary = evaluation.loc[
        matched, "actual_binary"
    ].to_numpy(dtype=int)

    if not np.array_equal(expected_binary, stored_binary):
        raise ValueError("Specialist binary targets mismatch.")

    stored_prediction = evaluation.loc[
        matched, "specialist_prediction"
    ].to_numpy(dtype=int)

    expected_prediction = (
        probabilities.to_numpy() >= 0.50
    ).astype(int)

    if not np.array_equal(stored_prediction, expected_prediction):
        raise ValueError("Specialist stored predictions mismatch.")

    # 4. Existing eligibility rule.

    evaluation["eligible"] = (
        matched
        & evaluation["congestion_level_derived"].eq("Severe")
        & evaluation["hour"].isin(SPECIALIST_HOURS)
        & evaluation["hybrid_prediction"].isin([2, 3])
    )

    evaluation["timestamp"] = pd.to_datetime(
        evaluation["timestamp"],
        errors="raise",
    )

    # 5. Chronological calibration/holdout split.
    # Keep every road at the same timestamp in the same partition.

    unique_timestamps = np.sort(
        evaluation["timestamp"].unique()
    )

    if len(unique_timestamps) < 10:
        raise ValueError("Insufficient unique timestamps.")

    split_index = int(len(unique_timestamps) * 0.60)

    split_index = max(
        1,
        min(split_index, len(unique_timestamps) - 1),
    )

    cutoff = unique_timestamps[split_index]

    calibration = evaluation[
        evaluation["timestamp"] < cutoff
    ].copy()

    holdout = evaluation[
        evaluation["timestamp"] >= cutoff
    ].copy()

    if calibration.empty or holdout.empty:
        raise ValueError("Invalid chronological split.")

    if calibration["timestamp"].max() >= holdout["timestamp"].min():
        raise ValueError("Chronological leakage detected.")

    print("\nChronological split")
    print("Calibration rows:", len(calibration))
    print("Holdout rows:", len(holdout))
    print("Cutoff:", cutoff)

    print(
        "Calibration specialist eligible:",
        int(calibration["eligible"].sum()),
    )
    print(
        "Holdout specialist eligible:",
        int(holdout["eligible"].sum()),
    )

    # 6. Select threshold using calibration only.

    calibration_results = []

    for threshold in THRESHOLDS:
        result = evaluate_threshold(calibration, threshold)

        calibration_results.append({
            key: value
            for key, value in result.items()
            if key != "predictions"
        })

    calibration_table = pd.DataFrame(calibration_results)

    # Prefer higher Macro-F1, then fewer changes,
    # then a threshold closer to the original 0.50.

    calibration_table["distance_from_050"] = (
        calibration_table["threshold"] - 0.50
    ).abs()

    calibration_table = calibration_table.sort_values(
        [
            "macro_f1",
            "changed",
            "distance_from_050",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    selected_threshold = float(
        calibration_table.iloc[0]["threshold"]
    )

    # 7. Evaluate selected threshold on untouched later period.

    selected_holdout = evaluate_threshold(
        holdout,
        selected_threshold,
    )

    baseline_holdout = evaluate_threshold(
        holdout,
        1.01,
    )

    # Threshold 1.01 disables all specialist changes.
    # The specialist probabilities are guaranteed <= 1.

    fixed_050_holdout = evaluate_threshold(
        holdout,
        0.50,
    )

    selected_full = evaluate_threshold(
        evaluation,
        selected_threshold,
    )

    fixed_050_full = evaluate_threshold(
        evaluation,
        0.50,
    )

    # 8. Save threshold analysis.

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    calibration_table.to_csv(
        OUTPUT_DIR / "calibration_threshold_results.csv",
        index=False,
    )

    holdout_results = []

    for threshold in THRESHOLDS:
        result = evaluate_threshold(holdout, threshold)

        holdout_results.append({
            key: value
            for key, value in result.items()
            if key != "predictions"
        })

    pd.DataFrame(holdout_results).to_csv(
        OUTPUT_DIR / "holdout_threshold_diagnostics.csv",
        index=False,
    )

    selected_predictions = evaluation[
        "hybrid_prediction"
    ].to_numpy(dtype=int).copy()

    eligible = evaluation["eligible"].to_numpy(dtype=bool)

    selected_predictions[
        eligible
    ] = np.where(
        evaluation.loc[
            eligible, "specialist_probability_severe"
        ].to_numpy(dtype=float) >= selected_threshold,
        3,
        2,
    )

    evaluation["selected_threshold_prediction"] = (
        selected_predictions
    )

    evaluation["selected_threshold_changed"] = (
        selected_predictions
        != evaluation["hybrid_prediction"].to_numpy(dtype=int)
    )

    evaluation.to_csv(
        OUTPUT_DIR / "selected_threshold_predictions.csv",
        index=False,
    )

    summary = {
        "experiment": "Chronological severe specialist threshold calibration",
        "validation_rows": int(len(evaluation)),
        "specialist_rows": int(len(specialist)),
        "matched_rows": int(matched.sum()),
        "eligible_rows": int(evaluation["eligible"].sum()),
        "calibration_rows": int(len(calibration)),
        "holdout_rows": int(len(holdout)),
        "cutoff_timestamp": str(cutoff),
        "threshold_candidates": THRESHOLDS.tolist(),
        "selected_threshold": selected_threshold,
        "calibration_macro_f1_at_selected_threshold": float(
            calibration_table.iloc[0]["macro_f1"]
        ),
        "holdout_hybrid_macro_f1": float(
            baseline_holdout["macro_f1"]
        ),
        "holdout_selected_macro_f1": float(
            selected_holdout["macro_f1"]
        ),
        "holdout_selected_delta": float(
            selected_holdout["macro_f1"]
            - baseline_holdout["macro_f1"]
        ),
        "holdout_fixed_050_macro_f1": float(
            fixed_050_holdout["macro_f1"]
        ),
        "holdout_fixed_050_delta": float(
            fixed_050_holdout["macro_f1"]
            - baseline_holdout["macro_f1"]
        ),
        "full_validation_hybrid_macro_f1": original_score,
        "full_validation_fixed_050_macro_f1": float(
            fixed_050_full["macro_f1"]
        ),
        "full_validation_selected_macro_f1": float(
            selected_full["macro_f1"]
        ),
        "full_validation_selected_delta": float(
            selected_full["macro_f1"] - original_score
        ),
        "holdout_corrected": selected_holdout["corrected"],
        "holdout_regressed": selected_holdout["regressed"],
        "holdout_net_correct": selected_holdout["net_correct"],
        "test_set_used": False,
        "models_retrained": False,
        "frozen_models_modified": False,
    }

    with open(
        OUTPUT_DIR / "threshold_calibration_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # 9. Print results.

    print("\n" + "=" * 65)
    print("THRESHOLD CALIBRATION RESULTS")
    print("=" * 65)

    print("Original hybrid full validation:", f"{original_score:.8f}")
    print("Selected threshold:", selected_threshold)

    print(
        "\nCalibration Macro-F1:",
        f"{calibration_table.iloc[0]['macro_f1']:.8f}",
    )

    print("\nHOLDOUT COMPARISON")
    print(
        "Hybrid:",
        f"{baseline_holdout['macro_f1']:.8f}",
    )
    print(
        "Selected specialist:",
        f"{selected_holdout['macro_f1']:.8f}",
    )
    print(
        "Selected specialist delta:",
        f"{selected_holdout['macro_f1'] - baseline_holdout['macro_f1']:+.8f}",
    )

    print(
        "Fixed 0.50 specialist:",
        f"{fixed_050_holdout['macro_f1']:.8f}",
    )
    print(
        "Fixed 0.50 delta:",
        f"{fixed_050_holdout['macro_f1'] - baseline_holdout['macro_f1']:+.8f}",
    )

    print("\nHoldout corrections:", selected_holdout["corrected"])
    print("Holdout regressions:", selected_holdout["regressed"])
    print("Holdout net correct:", selected_holdout["net_correct"])

    print("\nFULL VALIDATION - EXPLORATORY ONLY")
    print(
        "Selected threshold score:",
        f"{selected_full['macro_f1']:.8f}",
    )
    print(
        "Change from original:",
        f"{selected_full['macro_f1'] - original_score:+.8f}",
    )

    print("\nSaved to:", OUTPUT_DIR)
    print("No models retrained or modified.")
    print("Test set not used.")


if __name__ == "__main__":
    main()
