
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "congestion_error_diagnostics_2026-11-10"
    / "all_validation_predictions.csv"
)

SPECIALIST_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "severe_transition_specialist_experiment_01"
    / "predictions"
    / "validation_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "severe_specialist_integration_evaluation_01"
)

THRESHOLD = 0.50
EXPECTED_BASELINE_MACRO_F1 = 0.7634166269
BASELINE_TOLERANCE = 0.00001

CLASSES = ["Free-flow", "Moderate", "Heavy", "Severe"]

INVESTIGATED_HOURS = [7, 8, 9, 17, 18]


# ============================================================
# HELPERS
# ============================================================

def stop(message):
    print("\nSTOP:", message)
    sys.exit(1)


def normalize_class(value):
    if pd.isna(value):
        return None

    value = str(value).strip().lower()
    value = value.replace("_", "-").replace(" ", "-")

    aliases = {
        "freeflow": "Free-flow",
        "free-flow": "Free-flow",
        "free-flowing": "Free-flow",
        "moderate": "Moderate",
        "heavy": "Heavy",
        "severe": "Severe",
    }

    return aliases.get(value)


def normalize_timestamp(series):
    return pd.to_datetime(series, errors="coerce")


def calculate_metrics(actual, predicted, label):
    macro_f1 = f1_score(
        actual,
        predicted,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    accuracy = accuracy_score(actual, predicted)

    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=CLASSES,
        zero_division=0,
    )

    per_class = {}

    for i, class_name in enumerate(CLASSES):
        per_class[class_name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    report = classification_report(
        actual,
        predicted,
        labels=CLASSES,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=CLASSES,
    )

    return {
        "name": label,
        "macro_f1": float(macro_f1),
        "accuracy": float(accuracy),
        "per_class": per_class,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("SEVERE SPECIALIST INTEGRATION EVALUATION")
print("=" * 70)

if not ORIGINAL_FILE.exists():
    stop(f"Original predictions file not found: {ORIGINAL_FILE}")

if not SPECIALIST_FILE.exists():
    stop(f"Specialist predictions file not found: {SPECIALIST_FILE}")

original = pd.read_csv(ORIGINAL_FILE)
specialist = pd.read_csv(SPECIALIST_FILE)

print("\n===== INPUT DATA =====")
print("Original rows:", len(original))
print("Specialist rows:", len(specialist))

required_original = [
    "road_id",
    "timestamp",
    "actual_class",
    "blend_60_40_prediction",
    "congestion_level_derived",
    "target_congestion_level_derived_30min",
]

required_specialist = [
    "road_id",
    "timestamp",
    "actual_binary",
    "specialist_probability_severe",
    "analysis_hour",
]

missing_original = [
    col for col in required_original if col not in original.columns
]

missing_specialist = [
    col for col in required_specialist if col not in specialist.columns
]

if missing_original:
    stop(f"Missing original columns: {missing_original}")

if missing_specialist:
    stop(f"Missing specialist columns: {missing_specialist}")


# ============================================================
# NORMALIZE AND VALIDATE KEYS
# ============================================================

original["_road_key"] = original["road_id"].astype(str).str.strip()
specialist["_road_key"] = specialist["road_id"].astype(str).str.strip()

original["_timestamp_key"] = normalize_timestamp(original["timestamp"])
specialist["_timestamp_key"] = normalize_timestamp(specialist["timestamp"])

if original["_timestamp_key"].isna().any():
    stop("Invalid timestamps found in original predictions.")

if specialist["_timestamp_key"].isna().any():
    stop("Invalid timestamps found in specialist predictions.")

key_columns = ["_road_key", "_timestamp_key"]

if original.duplicated(key_columns).any():
    stop("Duplicate original road_id/timestamp keys detected.")

if specialist.duplicated(key_columns).any():
    stop("Duplicate specialist road_id/timestamp keys detected.")

original["actual_normalized"] = original["actual_class"].apply(
    normalize_class
)

original["baseline_normalized"] = original[
    "blend_60_40_prediction"
].apply(normalize_class)

original["future_target_normalized"] = original[
    "target_congestion_level_derived_30min"
].apply(normalize_class)

if original[
    ["actual_normalized", "baseline_normalized", "future_target_normalized"]
].isna().any().any():
    stop("Unrecognized or missing class labels found in original data.")

unknown_classes = (
    set(original["actual_normalized"].unique())
    | set(original["baseline_normalized"].unique())
) - set(CLASSES)

if unknown_classes:
    stop(f"Unexpected class labels: {unknown_classes}")

# Verify the original actual labels against the future target.
actual_target_mismatches = (
    original["actual_normalized"]
    != original["future_target_normalized"]
).sum()

print("\n===== ORIGINAL LABEL VALIDATION =====")
print("Actual vs future target mismatches:", actual_target_mismatches)

if actual_target_mismatches != 0:
    stop("Original actual labels do not consistently match future targets.")


# ============================================================
# VERIFY BASELINE BEFORE INTEGRATION
# ============================================================

baseline_actual = original["actual_normalized"]
baseline_prediction = original["baseline_normalized"]

baseline_metrics = calculate_metrics(
    baseline_actual,
    baseline_prediction,
    "Original 60:40 ensemble",
)

print("\n===== BASELINE REPRODUCTION =====")
print("Calculated Macro-F1:", baseline_metrics["macro_f1"])
print("Expected Macro-F1:  ", EXPECTED_BASELINE_MACRO_F1)
print(
    "Absolute difference:",
    abs(
        baseline_metrics["macro_f1"]
        - EXPECTED_BASELINE_MACRO_F1
    ),
)

if (
    abs(
        baseline_metrics["macro_f1"]
        - EXPECTED_BASELINE_MACRO_F1
    )
    > BASELINE_TOLERANCE
):
    stop(
        "Original baseline did not reproduce within tolerance. "
        "Do not evaluate specialist integration until this is investigated."
    )


# ============================================================
# MERGE SPECIALIST PREDICTIONS
# ============================================================

specialist_subset = specialist[
    key_columns
    + [
        "actual_binary",
        "specialist_probability_severe",
        "analysis_hour",
    ]
].copy()

merged = original.merge(
    specialist_subset,
    on=key_columns,
    how="left",
    validate="one_to_one",
    indicator=True,
)

matched = merged["_merge"] == "both"

matched_count = int(matched.sum())

print("\n===== MERGE VALIDATION =====")
print("Original rows:", len(original))
print("Matched specialist rows:", matched_count)
print("Unmatched original rows:", int((~matched).sum()))

if matched_count != len(specialist):
    stop("Specialist merge count does not match specialist input row count.")

if matched_count != 1234:
    print("WARNING: Specialist matched row count differs from audited count.")


# ============================================================
# VERIFY SPECIALIST TARGETS
# ============================================================

matched_rows = merged.loc[matched].copy()

expected_binary = (
    matched_rows["future_target_normalized"] == "Severe"
).astype(int)

binary_mismatches = (
    expected_binary.to_numpy()
    != matched_rows["actual_binary"].astype(int).to_numpy()
).sum()

print("\n===== SPECIALIST TARGET VALIDATION =====")
print("Binary target mismatches:", int(binary_mismatches))

if binary_mismatches != 0:
    stop("Specialist binary targets do not match original future labels.")

probabilities = pd.to_numeric(
    matched_rows["specialist_probability_severe"],
    errors="coerce",
)

if probabilities.isna().any():
    stop("Missing or invalid specialist probabilities detected.")

if ((probabilities < 0) | (probabilities > 1)).any():
    stop("Specialist probabilities outside the [0, 1] range.")

if matched_rows["analysis_hour"].isna().any():
    stop("Missing specialist analysis_hour values detected.")


# ============================================================
# APPLY FIXED SPECIALIST RULE
# ============================================================

merged["integrated_prediction"] = merged["baseline_normalized"]

eligible = (
    matched
    & (merged["congestion_level_derived"].apply(normalize_class) == "Severe")
    & (merged["analysis_hour"].isin(INVESTIGATED_HOURS))
    & (merged["baseline_normalized"].isin(["Heavy", "Severe"]))
)

eligible_count = int(eligible.sum())

print("\n===== INTEGRATION ELIGIBILITY =====")
print("Eligible rows:", eligible_count)

if eligible_count != 1227:
    stop(
        f"Expected 1227 eligible rows based on the audit, "
        f"but found {eligible_count}. Investigate before proceeding."
    )

eligible_probabilities = pd.to_numeric(
    merged.loc[eligible, "specialist_probability_severe"],
    errors="coerce",
)

if eligible_probabilities.isna().any():
    stop("Eligible rows contain missing specialist probabilities.")

# Fixed threshold chosen before this evaluation.
merged.loc[
    eligible & (merged["specialist_probability_severe"] >= THRESHOLD),
    "integrated_prediction",
] = "Severe"

merged.loc[
    eligible & (merged["specialist_probability_severe"] < THRESHOLD),
    "integrated_prediction",
] = "Heavy"

changed = (
    merged["integrated_prediction"]
    != merged["baseline_normalized"]
)

print("Predictions changed:", int(changed.sum()))
print("Predictions unchanged:", int((~changed).sum()))

print("\nSpecialist decisions:")
print(
    merged.loc[eligible, "integrated_prediction"]
    .value_counts()
    .to_string()
)


# ============================================================
# FOUR-CLASS EVALUATION
# ============================================================

integrated_metrics = calculate_metrics(
    merged["actual_normalized"],
    merged["integrated_prediction"],
    "Specialist-assisted ensemble",
)

print("\n===== OVERALL RESULTS =====")
print(f"Original Macro-F1:   {baseline_metrics['macro_f1']:.10f}")
print(f"Integrated Macro-F1: {integrated_metrics['macro_f1']:.10f}")

improvement = (
    integrated_metrics["macro_f1"]
    - baseline_metrics["macro_f1"]
)

print(f"Macro-F1 difference: {improvement:+.10f}")

print("\n===== PER-CLASS COMPARISON =====")

for class_name in CLASSES:
    base_f1 = baseline_metrics["per_class"][class_name]["f1"]
    new_f1 = integrated_metrics["per_class"][class_name]["f1"]

    print(
        f"{class_name:12s} "
        f"Baseline={base_f1:.6f} "
        f"Integrated={new_f1:.6f} "
        f"Difference={new_f1 - base_f1:+.6f}"
    )

print("\n===== BASELINE CONFUSION MATRIX =====")
print(pd.DataFrame(
    baseline_metrics["confusion_matrix"],
    index=CLASSES,
    columns=CLASSES,
))

print("\n===== INTEGRATED CONFUSION MATRIX =====")
print(pd.DataFrame(
    integrated_metrics["confusion_matrix"],
    index=CLASSES,
    columns=CLASSES,
))


# ============================================================
# SAVE SEPARATE EVALUATION ARTIFACTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Keep all original columns and add separate evaluation columns.
output_predictions = merged.drop(
    columns=["_merge"],
    errors="ignore",
).copy()

output_predictions.to_csv(
    OUTPUT_DIR / "specialist_integrated_validation_predictions.csv",
    index=False,
)

summary = {
    "experiment": "current_severe_transition_specialist_integration_01",
    "threshold": THRESHOLD,
    "investigated_hours": INVESTIGATED_HOURS,
    "original_rows": int(len(original)),
    "specialist_rows": int(len(specialist)),
    "matched_rows": matched_count,
    "eligible_rows": eligible_count,
    "changed_predictions": int(changed.sum()),
    "baseline": baseline_metrics,
    "integrated": integrated_metrics,
    "macro_f1_difference": float(improvement),
    "target_macro_f1": 0.80,
    "reached_target": bool(integrated_metrics["macro_f1"] >= 0.80),
}

with open(
    OUTPUT_DIR / "integration_evaluation_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)

comparison_rows = []

for class_name in CLASSES:
    base = baseline_metrics["per_class"][class_name]
    new = integrated_metrics["per_class"][class_name]

    comparison_rows.append({
        "class": class_name,
        "baseline_precision": base["precision"],
        "integrated_precision": new["precision"],
        "baseline_recall": base["recall"],
        "integrated_recall": new["recall"],
        "baseline_f1": base["f1"],
        "integrated_f1": new["f1"],
        "f1_difference": new["f1"] - base["f1"],
        "support": base["support"],
    })

pd.DataFrame(comparison_rows).to_csv(
    OUTPUT_DIR / "per_class_comparison.csv",
    index=False,
)

print("\n===== SAVED ARTIFACTS =====")
print(OUTPUT_DIR)
print(" - specialist_integrated_validation_predictions.csv")
print(" - integration_evaluation_summary.json")
print(" - per_class_comparison.csv")

print("\n===== FINAL INTERPRETATION =====")

if improvement > 0:
    print("The specialist improved overall four-class Macro-F1.")
elif improvement < 0:
    print("The specialist reduced overall four-class Macro-F1.")
else:
    print("The specialist produced no overall Macro-F1 change.")

if integrated_metrics["macro_f1"] >= 0.80:
    print("The 0.80 Macro-F1 target was reached on validation.")
else:
    print("The 0.80 Macro-F1 target was NOT reached.")

print("\nEvaluation complete.")
print("No models retrained.")
print("Original predictions and frozen models were not modified.")
