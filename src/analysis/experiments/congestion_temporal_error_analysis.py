
"""
FlowCast — Temporal and Weather Error Analysis

INPUT:
outputs/congestion_targeted_error_investigation/
    all_validation_diagnostics.csv

READ-ONLY INPUT.
Writes reports to a new output directory.
No model loading, training, or test-data access.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "outputs"
    / "congestion_targeted_error_investigation"
    / "all_validation_diagnostics.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "congestion_temporal_error_analysis"
)

CLASS_NAMES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}

CLASS_IDS = [0, 1, 2, 3]

EXPECTED_MACRO_F1 = 0.7681789301

ERROR_PAIRS = [
    (1, 2, "Moderate_to_Heavy"),
    (2, 3, "Heavy_to_Severe"),
    (3, 2, "Severe_to_Heavy"),
]


def calculate_metrics(group, dimension, category):
    """Calculate fixed-four-class metrics for one subgroup."""

    y_true = group["actual_class"].astype(int).to_numpy()
    y_pred = group["current_prediction"].astype(int).to_numpy()

    result = {
        "dimension": dimension,
        "category": str(category),
        "rows": len(group),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            y_true, y_pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        ),
        "macro_f1": f1_score(
            y_true, y_pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        ),
    }

    for class_id, class_name in CLASS_NAMES.items():
        result[f"actual_{class_name}_rows"] = int(
            (y_true == class_id).sum()
        )

        result[f"predicted_{class_name}_rows"] = int(
            (y_pred == class_id).sum()
        )

        result[f"{class_name}_precision"] = precision_score(
            y_true,
            y_pred,
            labels=[class_id],
            average="macro",
            zero_division=0,
        )

        result[f"{class_name}_recall"] = recall_score(
            y_true,
            y_pred,
            labels=[class_id],
            average="macro",
            zero_division=0,
        )

        result[f"{class_name}_f1"] = f1_score(
            y_true,
            y_pred,
            labels=[class_id],
            average="macro",
            zero_division=0,
        )

    return result


def analyse_dimension(df, column, output_name):
    """Generate subgroup metrics and targeted confusion-pair rates."""

    if column not in df.columns:
        print(f"Skipping {column}: column not available.")
        return None, None

    working = df.copy()

    working[column] = (
        working[column]
        .where(working[column].notna(), "__MISSING__")
        .astype(str)
    )

    metric_rows = []
    error_rows = []

    for category, group in working.groupby(column, sort=True):

        metric_rows.append(
            calculate_metrics(group, output_name, category)
        )

        actual = group["actual_class"].astype(int)
        predicted = group["current_prediction"].astype(int)

        for actual_id, predicted_id, pair_name in ERROR_PAIRS:

            actual_support = int((actual == actual_id).sum())

            error_count = int(
                (
                    (actual == actual_id)
                    & (predicted == predicted_id)
                ).sum()
            )

            error_rows.append({
                "dimension": output_name,
                "category": category,
                "error_pair": pair_name,
                "actual_class_support": actual_support,
                "error_count": error_count,
                "error_rate_within_actual_class": (
                    error_count / actual_support
                    if actual_support else np.nan
                ),
                "percentage_of_group": (
                    error_count / len(group)
                    if len(group) else np.nan
                ),
            })

    metrics_df = pd.DataFrame(metric_rows)
    errors_df = pd.DataFrame(error_rows)

    metrics_df.to_csv(
        OUTPUT_DIR / f"{output_name}_metrics.csv",
        index=False,
    )

    errors_df.to_csv(
        OUTPUT_DIR / f"{output_name}_error_pairs.csv",
        index=False,
    )

    return metrics_df, errors_df


def main():

    print("=" * 72)
    print("FLOWCAST — TEMPORAL AND WEATHER ERROR ANALYSIS")
    print("=" * 72)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required saved diagnostics not found:\n{INPUT_FILE}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n{OUTPUT_DIR}\n"
            "Rename or archive it before running again. "
            "Existing results will not be overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True)

    print("\nLoading saved validation diagnostics...")
    df = pd.read_csv(INPUT_FILE)

    required = [
        "actual_class",
        "current_prediction",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["actual_class"] = pd.to_numeric(
        df["actual_class"], errors="coerce"
    )

    df["current_prediction"] = pd.to_numeric(
        df["current_prediction"], errors="coerce"
    )

    if (
        df[required].isna().any().any()
        or not df["actual_class"].isin(CLASS_IDS).all()
        or not df["current_prediction"].isin(CLASS_IDS).all()
    ):
        raise ValueError("Invalid actual or predicted class values.")

    df["actual_class"] = df["actual_class"].astype(int)
    df["current_prediction"] = df["current_prediction"].astype(int)

    # ------------------------------------------------------
    # 1. VERIFY THE INCUMBENT
    # ------------------------------------------------------

    print("\n1. BENCHMARK VERIFICATION")

    y_true = df["actual_class"].to_numpy()
    y_pred = df["current_prediction"].to_numpy()

    overall_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )

    print(f"Validation rows: {len(df):,}")
    print(f"Reconstructed Macro-F1: {overall_f1:.10f}")

    if abs(overall_f1 - EXPECTED_MACRO_F1) > 1e-6:
        raise ValueError(
            "Saved diagnostics do not reproduce the incumbent. "
            "Stopping temporal analysis."
        )

    print("Incumbent verification: PASSED")

    # ------------------------------------------------------
    # 2. OVERALL CLASSIFICATION REPORT
    # ------------------------------------------------------

    print("\n2. OVERALL CLASSIFICATION METRICS")

    overall_rows = []

    for class_id, class_name in CLASS_NAMES.items():
        overall_rows.append({
            "class": class_name,
            "support": int((y_true == class_id).sum()),
            "precision": precision_score(
                y_true, y_pred,
                labels=[class_id],
                average="macro",
                zero_division=0,
            ),
            "recall": recall_score(
                y_true, y_pred,
                labels=[class_id],
                average="macro",
                zero_division=0,
            ),
            "f1": f1_score(
                y_true, y_pred,
                labels=[class_id],
                average="macro",
                zero_division=0,
            ),
        })

    overall_df = pd.DataFrame(overall_rows)

    overall_df.to_csv(
        OUTPUT_DIR / "overall_class_metrics.csv",
        index=False,
    )

    print(overall_df.round(4).to_string(index=False))

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_IDS,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{CLASS_NAMES[i]}" for i in CLASS_IDS],
        columns=[f"Predicted_{CLASS_NAMES[i]}" for i in CLASS_IDS],
    )

    matrix_df.to_csv(
        OUTPUT_DIR / "overall_confusion_matrix.csv"
    )

    # ------------------------------------------------------
    # 3. PREPARE TIME DIMENSIONS
    # ------------------------------------------------------

    print("\n3. PREPARING TIME DIMENSIONS")

    if "hour" not in df.columns and "timestamp" in df.columns:
        timestamps = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )
        df["hour"] = timestamps.dt.hour

    if (
        "day_of_week" not in df.columns
        and "timestamp" in df.columns
    ):
        timestamps = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )
        df["day_of_week"] = timestamps.dt.dayofweek

    if "hour" in df.columns:
        df["hour"] = pd.to_numeric(
            df["hour"], errors="coerce"
        )

    if "day_of_week" in df.columns:
        df["day_of_week"] = pd.to_numeric(
            df["day_of_week"], errors="coerce"
        )

    # ------------------------------------------------------
    # 4. HOURLY ANALYSIS
    # ------------------------------------------------------

    print("\n4. ERROR ANALYSIS BY HOUR")

    hour_metrics, hour_errors = analyse_dimension(
        df, "hour", "hour"
    )

    if hour_metrics is not None:
        print(
            hour_metrics[
                ["category", "rows", "accuracy", "macro_f1",
                 "Heavy_f1", "Severe_f1"]
            ].round(4).to_string(index=False)
        )

    # ------------------------------------------------------
    # 5. DAY-OF-WEEK ANALYSIS
    # ------------------------------------------------------

    print("\n5. ERROR ANALYSIS BY DAY OF WEEK")

    day_metrics, day_errors = analyse_dimension(
        df, "day_of_week", "day_of_week"
    )

    if day_metrics is not None:
        print(
            day_metrics[
                ["category", "rows", "accuracy", "macro_f1",
                 "Heavy_f1", "Severe_f1"]
            ].round(4).to_string(index=False)
        )

    # ------------------------------------------------------
    # 6. WEATHER ANALYSIS
    # ------------------------------------------------------

    print("\n6. ERROR ANALYSIS BY WEATHER")

    weather_metrics, weather_errors = analyse_dimension(
        df, "weather_condition", "weather"
    )

    if weather_metrics is not None:
        print(
            weather_metrics[
                ["category", "rows", "accuracy", "macro_f1",
                 "Heavy_f1", "Severe_f1"]
            ].round(4).to_string(index=False)
        )

    # ------------------------------------------------------
    # 7. SAVE COMBINED TARGETED ERROR REPORT
    # ------------------------------------------------------

    error_frames = [
        x for x in [hour_errors, day_errors, weather_errors]
        if x is not None
    ]

    if error_frames:
        combined_errors = pd.concat(
            error_frames,
            ignore_index=True,
        )

        combined_errors.to_csv(
            OUTPUT_DIR / "combined_targeted_error_rates.csv",
            index=False,
        )

    # ------------------------------------------------------
    # 8. SUMMARY
    # ------------------------------------------------------

    summary = {
        "analysis": "Temporal and weather validation error analysis",
        "validation_rows": int(len(df)),
        "reconstructed_macro_f1": float(overall_f1),
        "incumbent_verification": "passed",
        "dimensions_analysed": [
            name for name, result in [
                ("hour", hour_metrics),
                ("day_of_week", day_metrics),
                ("weather", weather_metrics),
            ]
            if result is not None
        ],
        "test_data_accessed": False,
        "models_loaded": False,
        "models_retrained": False,
        "models_modified": False,
    }

    with open(
        OUTPUT_DIR / "analysis_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 72)
    print("TEMPORAL ERROR ANALYSIS COMPLETE")
    print("=" * 72)

    print(f"Reports saved to:\n{OUTPUT_DIR}")
    print("\nNo models trained or modified.")
    print("No test data accessed.")


if __name__ == "__main__":
    main()
