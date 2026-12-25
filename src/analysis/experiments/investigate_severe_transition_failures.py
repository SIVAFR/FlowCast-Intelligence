
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT
    / "outputs/congestion_error_diagnostics_2026-11-10/"
    / "all_validation_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/congestion_error_diagnostics_2026-11-10/"
    / "severe_transition_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 70)
    print("FLOWCAST - SEVERE TRANSITION FAILURE INVESTIGATION")
    print("=" * 70)

    data = pd.read_csv(INPUT_PATH)

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
    )

    # Actual future Severe cases
    severe = data[
        data["actual_class"] == "Severe"
    ].copy()

    severe["blend_correct"] = (
        severe["blend_60_40_prediction"]
        == severe["actual_class"]
    )

    # --------------------------------------------------
    # 1. DATE AND HOUR DISTRIBUTION
    # --------------------------------------------------

    print("\n1. DATE AND HOUR DISTRIBUTION")

    severe["date"] = severe["timestamp"].dt.date

    date_hour = (
        severe.groupby(["date", "hour"])
        .agg(
            samples=("actual_class", "size"),
            correct=("blend_correct", "sum"),
        )
        .reset_index()
    )

    date_hour["errors"] = (
        date_hour["samples"] - date_hour["correct"]
    )

    date_hour["error_rate"] = (
        date_hour["errors"] / date_hour["samples"]
    )

    date_hour.to_csv(
        OUTPUT_DIR / "severe_date_hour_distribution.csv",
        index=False,
    )

    # --------------------------------------------------
    # 2. FAILURE COUNTS BY DATE
    # --------------------------------------------------

    print("\n2. WORST DATES FOR SEVERE PREDICTIONS")

    date_results = (
        severe.groupby("date")
        .agg(
            samples=("actual_class", "size"),
            correct=("blend_correct", "sum"),
        )
        .reset_index()
    )

    date_results["errors"] = (
        date_results["samples"] - date_results["correct"]
    )

    date_results["error_rate"] = (
        date_results["errors"] / date_results["samples"]
    )

    date_results = date_results.sort_values(
        "error_rate",
        ascending=False,
    )

    date_results.to_csv(
        OUTPUT_DIR / "severe_errors_by_date.csv",
        index=False,
    )

    print(
        date_results.head(25).to_string(index=False)
    )

    # --------------------------------------------------
    # 3. FAILURE COUNTS BY HOUR AND CURRENT STATE
    # --------------------------------------------------

    print("\n3. HOUR + CURRENT CONGESTION")

    hour_current = (
        severe.groupby([
            "hour",
            "congestion_level_derived",
        ])
        .agg(
            samples=("actual_class", "size"),
            correct=("blend_correct", "sum"),
        )
        .reset_index()
    )

    hour_current["errors"] = (
        hour_current["samples"]
        - hour_current["correct"]
    )

    hour_current["error_rate"] = (
        hour_current["errors"]
        / hour_current["samples"]
    )

    hour_current.to_csv(
        OUTPUT_DIR / "severe_hour_current_state.csv",
        index=False,
    )

    print(
        hour_current.sort_values(
            "error_rate",
            ascending=False,
        ).to_string(index=False)
    )

    # --------------------------------------------------
    # 4. FEATURE COMPARISON
    # --------------------------------------------------

    print("\n4. FEATURE COMPARISON")

    excluded = {
        "timestamp",
        "target_timestamp",
        "target_congestion_level_derived_30min",
        "actual_class",
        "catboost_prediction",
        "ordinal_xgboost_prediction",
        "blend_60_40_prediction",
        "catboost_correct",
        "ordinal_xgboost_correct",
        "blend_60_40_correct",
        "catboost_confidence",
        "ordinal_confidence",
        "blend_confidence",
        "models_disagree",
        "catboost_correct_ordinal_wrong",
        "ordinal_correct_catboost_wrong",
        "both_wrong",
        "both_correct",
    }

    candidate_features = [
        column
        for column in severe.columns
        if column not in excluded
    ]

    numeric_features = [
        column
        for column in candidate_features
        if pd.api.types.is_numeric_dtype(
            severe[column]
        )
    ]

    problematic = severe[
        severe["hour"].isin([9, 16, 18])
    ]

    comparison = []

    for feature in numeric_features:

        failing = problematic[feature].dropna()
        remaining = severe[
            ~severe["hour"].isin([9, 16, 18])
        ][feature].dropna()

        if len(failing) == 0 or len(remaining) == 0:
            continue

        comparison.append({
            "feature": feature,
            "problem_hours_mean": float(failing.mean()),
            "other_hours_mean": float(remaining.mean()),
            "problem_hours_median": float(failing.median()),
            "other_hours_median": float(remaining.median()),
            "problem_samples": len(failing),
            "other_samples": len(remaining),
        })

    feature_comparison = pd.DataFrame(comparison)

    if not feature_comparison.empty:

        feature_comparison.to_csv(
            OUTPUT_DIR / "severe_feature_comparison.csv",
            index=False,
        )

        print(
            feature_comparison.to_string(index=False)
        )

    # --------------------------------------------------
    # 5. SAVE FAILED ROWS
    # --------------------------------------------------

    failed = severe[
        ~severe["blend_correct"]
    ].copy()

    failed.to_csv(
        OUTPUT_DIR / "all_severe_prediction_failures.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. SUMMARY
    # --------------------------------------------------

    summary = {
        "total_future_severe_rows": int(len(severe)),
        "correct_predictions": int(
            severe["blend_correct"].sum()
        ),
        "incorrect_predictions": int(
            (~severe["blend_correct"]).sum()
        ),
        "overall_error_rate": float(
            (~severe["blend_correct"]).mean()
        ),
        "problem_hour_rows": int(len(problematic)),
        "problem_hour_errors": int(
            (~problematic["blend_correct"]).sum()
        ),
        "problem_hour_error_rate": float(
            (~problematic["blend_correct"]).mean()
        ),
        "validation_only": True,
        "models_modified": False,
        "test_set_used": False,
    }

    print("\nSUMMARY")

    print(
        pd.Series(summary).to_string()
    )

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
