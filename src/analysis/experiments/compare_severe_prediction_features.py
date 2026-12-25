
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "outputs/congestion_error_diagnostics_2026-11-10"
    / "all_validation_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/congestion_error_diagnostics_2026-11-10"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "severe_feature_comparison.csv"
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

# Current input features only.
# No target_*, prediction, confidence or correctness columns.

FEATURES = [
    "traffic_volume",
    "avg_speed",
    "occupancy",
    "travel_time",
    "accident_count",
    "signal_timing",
    "road_capacity",
    "temperature",
    "rainfall",
    "visibility",
    "vehicle_share_2W",
    "vehicle_share_Car",
    "vehicle_share_LCV",
    "vehicle_share_HCV",
    "volume_capacity_ratio",
    "hour",
    "minute",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "public_holiday",
    "event_flag",
    "roadwork_flag",
    "congestion_level_derived",
]

# Hours with enough correctly and incorrectly
# predicted Severe cases for comparison.
HOURS = [7, 8, 17]


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_predictions():

    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing predictions file: {INPUT}"
        )

    df = pd.read_csv(INPUT)

    required = {
        "actual_class",
        "blend_60_40_prediction",
        "hour",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    return df


# --------------------------------------------------
# PREPARE SEVERE CASES
# --------------------------------------------------

def prepare_severe_cases(df):

    df["hour"] = pd.to_numeric(
        df["hour"],
        errors="coerce",
    )

    severe = df[
        df["actual_class"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "severe"
    ].copy()

    predictions = (
        severe["blend_60_40_prediction"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    severe["group"] = np.select(
        [
            predictions == "severe",
            predictions == "heavy",
        ],
        [
            "correct_severe",
            "missed_as_heavy",
        ],
        default="other",
    )

    return severe


# --------------------------------------------------
# GROUP COUNTS
# --------------------------------------------------

def print_group_counts(severe):

    print("\n===== SEVERE GROUP COUNTS =====")

    counts = (
        severe.groupby(["hour", "group"])
        .size()
        .unstack(fill_value=0)
    )

    print(counts.to_string())

    return counts


# --------------------------------------------------
# FEATURE COMPARISON
# --------------------------------------------------

def compare_features(severe, comparison_name):

    correct = severe[
        severe["group"] == "correct_severe"
    ]

    missed = severe[
        severe["group"] == "missed_as_heavy"
    ]

    if len(correct) < 2 or len(missed) < 2:

        print(
            f"\nSkipping {comparison_name}: "
            f"insufficient samples."
        )

        return []

    records = []

    available_features = [
        feature
        for feature in FEATURES
        if feature in severe.columns
    ]

    for feature in available_features:

        a = pd.to_numeric(
            correct[feature],
            errors="coerce",
        ).dropna()

        b = pd.to_numeric(
            missed[feature],
            errors="coerce",
        ).dropna()

        if len(a) < 2 or len(b) < 2:
            continue

        mean_a = a.mean()
        mean_b = b.mean()

        std_a = a.std()
        std_b = b.std()

        pooled_std = np.sqrt(
            (std_a ** 2 + std_b ** 2) / 2
        )

        if pooled_std > 0:
            effect = (
                mean_b - mean_a
            ) / pooled_std
        else:
            effect = np.nan

        records.append({
            "comparison": comparison_name,
            "feature": feature,
            "correct_n": len(a),
            "missed_n": len(b),
            "correct_mean": mean_a,
            "missed_mean": mean_b,
            "correct_median": a.median(),
            "missed_median": b.median(),
            "correct_std": std_a,
            "missed_std": std_b,
            "standardized_difference": effect,
        })

    return records


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 75)
    print("FLOWCAST - SEVERE PREDICTION FEATURE COMPARISON")
    print("=" * 75)

    df = load_predictions()

    severe = prepare_severe_cases(df)

    print("\nTotal actual Severe validation cases:", len(severe))

    counts = print_group_counts(severe)

    all_records = []

    # --------------------------------------------------
    # ALL HOURS
    # --------------------------------------------------

    all_records.extend(
        compare_features(
            severe,
            "all_hours",
        )
    )

    # --------------------------------------------------
    # SELECTED HOURS
    # --------------------------------------------------

    for hour in HOURS:

        subset = severe[
            severe["hour"] == hour
        ].copy()

        comparison_name = f"hour_{hour}"

        print(
            f"\n===== {comparison_name.upper()} ====="
        )

        correct_count = (
            subset["group"] == "correct_severe"
        ).sum()

        missed_count = (
            subset["group"] == "missed_as_heavy"
        ).sum()

        print("Correct Severe:", correct_count)
        print("Missed as Heavy:", missed_count)

        records = compare_features(
            subset,
            comparison_name,
        )

        if records:

            part = pd.DataFrame(records)

            part["absolute_effect"] = (
                part["standardized_difference"].abs()
            )

            part = part.sort_values(
                "absolute_effect",
                ascending=False,
            )

            print(
                part.drop(
                    columns="absolute_effect"
                )
                .round(4)
                .to_string(index=False)
            )

            all_records.extend(records)

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = pd.DataFrame(all_records)

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    counts.to_csv(
        OUTPUT_DIR / "severe_group_counts_by_hour.csv"
    )

    print("\n" + "=" * 75)
    print("INVESTIGATION COMPLETE")
    print("=" * 75)

    print("Total Severe cases:", len(severe))
    print("Hours investigated:", HOURS)

    print("\nSaved feature comparison:")
    print(OUTPUT_FILE)

    print("\nSaved group counts:")
    print(
        OUTPUT_DIR
        / "severe_group_counts_by_hour.csv"
    )

    print("\nNo models trained.")
    print("No models modified.")
    print("No final test data accessed.")


if __name__ == "__main__":
    main()
