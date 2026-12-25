
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT
    / "outputs"
    / "congestion_targeted_error_investigation"
    / "all_validation_diagnostics.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "road_hour_error_audit"

EXPECTED_ROWS = 25787
EXPECTED_MACRO_F1 = 0.7681789301

TARGET_PAIRS = {
    "Moderate_to_Heavy": (1, 2),
    "Heavy_to_Severe": (2, 3),
    "Severe_to_Heavy": (3, 2),
}

MIN_CLASS_SUPPORT = 20


def load_data():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    required = [
        "road_id",
        "timestamp",
        "actual_class",
        "current_prediction",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    df["hour"] = df["timestamp"].dt.hour

    df["actual_class"] = pd.to_numeric(
        df["actual_class"], errors="coerce"
    )

    df["current_prediction"] = pd.to_numeric(
        df["current_prediction"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "road_id",
            "hour",
            "actual_class",
            "current_prediction",
        ]
    ).copy()

    df["actual_class"] = df["actual_class"].astype(int)
    df["current_prediction"] = df["current_prediction"].astype(int)
    df["hour"] = df["hour"].astype(int)

    if not df["actual_class"].isin([0, 1, 2, 3]).all():
        raise ValueError("Unexpected actual class values.")

    if not df["current_prediction"].isin([0, 1, 2, 3]).all():
        raise ValueError("Unexpected prediction values.")

    return df


def verify_benchmark(df):
    score = f1_score(
        df["actual_class"],
        df["current_prediction"],
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )

    print(f"Validation rows: {len(df):,}")
    print(f"Reconstructed Macro-F1: {score:.10f}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            "Validation row count does not match incumbent."
        )

    if abs(score - EXPECTED_MACRO_F1) > 1e-6:
        raise ValueError(
            "Incumbent Macro-F1 verification failed."
        )

    print("Benchmark verification: PASSED")


def pair_statistics(group, pair_name, actual, predicted):
    actual_mask = group["actual_class"] == actual

    error_mask = (
        actual_mask
        & (group["current_prediction"] == predicted)
    )

    support = int(actual_mask.sum())
    errors = int(error_mask.sum())

    return {
        "error_pair": pair_name,
        "actual_class_support": support,
        "error_count": errors,
        "error_rate": errors / support if support else np.nan,
    }


def build_group_report(df, group_columns, dimension):
    rows = []

    for keys, group in df.groupby(
        group_columns,
        observed=True,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        # Explicitly preserve the correct grouping columns.
        if dimension == "road_hour":
            base = {
                "road_id": keys[0],
                "hour": keys[1],
            }

        elif dimension == "road_id":
            base = {
                "road_id": keys[0],
            }

        elif dimension == "hour":
            base = {
                "hour": keys[0],
            }

        else:
            raise ValueError(
                f"Unsupported grouping dimension: {dimension}"
            )

        for pair_name, (actual, predicted) in TARGET_PAIRS.items():
            stats = pair_statistics(
                group,
                pair_name,
                actual,
                predicted,
            )

            rows.append({
                **base,
                **stats,
            })

    return pd.DataFrame(rows)


def build_baseline_lookup(report, keys):
    """
    Return total support and errors for each baseline group
    and target error pair.
    """
    lookup = {}

    for _, row in report.iterrows():
        key = tuple(row[column] for column in keys)
        pair = row["error_pair"]

        lookup[(key, pair)] = {
            "support": int(row["actual_class_support"]),
            "errors": int(row["error_count"]),
        }

    return lookup


def leave_one_group_out_rate(total, excluded_support, excluded_errors):
    """
    Calculate a rate after excluding the current road-hour cell.
    """
    if total is None:
        return np.nan

    remaining_support = total["support"] - excluded_support
    remaining_errors = total["errors"] - excluded_errors

    if remaining_support <= 0:
        return np.nan

    return remaining_errors / remaining_support


def add_comparison_rates(
    road_hour,
    road_report,
    hour_report,
):
    road_lookup = build_baseline_lookup(
        road_report,
        ["road_id"],
    )

    hour_lookup = build_baseline_lookup(
        hour_report,
        ["hour"],
    )

    result = road_hour.copy()

    road_other_rates = []
    hour_other_rates = []

    for _, row in result.iterrows():
        road_key = (
            (row["road_id"],),
            row["error_pair"],
        )

        hour_key = (
            (row["hour"],),
            row["error_pair"],
        )

        group_support = int(row["actual_class_support"])
        group_errors = int(row["error_count"])

        road_total = road_lookup.get(road_key)
        hour_total = hour_lookup.get(hour_key)

        road_other_rates.append(
            leave_one_group_out_rate(
                road_total,
                group_support,
                group_errors,
            )
        )

        hour_other_rates.append(
            leave_one_group_out_rate(
                hour_total,
                group_support,
                group_errors,
            )
        )

    result["same_road_other_hours_rate"] = road_other_rates
    result["same_hour_other_roads_rate"] = hour_other_rates

    result["road_hour_minus_road_rate"] = (
        result["error_rate"]
        - result["same_road_other_hours_rate"]
    )

    result["road_hour_minus_hour_rate"] = (
        result["error_rate"]
        - result["same_hour_other_roads_rate"]
    )

    return result


def main():
    print("=" * 76)
    print("FLOWCAST — ROAD × HOUR ERROR AUDIT")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "Rename/archive it before running. Nothing overwritten."
        )

    print("\n1. LOADING SAVED VALIDATION DIAGNOSTICS")
    df = load_data()

    print("\n2. VERIFYING INCUMBENT")
    verify_benchmark(df)

    print("\n3. BUILDING ROAD × HOUR ERROR RATES")

    road_hour = build_group_report(
        df,
        ["road_id", "hour"],
        "road_hour",
    )

    road_report = build_group_report(
        df,
        ["road_id"],
        "road_id",
    )

    hour_report = build_group_report(
        df,
        ["hour"],
        "hour",
    )

    road_hour = add_comparison_rates(
        road_hour,
        road_report,
        hour_report,
    )

    road_hour["eligible"] = (
        road_hour["actual_class_support"] >= MIN_CLASS_SUPPORT
    )

    eligible = road_hour[road_hour["eligible"]].copy()

    print(f"Roads: {df['road_id'].nunique()}")
    print(f"Hours: {df['hour'].nunique()}")
    print(
        "Road-hour groups: "
        f"{df.groupby(['road_id', 'hour']).ngroups}"
    )
    print(
        f"Eligible pair groups (support >= "
        f"{MIN_CLASS_SUPPORT}): {len(eligible)}"
    )

    print("\n4. HIGHEST ROAD-HOUR ERROR RATES")

    highest_rates = (
        eligible.sort_values(
            ["error_rate", "actual_class_support"],
            ascending=[False, False],
        )
        .groupby("error_pair", group_keys=False)
        .head(10)
    )

    display_columns = [
        "road_id",
        "hour",
        "error_pair",
        "actual_class_support",
        "error_count",
        "error_rate",
        "same_road_other_hours_rate",
        "same_hour_other_roads_rate",
        "road_hour_minus_road_rate",
        "road_hour_minus_hour_rate",
    ]

    if len(highest_rates):
        print(
            highest_rates[display_columns].to_string(index=False)
        )
    else:
        print("No groups met the minimum support requirement.")

    print("\n5. ROAD-HOUR GROUPS WITH MOST ERRORS")

    highest_counts = (
        eligible.sort_values(
            ["error_count", "actual_class_support"],
            ascending=[False, False],
        )
        .groupby("error_pair", group_keys=False)
        .head(10)
    )

    if len(highest_counts):
        print(
            highest_counts[display_columns].to_string(index=False)
        )

    print("\n6. SAVING REPORTS")

    OUTPUT_DIR.mkdir(parents=True)

    road_hour.to_csv(
        OUTPUT_DIR / "road_hour_pair_rates.csv",
        index=False,
    )

    road_report.to_csv(
        OUTPUT_DIR / "road_pair_rates.csv",
        index=False,
    )

    hour_report.to_csv(
        OUTPUT_DIR / "hour_pair_rates.csv",
        index=False,
    )

    highest_rates.to_csv(
        OUTPUT_DIR / "highest_road_hour_error_rates.csv",
        index=False,
    )

    highest_counts.to_csv(
        OUTPUT_DIR / "highest_road_hour_error_counts.csv",
        index=False,
    )

    summary = {
        "validation_rows": int(len(df)),
        "macro_f1": EXPECTED_MACRO_F1,
        "road_count": int(df["road_id"].nunique()),
        "hour_count": int(df["hour"].nunique()),
        "road_hour_group_count": int(
            df.groupby(["road_id", "hour"]).ngroups
        ),
        "minimum_actual_class_support": MIN_CLASS_SUPPORT,
        "target_error_pairs": list(TARGET_PAIRS.keys()),
        "comparison_method": (
            "Leave-one-road-hour-group-out baseline comparisons"
        ),
        "test_data_accessed": False,
        "models_trained": False,
        "models_modified": False,
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print(f"\nReports saved to: {OUTPUT_DIR}")
    print("No models trained or modified.")
    print("No test data accessed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
