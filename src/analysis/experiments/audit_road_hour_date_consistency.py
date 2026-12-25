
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

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "road_hour_date_consistency_audit"
)

EXPECTED_ROWS = 25787
EXPECTED_MACRO_F1 = 0.7681789301

TARGET_PAIRS = {
    "Moderate_to_Heavy": (1, 2),
    "Heavy_to_Severe": (2, 3),
    "Severe_to_Heavy": (3, 2),
}

MIN_TOTAL_SUPPORT = 20
MIN_DAYS_WITH_SUPPORT = 10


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
        df["timestamp"],
        errors="coerce",
    )

    df["actual_class"] = pd.to_numeric(
        df["actual_class"],
        errors="coerce",
    )

    df["current_prediction"] = pd.to_numeric(
        df["current_prediction"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "road_id",
            "timestamp",
            "actual_class",
            "current_prediction",
        ]
    ).copy()

    df["actual_class"] = df["actual_class"].astype(int)
    df["current_prediction"] = df["current_prediction"].astype(int)

    if not df["actual_class"].isin([0, 1, 2, 3]).all():
        raise ValueError("Unexpected actual class values.")

    if not df["current_prediction"].isin([0, 1, 2, 3]).all():
        raise ValueError("Unexpected prediction values.")

    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour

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


def build_daily_report(df):
    rows = []

    for pair_name, (actual, predicted) in TARGET_PAIRS.items():
        subset = df[df["actual_class"] == actual].copy()

        if subset.empty:
            continue

        subset["is_target_error"] = (
            subset["current_prediction"] == predicted
        )

        grouped = (
            subset.groupby(
                ["road_id", "hour", "date"],
                observed=True,
            )
            .agg(
                actual_class_support=("is_target_error", "size"),
                error_count=("is_target_error", "sum"),
            )
            .reset_index()
        )

        grouped["error_pair"] = pair_name

        grouped["daily_error_rate"] = (
            grouped["error_count"]
            / grouped["actual_class_support"]
        )

        grouped["had_error"] = (
            grouped["error_count"] > 0
        )

        rows.append(grouped)

    if not rows:
        raise ValueError("No target error-pair observations found.")

    daily = pd.concat(rows, ignore_index=True)

    return daily[
        [
            "road_id",
            "hour",
            "date",
            "error_pair",
            "actual_class_support",
            "error_count",
            "daily_error_rate",
            "had_error",
        ]
    ]


def longest_consecutive_error_run(dates):
    error_dates = sorted(set(pd.to_datetime(dates)))

    if not error_dates:
        return 0

    longest = 1
    current = 1

    for previous, current_date in zip(
        error_dates,
        error_dates[1:],
    ):
        if (current_date - previous).days == 1:
            current += 1
        else:
            current = 1

        longest = max(longest, current)

    return longest


def build_consistency_summary(daily):
    summary_rows = []

    for (road_id, hour, pair), group in daily.groupby(
        ["road_id", "hour", "error_pair"],
        observed=True,
    ):
        total_support = int(
            group["actual_class_support"].sum()
        )

        total_errors = int(
            group["error_count"].sum()
        )

        days_with_support = int(len(group))

        error_days = group[group["had_error"]]

        days_with_errors = int(len(error_days))

        error_rate = (
            total_errors / total_support
            if total_support
            else np.nan
        )

        error_day_rate = (
            days_with_errors / days_with_support
            if days_with_support
            else np.nan
        )

        summary_rows.append({
            "road_id": road_id,
            "hour": int(hour),
            "error_pair": pair,
            "total_actual_class_support": total_support,
            "total_error_count": total_errors,
            "overall_error_rate": error_rate,
            "days_with_support": days_with_support,
            "days_with_errors": days_with_errors,
            "error_day_rate": error_day_rate,
            "median_daily_error_rate": (
                group["daily_error_rate"].median()
            ),
            "mean_daily_error_rate": (
                group["daily_error_rate"].mean()
            ),
            "longest_consecutive_error_day_run": (
                longest_consecutive_error_run(
                    error_days["date"]
                )
            ),
        })

    summary = pd.DataFrame(summary_rows)

    summary["eligible"] = (
        (summary["total_actual_class_support"] >= MIN_TOTAL_SUPPORT)
        & (summary["days_with_support"] >= MIN_DAYS_WITH_SUPPORT)
    )

    return summary


def print_top_results(summary):
    eligible = summary[summary["eligible"]].copy()

    print(f"\nEligible road-hour-pair groups: {len(eligible)}")

    columns = [
        "road_id",
        "hour",
        "error_pair",
        "total_actual_class_support",
        "total_error_count",
        "overall_error_rate",
        "days_with_support",
        "days_with_errors",
        "error_day_rate",
        "longest_consecutive_error_day_run",
    ]

    print("\nTOP RECURRING ROAD-HOUR ERRORS")

    top = (
        eligible.sort_values(
            [
                "error_day_rate",
                "overall_error_rate",
                "days_with_errors",
            ],
            ascending=[False, False, False],
        )
        .groupby("error_pair", group_keys=False)
        .head(10)
    )

    if len(top):
        print(top[columns].to_string(index=False))
    else:
        print("No groups met the eligibility requirements.")

    print("\nTOP ROAD-HOUR GROUPS BY TOTAL ERROR COUNT")

    top_counts = (
        eligible.sort_values(
            [
                "total_error_count",
                "days_with_errors",
            ],
            ascending=[False, False],
        )
        .groupby("error_pair", group_keys=False)
        .head(10)
    )

    if len(top_counts):
        print(top_counts[columns].to_string(index=False))

    return top, top_counts


def main():
    print("=" * 76)
    print("FLOWCAST — ROAD × HOUR DATE CONSISTENCY AUDIT")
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

    print("\n3. BUILDING DAILY ROAD-HOUR ERROR REPORT")
    daily = build_daily_report(df)

    print("\n4. CHECKING ERROR CONSISTENCY ACROSS DATES")
    summary = build_consistency_summary(daily)

    top_rates, top_counts = print_top_results(summary)

    print("\n5. SAVING REPORTS")
    OUTPUT_DIR.mkdir(parents=True)

    daily.to_csv(
        OUTPUT_DIR / "road_hour_daily_error_rates.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "road_hour_date_consistency.csv",
        index=False,
    )

    top_rates.to_csv(
        OUTPUT_DIR / "top_recurring_road_hour_errors.csv",
        index=False,
    )

    top_counts.to_csv(
        OUTPUT_DIR / "top_road_hour_error_counts.csv",
        index=False,
    )

    audit_summary = {
        "validation_rows": int(len(df)),
        "macro_f1": EXPECTED_MACRO_F1,
        "road_count": int(df["road_id"].nunique()),
        "hour_count": int(df["hour"].nunique()),
        "date_count": int(df["date"].nunique()),
        "daily_group_count": int(len(daily)),
        "road_hour_pair_count": int(len(summary)),
        "eligible_group_count": int(summary["eligible"].sum()),
        "minimum_total_class_support": MIN_TOTAL_SUPPORT,
        "minimum_days_with_support": MIN_DAYS_WITH_SUPPORT,
        "target_error_pairs": list(TARGET_PAIRS.keys()),
        "test_data_accessed": False,
        "models_trained": False,
        "models_modified": False,
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(audit_summary, f, indent=4)

    print(f"\nReports saved to: {OUTPUT_DIR}")
    print("No models trained or modified.")
    print("No test data accessed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
