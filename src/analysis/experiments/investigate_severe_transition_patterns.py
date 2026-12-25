
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "outputs/congestion_error_diagnostics_2026-11-10"
    / "all_validation_predictions.csv"
)

OUTPUT = (
    ROOT
    / "outputs/congestion_error_diagnostics_2026-11-10"
)


def main():

    df = pd.read_csv(INPUT)

    required = [
        "actual_class",
        "blend_60_40_prediction",
        "congestion_level_derived",
        "hour",
        "volume_capacity_ratio",
        "timestamp",
        "target_timestamp",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    severe = df[
        df["actual_class"].astype(str).str.lower()
        == "severe"
    ].copy()

    severe["hour"] = pd.to_numeric(
        severe["hour"],
        errors="coerce",
    )

    severe["volume_capacity_ratio"] = pd.to_numeric(
        severe["volume_capacity_ratio"],
        errors="coerce",
    )

    severe["group"] = severe[
        "blend_60_40_prediction"
    ].astype(str).str.lower()

    severe["current_class"] = severe[
        "congestion_level_derived"
    ].astype(str)

    severe["timestamp"] = pd.to_datetime(
        severe["timestamp"],
        errors="coerce",
    )

    severe["target_timestamp"] = pd.to_datetime(
        severe["target_timestamp"],
        errors="coerce",
    )

    severe["horizon_minutes"] = (
        severe["target_timestamp"]
        - severe["timestamp"]
    ).dt.total_seconds() / 60

    # --------------------------------------------------
    # 1. CURRENT CLASS VS FUTURE SEVERE
    # --------------------------------------------------

    print("\n===== CURRENT CLASS VS FUTURE SEVERE =====")

    current_class_table = pd.crosstab(
        [
            severe["hour"],
            severe["group"],
        ],
        severe["current_class"],
        margins=False,
    )

    print(current_class_table.to_string())

    current_class_table.to_csv(
        OUTPUT / "severe_current_class_by_prediction.csv"
    )

    # --------------------------------------------------
    # 2. CURRENT V/C RATIO BY GROUP
    # --------------------------------------------------

    print("\n===== CURRENT V/C RATIO =====")

    ratio_summary = (
        severe.groupby(
            ["hour", "group"]
        )["volume_capacity_ratio"]
        .agg(
            samples="count",
            mean="mean",
            median="median",
            minimum="min",
            maximum="max",
        )
        .round(4)
    )

    print(ratio_summary.to_string())

    ratio_summary.to_csv(
        OUTPUT / "severe_vc_ratio_by_hour.csv"
    )

    # --------------------------------------------------
    # 3. FUTURE HORIZON VALIDATION
    # --------------------------------------------------

    print("\n===== FUTURE HORIZON CHECK =====")

    print(
        severe.groupby("horizon_minutes")
        .size()
        .to_string()
    )

    # --------------------------------------------------
    # 4. FOCUS ON 07, 08 AND 17
    # --------------------------------------------------

    print("\n===== FOCUSED TRANSITION BREAKDOWN =====")

    for hour in [7, 8, 17]:

        subset = severe[
            severe["hour"] == hour
        ]

        print(f"\n--- HOUR {hour} ---")

        print(
            pd.crosstab(
                subset["current_class"],
                subset["group"],
            ).to_string()
        )

    print("\nInvestigation completed.")
    print("No training performed.")
    print("No models modified.")
    print("No final test data accessed.")


if __name__ == "__main__":
    main()
