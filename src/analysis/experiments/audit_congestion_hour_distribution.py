
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

OUTPUT_DIR = ROOT / "outputs/congestion_error_diagnostics_2026-11-10"

TARGET = "target_congestion_level_derived_30min"

HOURS_OF_INTEREST = [7, 8, 9, 16, 17, 18, 19]

CLASS_ORDER = [
    "Free-flow",
    "Moderate",
    "Heavy",
    "Severe",
]


def load_data(path, split_name):

    data = pd.read_csv(path)

    required = {TARGET, "hour", "timestamp"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"{split_name} is missing columns: {missing}"
        )

    data["hour"] = pd.to_numeric(
        data["hour"],
        errors="coerce",
    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
    )

    data["actual_class"] = data[TARGET]

    data["split"] = split_name

    return data


def main():

    print("=" * 70)
    print("FLOWCAST - TRAIN / VALIDATION HOURLY DISTRIBUTION AUDIT")
    print("=" * 70)

    train = load_data(TRAIN_PATH, "train")
    validation = load_data(VALIDATION_PATH, "validation")

    combined = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    combined = combined[
        combined["hour"].isin(HOURS_OF_INTEREST)
    ].copy()

    # --------------------------------------------------
    # 1. CLASS COUNTS BY HOUR AND SPLIT
    # --------------------------------------------------

    counts = (
        combined.groupby(
            ["split", "hour", "actual_class"],
            dropna=False,
        )
        .size()
        .reset_index(name="samples")
    )

    counts.to_csv(
        OUTPUT_DIR / "hour_class_counts_train_validation.csv",
        index=False,
    )

    print("\n1. CLASS COUNTS BY HOUR")

    print(
        counts.to_string(index=False)
    )

    # --------------------------------------------------
    # 2. CLASS PERCENTAGES BY HOUR
    # --------------------------------------------------

    totals = (
        combined.groupby(["split", "hour"])
        .size()
        .reset_index(name="total_samples")
    )

    percentages = counts.merge(
        totals,
        on=["split", "hour"],
        how="left",
    )

    percentages["percentage"] = (
        percentages["samples"]
        / percentages["total_samples"]
        * 100
    )

    percentages.to_csv(
        OUTPUT_DIR / "hour_class_percentages_train_validation.csv",
        index=False,
    )

    print("\n2. CLASS PERCENTAGES")

    print(
        percentages.to_string(index=False)
    )

    # --------------------------------------------------
    # 3. TRAIN / VALIDATION DISTRIBUTION DIFFERENCE
    # --------------------------------------------------

    pivot = percentages.pivot_table(
        index=["hour", "actual_class"],
        columns="split",
        values="percentage",
        fill_value=0,
    ).reset_index()

    if "train" not in pivot.columns:
        pivot["train"] = 0

    if "validation" not in pivot.columns:
        pivot["validation"] = 0

    pivot["percentage_point_difference"] = (
        pivot["validation"] - pivot["train"]
    )

    pivot.to_csv(
        OUTPUT_DIR / "train_validation_distribution_difference.csv",
        index=False,
    )

    print("\n3. TRAIN / VALIDATION DIFFERENCES")

    print(
        pivot.to_string(index=False)
    )

    # --------------------------------------------------
    # 4. TIMESTAMP CONSISTENCY
    # --------------------------------------------------

    combined["timestamp_hour"] = (
        combined["timestamp"].dt.hour
    )

    combined["hour_matches_timestamp"] = (
        combined["hour"] == combined["timestamp_hour"]
    )

    consistency = (
        combined.groupby("split")
        .agg(
            rows=("hour", "size"),
            matching=("hour_matches_timestamp", "sum"),
        )
        .reset_index()
    )

    consistency["mismatches"] = (
        consistency["rows"] - consistency["matching"]
    )

    print("\n4. TIMESTAMP CONSISTENCY")

    print(
        consistency.to_string(index=False)
    )

    consistency.to_csv(
        OUTPUT_DIR / "hour_timestamp_consistency.csv",
        index=False,
    )

    print("\nAudit complete.")
    print("No models trained or modified.")
    print("No test set accessed.")
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
