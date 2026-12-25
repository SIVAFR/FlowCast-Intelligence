
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

OUTPUT_DIR = (
    ROOT / "outputs/congestion_error_diagnostics_2026-11-10"
)

CURRENT = "congestion_level_derived"
TARGET = "target_congestion_level_derived_30min"

HOURS = [7, 8, 9, 17, 18]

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
]


def load_split(path, split_name):

    df = pd.read_csv(path)

    required = {
        CURRENT,
        TARGET,
        "hour",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{split_name}: missing columns {sorted(missing)}"
        )

    df["hour"] = pd.to_numeric(
        df["hour"],
        errors="coerce",
    )

    df["current_class"] = (
        df[CURRENT].astype("string").str.strip()
    )

    df["future_class"] = (
        df[TARGET].astype("string").str.strip()
    )

    df["split"] = split_name

    return df


def main():

    train = load_split(TRAIN_PATH, "train")
    validation = load_split(
        VALIDATION_PATH,
        "validation",
    )

    data = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    # Focus on cases already in current Severe congestion.
    data = data[
        (data["current_class"].str.lower() == "severe")
        & (data["hour"].isin(HOURS))
        & (
            data["future_class"].str.lower().isin(
                ["severe", "heavy"]
            )
        )
    ].copy()

    print("=" * 75)
    print("SEVERE TRANSITION FEATURE DISTRIBUTION")
    print("=" * 75)

    # --------------------------------------------------
    # 1. SAMPLE COUNTS
    # --------------------------------------------------

    print("\n===== SAMPLE COUNTS =====")

    counts = (
        data.groupby(
            ["split", "hour", "future_class"]
        )
        .size()
        .reset_index(name="samples")
    )

    print(counts.to_string(index=False))

    counts.to_csv(
        OUTPUT_DIR / "severe_transition_feature_counts.csv",
        index=False,
    )

    # --------------------------------------------------
    # 2. FEATURE DISTRIBUTION
    # --------------------------------------------------

    records = []

    for hour in HOURS:

        for future_class in ["Severe", "Heavy"]:

            subset = data[
                (data["hour"] == hour)
                & (
                    data["future_class"].str.lower()
                    == future_class.lower()
                )
            ]

            for feature in FEATURES:

                if feature not in subset.columns:
                    continue

                for split in ["train", "validation"]:

                    values = pd.to_numeric(
                        subset.loc[
                            subset["split"] == split,
                            feature,
                        ],
                        errors="coerce",
                    ).dropna()

                    if values.empty:
                        continue

                    records.append({
                        "hour": hour,
                        "future_class": future_class,
                        "split": split,
                        "feature": feature,
                        "samples": len(values),
                        "mean": values.mean(),
                        "median": values.median(),
                        "std": values.std(),
                    })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "severe_transition_feature_distributions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 3. DIRECT TRAIN / VALIDATION COMPARISON
    # --------------------------------------------------

    print("\n===== TRAIN / VALIDATION COMPARISON =====")

    if not result.empty:

        pivot = result.pivot_table(
            index=["hour", "future_class", "feature"],
            columns="split",
            values=["samples", "mean", "median"],
        )

        pivot.columns = [
            f"{metric}_{split}"
            for metric, split in pivot.columns
        ]

        pivot = pivot.reset_index()

        for column in [
            "mean_train",
            "mean_validation",
            "median_train",
            "median_validation",
        ]:
            if column not in pivot.columns:
                pivot[column] = np.nan

        pivot["mean_difference"] = (
            pivot["mean_validation"]
            - pivot["mean_train"]
        )

        print(
            pivot.round(4).to_string(index=False)
        )

        pivot.to_csv(
            OUTPUT_DIR / "severe_transition_train_validation_comparison.csv",
            index=False,
        )

    print("\nInvestigation completed.")
    print("No models trained or modified.")
    print("No final test data accessed.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
