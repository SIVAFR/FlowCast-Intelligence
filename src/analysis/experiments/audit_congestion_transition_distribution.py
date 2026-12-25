
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

OUTPUT_DIR = (
    ROOT / "outputs/congestion_error_diagnostics_2026-11-10"
)

CURRENT = "congestion_level_derived"
TARGET = "target_congestion_level_derived_30min"

HOURS = [7, 8, 9, 16, 17, 18]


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
        df[CURRENT]
        .astype("string")
        .str.strip()
    )

    df["future_class"] = (
        df[TARGET]
        .astype("string")
        .str.strip()
    )

    df["split"] = split_name

    return df[
        df["hour"].isin(HOURS)
    ].copy()


def main():

    print("=" * 75)
    print("FLOWCAST - TRAIN / VALIDATION TRANSITION AUDIT")
    print("=" * 75)

    train = load_split(TRAIN_PATH, "train")
    validation = load_split(
        VALIDATION_PATH,
        "validation",
    )

    data = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    # --------------------------------------------------
    # 1. VERIFY LABEL VALUES
    # --------------------------------------------------

    print("\n===== CURRENT CLASS VALUES =====")

    print(
        data["current_class"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n===== FUTURE TARGET VALUES =====")

    print(
        data["future_class"]
        .value_counts(dropna=False)
        .to_string()
    )

    # --------------------------------------------------
    # 2. TRANSITION COUNTS
    # --------------------------------------------------

    counts = (
        data.groupby(
            [
                "split",
                "hour",
                "current_class",
                "future_class",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="samples")
    )

    totals = (
        counts.groupby(
            ["split", "hour", "current_class"],
            dropna=False,
        )["samples"]
        .sum()
        .reset_index(name="current_state_total")
    )

    result = counts.merge(
        totals,
        on=["split", "hour", "current_class"],
        how="left",
    )

    result["transition_percentage"] = (
        result["samples"]
        / result["current_state_total"]
        * 100
    )

    result = result.sort_values(
        [
            "hour",
            "current_class",
            "split",
            "future_class",
        ]
    )

    result.to_csv(
        OUTPUT_DIR / "hourly_transition_counts.csv",
        index=False,
    )

    # --------------------------------------------------
    # 3. PRINT FULL TRANSITION TABLE
    # --------------------------------------------------

    for hour in HOURS:

        subset = result[
            result["hour"] == hour
        ]

        print(f"\n{'=' * 20} HOUR {hour} {'=' * 20}")

        if subset.empty:
            print("No samples.")
            continue

        for split in ["train", "validation"]:

            part = subset[
                subset["split"] == split
            ]

            print(f"\n--- {split.upper()} ---")

            if part.empty:
                print("No samples.")
                continue

            print(
                part[
                    [
                        "current_class",
                        "future_class",
                        "samples",
                        "current_state_total",
                        "transition_percentage",
                    ]
                ]
                .round(2)
                .to_string(index=False)
            )

    # --------------------------------------------------
    # 4. SEVERE FUTURE TRANSITION SUMMARY
    # --------------------------------------------------

    severe = result[
        result["future_class"].str.lower() == "severe"
    ].copy()

    severe.to_csv(
        OUTPUT_DIR / "hourly_transitions_into_severe.csv",
        index=False,
    )

    print("\n===== TRANSITIONS INTO SEVERE =====")

    print(
        severe[
            [
                "split",
                "hour",
                "current_class",
                "samples",
                "current_state_total",
                "transition_percentage",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\nAudit completed.")
    print("No training performed.")
    print("No models modified.")
    print("No final test data accessed.")

    print("\nSaved:")
    print(
        OUTPUT_DIR / "hourly_transition_counts.csv"
    )
    print(
        OUTPUT_DIR / "hourly_transitions_into_severe.csv"
    )


if __name__ == "__main__":
    main()
