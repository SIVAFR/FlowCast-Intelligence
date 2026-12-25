
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VAL_PATH = ROOT / "data/model_ready/30min/validation.csv"

LABEL = "congestion_level_derived"
TIME = "timestamp"

FLAGS = ["event_flag", "roadwork_flag"]

CLASSES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}


def normalize_labels(series):
    mapping = {
        "free-flow": 0,
        "free flow": 0,
        "moderate": 1,
        "heavy": 2,
        "severe": 3,
    }

    values = []

    for value in series:
        if pd.isna(value):
            values.append(np.nan)
        elif isinstance(value, (int, np.integer)):
            values.append(int(value))
        elif isinstance(value, (float, np.floating)) and value.is_integer():
            values.append(int(value))
        else:
            values.append(mapping.get(str(value).strip().lower(), np.nan))

    return pd.Series(values, index=series.index, dtype="float64")


def normalize_flag(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric


def print_flag_distribution(frame, period_name):
    print(f"\n{'=' * 85}")
    print(f"{period_name} — FLAG DISTRIBUTION BY CONGESTION CLASS")
    print("=" * 85)

    for flag in FLAGS:
        if flag not in frame.columns:
            print(f"\nMissing column: {flag}")
            continue

        print(f"\n{flag}")

        table = pd.crosstab(
            frame["_class_id"],
            frame[flag],
            normalize="index",
        ) * 100

        table.index = [
            CLASSES.get(int(index), str(index))
            for index in table.index
        ]

        print(table.round(2).to_string())

        counts = frame[flag].value_counts(dropna=False).sort_index()
        print("\nRaw counts:")
        print(counts.to_string())

    if all(flag in frame.columns for flag in FLAGS):
        print("\nFlag co-occurrence:")
        print(
            pd.crosstab(
                frame["event_flag"],
                frame["roadwork_flag"],
                dropna=False,
            ).to_string()
        )


def print_temporal_distribution(frame, period_name):
    print(f"\n{'=' * 85}")
    print(f"{period_name} — DAILY FLAG ACTIVITY")
    print("=" * 85)

    for flag in FLAGS:
        if flag not in frame.columns:
            continue

        active = frame[frame[flag] == 1].copy()

        print(f"\n{flag}: {len(active):,} active rows")

        if active.empty:
            print("No active records.")
            continue

        daily = (
            active.assign(date=active[TIME].dt.date)
            .groupby("date")
            .agg(
                active_rows=(flag, "size"),
                unique_roads=("road_id", "nunique")
                if "road_id" in active.columns
                else (flag, "size"),
            )
            .sort_values("active_rows", ascending=False)
        )

        print("Top 20 dates:")
        print(daily.head(20).to_string())

        print("\nFirst active timestamp:", active[TIME].min())
        print("Last active timestamp:", active[TIME].max())

        if "road_id" in active.columns:
            print("\nTop 15 roads with active flags:")

            road_columns = ["road_id"]

            if "road_name" in active.columns:
                road_columns.append("road_name")

            top_roads = (
                active.groupby(road_columns, dropna=False)
                .size()
                .sort_values(ascending=False)
                .head(15)
            )

            print(top_roads.to_string())


def main():
    for path in [TRAIN_PATH, VAL_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    val = pd.read_csv(VAL_PATH, low_memory=False)

    required = [LABEL, TIME, *FLAGS]

    for column in required:
        if column not in train.columns or column not in val.columns:
            raise ValueError(f"Required column missing: {column}")

    for frame in [train, val]:
        frame[TIME] = pd.to_datetime(frame[TIME], errors="coerce")
        frame["_class_id"] = normalize_labels(frame[LABEL])

        for flag in FLAGS:
            frame[flag] = normalize_flag(frame[flag])

        frame.dropna(subset=[TIME, "_class_id"], inplace=True)

    # Reconstruct the original chronological OOF windows.
    unique_times = np.sort(train[TIME].unique())
    n = len(unique_times)

    boundaries = [
        unique_times[int(n * 0.70)],
        unique_times[int(n * 0.80)],
        unique_times[int(n * 0.90)],
        unique_times[-1] + np.timedelta64(1, "ns"),
    ]

    conditions = [
        (train[TIME] < boundaries[0]),
        (train[TIME] >= boundaries[0]) & (train[TIME] < boundaries[1]),
        (train[TIME] >= boundaries[1]) & (train[TIME] < boundaries[2]),
        (train[TIME] >= boundaries[2]) & (train[TIME] < boundaries[3]),
    ]

    train["_period"] = np.select(
        conditions,
        ["Warm-up", "Fold 1", "Fold 2", "Fold 3"],
        default="UNASSIGNED",
    )

    periods = {
        name: train[train["_period"] == name].copy()
        for name in ["Warm-up", "Fold 1", "Fold 2", "Fold 3"]
    }

    periods["Validation"] = val.copy()

    print("\nFLOWCAST — EVENT / ROADWORK PROVENANCE")
    print("Read-only diagnostic.")
    print("No model training, model changes or test-set access.")

    print("\n" + "=" * 85)
    print("OVERALL PERIOD SUMMARY")
    print("=" * 85)

    for name, frame in periods.items():
        print(f"\n{name}")
        print("Rows:", f"{len(frame):,}")
        print("Time:", frame[TIME].min(), "to", frame[TIME].max())

        for flag in FLAGS:
            active = int((frame[flag] == 1).sum())
            percentage = frame[flag].eq(1).mean() * 100

            print(
                f"{flag}: {active:,} active rows "
                f"({percentage:.3f}%)"
            )

    for name, frame in periods.items():
        print_flag_distribution(frame, name)
        print_temporal_distribution(frame, name)

    print("\n" + "=" * 85)
    print("FINAL CHECKS")
    print("=" * 85)

    for name, frame in periods.items():
        print(f"\n{name}")

        for flag in FLAGS:
            print(
                f"{flag} unique values:",
                sorted(frame[flag].dropna().unique().tolist()),
            )

    print("\nDIAGNOSTIC COMPLETE.")
    print("No models trained or modified.")
    print("No test data accessed.")


if __name__ == "__main__":
    main()
