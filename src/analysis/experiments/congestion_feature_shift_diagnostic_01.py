
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

LABEL_COLUMN = "congestion_level_derived"
TIMESTAMP_COLUMN = "timestamp"

CLASS_NAMES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}

FEATURES = [
    "volume_capacity_ratio",
    "avg_speed",
    "occupancy",
    "traffic_volume",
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
    "hour",
    "minute",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "month",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
]


def normalize_labels(series):
    mapping = {
        "free-flow": 0,
        "free flow": 0,
        "moderate": 1,
        "heavy": 2,
        "severe": 3,
    }

    result = []

    for value in series:
        if pd.isna(value):
            result.append(np.nan)
        elif isinstance(value, (int, np.integer)):
            result.append(int(value))
        elif isinstance(value, (float, np.floating)) and value.is_integer():
            result.append(int(value))
        else:
            result.append(mapping.get(str(value).strip().lower(), np.nan))

    return pd.Series(result, index=series.index, dtype="float64")


def describe_feature(series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "missing_pct": series.isna().mean() * 100,
        }

    return {
        "median": values.median(),
        "q25": values.quantile(0.25),
        "q75": values.quantile(0.75),
        "missing_pct": series.isna().mean() * 100,
    }


def compare_feature(train_values, validation_values):
    a = pd.to_numeric(train_values, errors="coerce").dropna()
    b = pd.to_numeric(validation_values, errors="coerce").dropna()

    if len(a) < 2 or len(b) < 2:
        return np.nan

    return float(ks_2samp(a, b).statistic)


def main():
    for path in [TRAIN_PATH, VALIDATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    validation = pd.read_csv(VALIDATION_PATH, low_memory=False)

    required = [LABEL_COLUMN, TIMESTAMP_COLUMN]
    for column in required:
        if column not in train.columns or column not in validation.columns:
            raise ValueError(f"Required column missing: {column}")

    train[TIMESTAMP_COLUMN] = pd.to_datetime(
        train[TIMESTAMP_COLUMN], errors="coerce"
    )

    validation[TIMESTAMP_COLUMN] = pd.to_datetime(
        validation[TIMESTAMP_COLUMN], errors="coerce"
    )

    train["_class_id"] = normalize_labels(train[LABEL_COLUMN])
    validation["_class_id"] = normalize_labels(
        validation[LABEL_COLUMN]
    )

    train = train.dropna(subset=["_class_id", TIMESTAMP_COLUMN]).copy()
    validation = validation.dropna(subset=["_class_id"]).copy()

    # Reconstruct the same chronological boundaries used by OOF.
    unique_times = np.sort(train[TIMESTAMP_COLUMN].unique())
    n = len(unique_times)

    boundaries = [
        unique_times[int(n * 0.70)],
        unique_times[int(n * 0.80)],
        unique_times[int(n * 0.90)],
        unique_times[-1] + np.timedelta64(1, "ns"),
    ]

    conditions = [
        (train[TIMESTAMP_COLUMN] >= boundaries[0])
        & (train[TIMESTAMP_COLUMN] < boundaries[1]),

        (train[TIMESTAMP_COLUMN] >= boundaries[1])
        & (train[TIMESTAMP_COLUMN] < boundaries[2]),

        (train[TIMESTAMP_COLUMN] >= boundaries[2])
        & (train[TIMESTAMP_COLUMN] < boundaries[3]),
    ]

    train["_fold"] = np.select(
        conditions,
        ["Fold 1", "Fold 2", "Fold 3"],
        default="Warm-up",
    )

    folds = {
        "Fold 1": train[train["_fold"] == "Fold 1"],
        "Fold 2": train[train["_fold"] == "Fold 2"],
        "Fold 3": train[train["_fold"] == "Fold 3"],
        "Validation": validation,
    }

    print("\nFLOWCAST — FEATURE DISTRIBUTION SHIFT")
    print("Read-only diagnostic. No training or test-set access.")

    print("\n" + "=" * 85)
    print("DATASET WINDOWS")
    print("=" * 85)

    for name, frame in folds.items():
        if name == "Validation":
            time_range = (
                f"{frame[TIMESTAMP_COLUMN].min()} to "
                f"{frame[TIMESTAMP_COLUMN].max()}"
            )
        else:
            time_range = (
                f"{frame[TIMESTAMP_COLUMN].min()} to "
                f"{frame[TIMESTAMP_COLUMN].max()}"
            )

        print(f"\n{name}: {len(frame):,} rows")
        print(f"Time: {time_range}")

        counts = frame["_class_id"].value_counts(normalize=True) * 100

        for class_id, class_name in CLASS_NAMES.items():
            print(
                f"  {class_name:12s}: "
                f"{counts.get(class_id, 0):6.2f}%"
            )

    available_features = [
        feature for feature in FEATURES
        if feature in train.columns and feature in validation.columns
    ]

    print("\n" + "=" * 85)
    print("CLASS-WISE FEATURE SHIFT: FOLD 3 vs VALIDATION")
    print("=" * 85)

    for class_id in [2, 3]:
        class_name = CLASS_NAMES[class_id]

        fold3 = folds["Fold 3"]
        val = folds["Validation"]

        fold3_class = fold3[fold3["_class_id"] == class_id]
        val_class = val[val["_class_id"] == class_id]

        print(f"\n\n{'#' * 85}")
        print(
            f"{class_name.upper()} — "
            f"Fold 3 ({len(fold3_class):,}) vs "
            f"Validation ({len(val_class):,})"
        )
        print("#" * 85)

        results = []

        for feature in available_features:
            shift = compare_feature(
                fold3_class[feature],
                val_class[feature],
            )

            fold_stats = describe_feature(fold3_class[feature])
            val_stats = describe_feature(val_class[feature])

            results.append({
                "feature": feature,
                "ks_stat": shift,
                "fold3_median": fold_stats["median"],
                "validation_median": val_stats["median"],
                "fold3_q25": fold_stats["q25"],
                "fold3_q75": fold_stats["q75"],
                "validation_q25": val_stats["q25"],
                "validation_q75": val_stats["q75"],
                "fold3_missing_pct": fold_stats["missing_pct"],
                "validation_missing_pct": val_stats["missing_pct"],
            })

        report = pd.DataFrame(results).sort_values(
            "ks_stat", ascending=False, na_position="last"
        )

        print(
            report.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 85)
    print("CATEGORICAL DISTRIBUTION CHECK")
    print("=" * 85)

    categorical_features = [
        "weather_condition",
        "public_holiday",
        "event_flag",
        "roadwork_flag",
        "is_weekend",
    ]

    for class_id in [2, 3]:
        print(f"\n{CLASS_NAMES[class_id]}:")

        for feature in categorical_features:
            if feature not in train.columns or feature not in validation.columns:
                continue

            print(f"\n{feature}")

            for dataset_name, frame in [
                ("Fold 3", folds["Fold 3"]),
                ("Validation", folds["Validation"]),
            ]:
                subset = frame[frame["_class_id"] == class_id]

                distribution = (
                    subset[feature]
                    .fillna("MISSING")
                    .astype(str)
                    .value_counts(normalize=True)
                    .head(8) * 100
                )

                print(f"  {dataset_name}:")
                for category, percentage in distribution.items():
                    print(f"    {category}: {percentage:.2f}%")

    print("\nDIAGNOSTIC COMPLETE.")
    print("No models trained or modified. No test data accessed.")


if __name__ == "__main__":
    main()
