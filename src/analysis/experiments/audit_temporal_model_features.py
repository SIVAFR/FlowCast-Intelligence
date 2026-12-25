
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data" / "model_ready" / "30min" / "train.csv"

CATBOOST_MODEL = (
    ROOT
    / "outputs"
    / "catboost_final_attempt"
    / "models"
    / "30min"
    / "selected_best_model.cbm"
)

EXCLUDED_COLUMNS = {
    "timestamp",
    "target_timestamp",
    "road_name",
    "road_id.1",
    "road_name.1",
    "vehicle_count",
}

TEMPORAL_NAMES = {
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
    "is_peak_period",
    "peak_period",
    "is_peak_hour",
    "weekend",
}


def is_temporal_feature(name):
    name_lower = name.lower()

    return (
        name_lower in TEMPORAL_NAMES
        or bool(
            re.search(
                r"(^|_)(hour|minute|weekday|week|month|year|day|"
                r"weekend|peak|time)(_|$)",
                name_lower,
            )
        )
    )


def main():
    print("=" * 76)
    print("FLOWCAST — TEMPORAL MODEL FEATURE AUDIT")
    print("=" * 76)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    print("\n1. LOADING TRAINING SCHEMA ONLY")
    df = pd.read_csv(TRAIN_FILE, nrows=5000)

    print(f"Training columns inspected: {len(df.columns)}")

    feature_columns = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
        and not column.startswith("target_")
    ]

    temporal_columns = [
        column
        for column in feature_columns
        if is_temporal_feature(column)
    ]

    print("\n2. MODEL INPUT FEATURE COUNT")
    print(f"Candidate raw input features: {len(feature_columns)}")

    print("\n3. TEMPORAL FEATURES INCLUDED BY FEATURE SELECTION")

    if temporal_columns:
        for column in temporal_columns:
            print(f"  INCLUDED: {column}")
    else:
        print("  NONE")

    print("\n4. TEMPORAL COLUMNS PRESENT IN TRAIN CSV BUT EXCLUDED")

    excluded_temporal = [
        column
        for column in df.columns
        if column not in feature_columns
        and is_temporal_feature(column)
    ]

    if excluded_temporal:
        for column in excluded_temporal:
            print(f"  EXCLUDED: {column}")
    else:
        print("  NONE")

    print("\n5. EXPECTED TEMPORAL FEATURES NOT PRESENT")

    expected = sorted(TEMPORAL_NAMES)
    missing_expected = [
        name for name in expected
        if name not in df.columns
    ]

    for name in missing_expected:
        print(f"  MISSING: {name}")

    if not missing_expected:
        print("  All expected named temporal features are present.")

    print("\n6. CHECKING STORED FEATURES AGAINST TIMESTAMP")

    if "timestamp" not in df.columns:
        print("  Timestamp column unavailable; consistency check skipped.")
    else:
        timestamps = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

        expected_values = {
            "hour": timestamps.dt.hour,
            "minute": timestamps.dt.minute,
            "day_of_week": timestamps.dt.dayofweek,
            "day_of_month": timestamps.dt.day,
            "day_of_year": timestamps.dt.dayofyear,
            "month": timestamps.dt.month,
            "is_weekend": (timestamps.dt.dayofweek >= 5).astype(float),
            "hour_sin": np.sin(2 * np.pi * timestamps.dt.hour / 24),
            "hour_cos": np.cos(2 * np.pi * timestamps.dt.hour / 24),
            "day_of_week_sin": np.sin(
                2 * np.pi * timestamps.dt.dayofweek / 7
            ),
            "day_of_week_cos": np.cos(
                2 * np.pi * timestamps.dt.dayofweek / 7
            ),
            "month_sin": np.sin(
                2 * np.pi * (timestamps.dt.month - 1) / 12
            ),
            "month_cos": np.cos(
                2 * np.pi * (timestamps.dt.month - 1) / 12
            ),
        }

        for name, expected_series in expected_values.items():
            if name not in df.columns:
                continue

            actual = pd.to_numeric(df[name], errors="coerce")
            valid = actual.notna() & expected_series.notna()

            if valid.sum() == 0:
                print(f"  {name}: NO COMPARABLE VALUES")
                continue

            difference = (
                actual[valid].to_numpy()
                - expected_series[valid].to_numpy()
            )

            max_difference = np.max(np.abs(difference))
            matches = np.isclose(
                actual[valid].to_numpy(),
                expected_series[valid].to_numpy(),
                atol=1e-5,
            ).mean()

            print(
                f"  {name}: match={matches:.4%}, "
                f"max_difference={max_difference:.8f}"
            )

    print("\n7. SAVED CATBOOST MODEL FEATURE NAMES")

    if not CATBOOST_MODEL.exists():
        print(f"  MODEL NOT FOUND: {CATBOOST_MODEL}")
    else:
        model = CatBoostClassifier()
        model.load_model(str(CATBOOST_MODEL))

        saved_features = model.feature_names_

        print(f"  Saved model feature count: {len(saved_features)}")

        saved_temporal = [
            name for name in saved_features
            if is_temporal_feature(name)
        ]

        print("\n  Temporal features actually stored in CatBoost:")

        if saved_temporal:
            for name in saved_temporal:
                print(f"    {name}")
        else:
            print("    NONE")

        print("\n  Saved model feature list:")
        for index, name in enumerate(saved_features, start=1):
            marker = " [TEMPORAL]" if is_temporal_feature(name) else ""
            print(f"    {index:02d}. {name}{marker}")

        print("\n  Comparison with training CSV:")
        missing_from_csv = [
            name for name in saved_features
            if name not in df.columns
        ]

        if missing_from_csv:
            for name in missing_from_csv:
                print(f"    NOT IN TRAIN CSV: {name}")
        else:
            print("    All saved model feature names exist in training CSV.")

    print("\n" + "=" * 76)
    print("AUDIT COMPLETE — NO TRAINING OR MODEL MODIFICATIONS")
    print("Only the training schema and saved model metadata were inspected.")
    print("=" * 76)


if __name__ == "__main__":
    main()
