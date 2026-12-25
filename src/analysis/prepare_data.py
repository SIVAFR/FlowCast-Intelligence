
import json
from pathlib import Path

import pandas as pd


# ============================================================
# FLOWCAST - STAGE 5: LEAKAGE-SAFE MODEL DATA PREPARATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "flowcast_features.csv"
OUTPUT_DIR = ROOT / "data" / "model_ready"
REPORT_DIR = ROOT / "outputs"

HORIZONS = {
    "30min": 30,
    "60min": 60,
    "90min": 90,
    "120min": 120,
}

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

SOURCE_TARGETS = [
    "traffic_volume",
    "avg_speed",
    "travel_time",
    "congestion_level_derived",
    "accident_count",
]


# ============================================================
# 1. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\n1. LOADING FEATURE DATASET")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")

    df = df.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    duplicate_count = df.duplicated(
        subset=["road_id", "timestamp"]
    ).sum()

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate road/timestamp keys. "
            "Resolve these before preparing targets."
        )

    required_columns = [
        "road_id",
        "timestamp",
        *SOURCE_TARGETS,
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print(f"Records: {len(df):,}")
    print(f"Road segments: {df['road_id'].nunique()}")
    print(f"Columns: {len(df.columns)}")

    return df


# ============================================================
# 2. SELECT INPUT FEATURES
# ============================================================

def select_features(df):

    print("\n2. SELECTING INPUT FEATURES")

    excluded_columns = {
        "date",
        "time",
        "timestamp",
        "vehicle_type_dist",
        "vehicle_count",
        "congestion_level",
        "holiday_name",
        "event_name",
    }

    feature_columns = [
        column for column in df.columns
        if column not in excluded_columns
    ]

    print(f"Selected input features: {len(feature_columns)}")

    return feature_columns


# ============================================================
# 3. DEFINE CHRONOLOGICAL SPLIT BOUNDARIES
# ============================================================

def get_split_boundaries(df):

    print("\n3. DEFINING CHRONOLOGICAL SPLITS")

    timestamps = sorted(df["timestamp"].unique())

    total = len(timestamps)

    train_index = int(total * TRAIN_RATIO)
    validation_index = int(
        total * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_end = pd.Timestamp(timestamps[train_index - 1])
    validation_end = pd.Timestamp(
        timestamps[validation_index - 1]
    )
    test_end = pd.Timestamp(timestamps[-1])

    print(f"Unique timestamps: {total:,}")
    print(f"Training ends: {train_end}")
    print(f"Validation ends: {validation_end}")
    print(f"Testing ends: {test_end}")

    return train_end, validation_end, test_end


# ============================================================
# 4. CREATE EXACT FUTURE-TIMESTAMP TARGETS
# ============================================================

def create_horizon_dataset(
    df,
    feature_columns,
    horizon_name,
    minutes,
    train_end,
    validation_end,
    test_end
):

    print(f"\nPreparing {horizon_name} targets...")

    delta = pd.Timedelta(minutes=minutes)

    # Lookup table: exact road_id + timestamp -> observed values.
    lookup = df.set_index(
        ["road_id", "timestamp"]
    )[SOURCE_TARGETS]

    # For every current row, calculate the exact future timestamp.
    future_timestamps = df["timestamp"] + delta

    lookup_keys = pd.MultiIndex.from_arrays(
        [
            df["road_id"].to_numpy(),
            future_timestamps.to_numpy(),
        ],
        names=["road_id", "timestamp"]
    )

    # Reindex only matches exact future timestamps.
    future_values = lookup.reindex(lookup_keys)
    future_values.index = df.index

    # Create the model-ready sample table.
    metadata_columns = [
        "road_id",
        "road_name",
        "timestamp",
    ]

    sample = df[
        metadata_columns + feature_columns
    ].copy()

    sample["target_timestamp"] = future_timestamps

    target_mapping = {}

    for source_column in SOURCE_TARGETS:

        target_name = (
            f"target_{source_column}_{horizon_name}"
        )

        sample[target_name] = future_values[
            source_column
        ].to_numpy()

        target_mapping[source_column] = target_name

    # Binary label: accident recorded at the exact future timestamp.
    accident_count_target = target_mapping["accident_count"]

    accident_risk_target = (
        f"target_accident_risk_{horizon_name}"
    )

    sample[accident_risk_target] = (
        sample[accident_count_target] > 0
    ).astype(float)

    sample.loc[
        sample[accident_count_target].isna(),
        accident_risk_target
    ] = float("nan")

    required_targets = [
        *target_mapping.values(),
        accident_risk_target,
    ]

    initial_count = len(sample)

    # Remove records where the exact future timestamp does not exist.
    sample = sample.dropna(
        subset=required_targets
    ).copy()

    unavailable_target_rows = initial_count - len(sample)

    # --------------------------------------------------------
    # Split by input timestamp AND target timestamp.
    # Both must belong to the same chronological partition.
    # --------------------------------------------------------

    input_time = sample["timestamp"]
    target_time = sample["target_timestamp"]

    train_mask = (
        (input_time <= train_end) &
        (target_time <= train_end)
    )

    validation_mask = (
        (input_time > train_end) &
        (input_time <= validation_end) &
        (target_time > train_end) &
        (target_time <= validation_end)
    )

    test_mask = (
        (input_time > validation_end) &
        (input_time <= test_end) &
        (target_time > validation_end) &
        (target_time <= test_end)
    )

    train_df = sample.loc[train_mask].copy()
    validation_df = sample.loc[validation_mask].copy()
    test_df = sample.loc[test_mask].copy()

    boundary_removed_rows = (
        len(sample) -
        len(train_df) -
        len(validation_df) -
        len(test_df)
    )

    # Save output datasets.
    horizon_dir = OUTPUT_DIR / horizon_name
    horizon_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        horizon_dir / "train.csv",
        index=False
    )

    validation_df.to_csv(
        horizon_dir / "validation.csv",
        index=False
    )

    test_df.to_csv(
        horizon_dir / "test.csv",
        index=False
    )

    print(f"Exact future targets matched: {len(sample):,}")
    print(f"Unavailable future targets: {unavailable_target_rows:,}")
    print(f"Boundary-crossing rows removed: {boundary_removed_rows:,}")
    print(f"Training rows: {len(train_df):,}")
    print(f"Validation rows: {len(validation_df):,}")
    print(f"Testing rows: {len(test_df):,}")

    return {
        "horizon": horizon_name,
        "horizon_minutes": minutes,
        "exact_target_matches": len(sample),
        "unavailable_target_rows": unavailable_target_rows,
        "boundary_removed_rows": boundary_removed_rows,
        "training_rows": len(train_df),
        "validation_rows": len(validation_df),
        "testing_rows": len(test_df),
        "training_input_start": str(train_df["timestamp"].min()),
        "training_input_end": str(train_df["timestamp"].max()),
        "validation_input_start": str(validation_df["timestamp"].min()),
        "validation_input_end": str(validation_df["timestamp"].max()),
        "testing_input_start": str(test_df["timestamp"].min()),
        "testing_input_end": str(test_df["timestamp"].max()),
    }


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("FLOWCAST - LEAKAGE-SAFE MODEL DATA PREPARATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    feature_columns = select_features(df)

    train_end, validation_end, test_end = (
        get_split_boundaries(df)
    )

    results = []

    for horizon_name, minutes in HORIZONS.items():

        result = create_horizon_dataset(
            df=df,
            feature_columns=feature_columns,
            horizon_name=horizon_name,
            minutes=minutes,
            train_end=train_end,
            validation_end=validation_end,
            test_end=test_end,
        )

        results.append(result)

    report = {
        "project": "FlowCast",
        "stage": "Stage 5 - Model Preparation",
        "input_file": str(INPUT_FILE),
        "original_records": len(df),
        "road_segments": int(df["road_id"].nunique()),
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "forecast_horizons_minutes": HORIZONS,
        "split_ratios": {
            "training": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "testing": 1 - TRAIN_RATIO - VALIDATION_RATIO,
        },
        "split_method": "Chronological timestamp split",
        "target_matching": "Exact road_id and future timestamp matching",
        "boundary_protection": (
            "Input timestamp and target timestamp must belong "
            "to the same split."
        ),
        "scaling_applied": False,
        "scaling_policy": "Fit preprocessing on training data only during modelling.",
        "accident_risk_definition": (
            "1 when accident_count is greater than zero at the "
            "exact future target timestamp; otherwise 0."
        ),
        "horizon_results": results,
    }

    report_file = REPORT_DIR / "model_preparation_report.json"

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("MODEL DATA PREPARATION COMPLETED")
    print("=" * 60)

    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Report saved: {report_file}")

    print("\nVALIDATION PROTECTIONS:")
    print("- Exact future timestamps matched per road.")
    print("- Missing future timestamps excluded.")
    print("- Boundary-crossing targets excluded.")
    print("- No random train/test split.")
    print("- No full-dataset scaling.")

    print("\nNEXT: MODEL PREPARATION VALIDATION")


if __name__ == "__main__":
    main()
