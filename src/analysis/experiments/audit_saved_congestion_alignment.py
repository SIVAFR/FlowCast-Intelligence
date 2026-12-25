
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SOURCE_PATH = ROOT / "data/processed/flowcast_features.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

HORIZON = pd.Timedelta(minutes=30)

SOURCE_TARGET = "congestion_level_derived"
SAVED_TARGET = "target_congestion_level_derived_30min"


def main():
    print("=" * 70)
    print("FLOWCAST — SAVED CONGESTION ALIGNMENT AUDIT")
    print("=" * 70)

    source = pd.read_csv(SOURCE_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    source["timestamp"] = pd.to_datetime(
        source["timestamp"], errors="raise"
    )

    validation["timestamp"] = pd.to_datetime(
        validation["timestamp"], errors="raise"
    )

    validation["target_timestamp"] = pd.to_datetime(
        validation["target_timestamp"], errors="raise"
    )

    keys = ["road_id", "timestamp"]

    if source.duplicated(keys).any():
        raise ValueError("Duplicate source road/timestamp keys.")

    if validation.duplicated(keys).any():
        raise ValueError("Duplicate validation road/timestamp keys.")

    print("\nSource rows:", len(source))
    print("Validation rows:", len(validation))

    source_lookup = source.set_index(keys)

    # 1. Future timestamp check
    expected_target_timestamps = (
        validation["timestamp"] + HORIZON
    )

    timestamp_match = (
        validation["target_timestamp"]
        == expected_target_timestamps
    )

    print("\n1. FUTURE TIMESTAMP CHECK")
    print("Correct timestamps:", int(timestamp_match.sum()))
    print("Incorrect timestamps:", int((~timestamp_match).sum()))

    # 2. Current congestion feature
    validation_keys = pd.MultiIndex.from_frame(
        validation[keys]
    )

    current_source = source_lookup.reindex(validation_keys)

    expected_current = (
        current_source[SOURCE_TARGET]
        .reset_index(drop=True)
        .astype("string")
    )

    actual_current = (
        validation[SOURCE_TARGET]
        .reset_index(drop=True)
        .astype("string")
    )

    current_match = (
        expected_current.fillna("__MISSING__")
        == actual_current.fillna("__MISSING__")
    )

    print("\n2. CURRENT CONGESTION FEATURE")
    print("Matching source values:", int(current_match.sum()))
    print("Mismatches:", int((~current_match).sum()))

    # 3. Exact future congestion target
    future_keys = pd.MultiIndex.from_arrays(
        [
            validation["road_id"].to_numpy(),
            validation["target_timestamp"].to_numpy(),
        ],
        names=keys,
    )

    future_source = source_lookup.reindex(future_keys)

    expected_future = (
        future_source[SOURCE_TARGET]
        .reset_index(drop=True)
        .astype("string")
    )

    actual_future = (
        validation[SAVED_TARGET]
        .reset_index(drop=True)
        .astype("string")
    )

    target_match = (
        expected_future.fillna("__MISSING__")
        == actual_future.fillna("__MISSING__")
    )

    print("\n3. FUTURE CONGESTION TARGET")
    print("Matching future values:", int(target_match.sum()))
    print("Mismatches:", int((~target_match).sum()))

    # 4. Future source availability
    future_exists = expected_future.notna()

    print("\n4. FUTURE SOURCE AVAILABILITY")
    print("Future values available:", int(future_exists.sum()))
    print("Future values missing:", int((~future_exists).sum()))

    # 5. Summary
    checks = {
        "Target timestamps": bool(timestamp_match.all()),
        "Current feature alignment": bool(current_match.all()),
        "Future target alignment": bool(target_match.all()),
        "Future values available": bool(future_exists.all()),
    }

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print("\nRead-only audit. No datasets or models modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
