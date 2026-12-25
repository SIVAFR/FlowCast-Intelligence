
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

ORIGINAL = (
    ROOT / "outputs" / "congestion_error_diagnostics_2026-11-10"
    / "all_validation_predictions.csv"
)

SPECIALIST = (
    ROOT / "outputs" / "severe_transition_specialist_experiment_01"
    / "predictions" / "validation_predictions.csv"
)

KEYS = ["road_id", "timestamp"]

def main():
    original = pd.read_csv(ORIGINAL, low_memory=False)
    specialist = pd.read_csv(SPECIALIST, low_memory=False)

    print("=" * 70)
    print("SPECIALIST INTEGRATION COMPATIBILITY AUDIT")
    print("=" * 70)

    print("\n===== ROW COUNTS =====")
    print("Original:", len(original))
    print("Specialist:", len(specialist))

    required_original = KEYS + [
        "actual_class",
        "blend_60_40_prediction",
        "congestion_level_derived",
    ]

    required_specialist = KEYS + [
        "actual_binary",
        "specialist_probability_severe",
        "specialist_prediction",
        "analysis_hour",
    ]

    for name, df, required in [
        ("Original", original, required_original),
        ("Specialist", specialist, required_specialist),
    ]:
        missing = [c for c in required if c not in df.columns]
        print(f"\n{name} missing columns:", missing)

        if missing:
            raise ValueError(f"{name} file is missing required columns.")

    for name, df in [
        ("Original", original),
        ("Specialist", specialist),
    ]:
        print(f"\n{name} duplicate key rows:")
        print(df.duplicated(KEYS, keep=False).sum())

    original["_timestamp_key"] = pd.to_datetime(
        original["timestamp"], errors="coerce"
    )
    specialist["_timestamp_key"] = pd.to_datetime(
        specialist["timestamp"], errors="coerce"
    )

    original["_road_key"] = original["road_id"].astype(str)
    specialist["_road_key"] = specialist["road_id"].astype(str)

    key_columns = ["_road_key", "_timestamp_key"]

    print("\n===== KEY MATCHING =====")
    original_keys = set(map(tuple, original[key_columns].to_numpy()))
    specialist_keys = set(map(tuple, specialist[key_columns].to_numpy()))

    print("Original unique keys:", len(original_keys))
    print("Specialist unique keys:", len(specialist_keys))
    print("Common keys:", len(original_keys & specialist_keys))
    print("Original-only keys:", len(original_keys - specialist_keys))
    print("Specialist-only keys:", len(specialist_keys - original_keys))

    if original.duplicated(key_columns).any():
        raise ValueError(
            "Original has duplicate road/timestamp keys. "
            "A many-to-one merge must not be attempted."
        )

    if specialist.duplicated(key_columns).any():
        raise ValueError(
            "Specialist has duplicate road/timestamp keys. "
            "A many-to-one merge must not be attempted."
        )

    merged = original.merge(
        specialist[
            key_columns
            + [
                "actual_binary",
                "specialist_probability_severe",
                "specialist_prediction",
                "analysis_hour",
            ]
        ],
        on=key_columns,
        how="inner",
        validate="one_to_one",
        suffixes=("_original", "_specialist"),
    )

    print("\n===== MERGE VALIDATION =====")
    print("Matched rows:", len(merged))
    print("Original rows:", len(original))

    print("\n===== ACTUAL LABEL CONSISTENCY =====")
    expected_binary = (
        merged["target_congestion_level_derived_30min"]
        .astype(str).str.strip().str.lower()
        .eq("severe")
        .astype(int)
    )

    # Specialist only contains current Severe -> future Heavy/Severe.
    print(
        "Binary target mismatches:",
        (expected_binary != merged["actual_binary"]).sum()
    )

    print("\n===== ELIGIBLE SPECIALIST ROWS =====")
    current_severe = (
        merged["congestion_level_derived"]
        .astype(str).str.strip().str.lower()
        .eq("severe")
    )

    eligible_hours = merged["analysis_hour"].isin(
        [7, 8, 9, 17, 18]
    )

    eligible_prediction = merged[
        "blend_60_40_prediction"
    ].astype(str).str.strip().str.lower().isin(
        ["heavy", "severe"]
    )

    eligible = current_severe & eligible_hours & eligible_prediction

    print("Eligible matched rows:", int(eligible.sum()))
    print("Current Severe:", int(current_severe.sum()))
    print("Investigated hours:", int(eligible_hours.sum()))
    print("Original Heavy/Severe predictions:", int(eligible_prediction.sum()))

    print("\n===== SPECIALIST ACTUAL TARGET COUNTS =====")
    print(
        merged.loc[eligible, "actual_binary"]
        .value_counts()
        .sort_index()
    )

    print("\nAudit complete. No files modified.")
    print("No models trained.")
    print("No final test data accessed.")

if __name__ == "__main__":
    main()
