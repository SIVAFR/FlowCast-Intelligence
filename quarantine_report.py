
"""
FlowCast — Data Quarantine and Quality Audit

READS:
    data/traffic_sensor_log.csv
    data/interim/traffic_deduplicated.csv
    data/interim/traffic_validated.csv

WRITES:
    data/quarantine/traffic_quarantined_rows.csv
    data/quarantine/traffic_validation_corrections.csv
    data/quarantine/data_quality_report.json

Does not modify source datasets.
"""

import json
from pathlib import Path
from collections import Counter

import pandas as pd


# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parent

RAW_FILE = ROOT / "data" / "traffic_sensor_log.csv"
DEDUP_FILE = ROOT / "data" / "interim" / "traffic_deduplicated.csv"
VALIDATED_FILE = ROOT / "data" / "interim" / "traffic_validated.csv"

OUTPUT_DIR = ROOT / "data" / "quarantine"

QUARANTINE_FILE = OUTPUT_DIR / "traffic_quarantined_rows.csv"
CORRECTIONS_FILE = OUTPUT_DIR / "traffic_validation_corrections.csv"
REPORT_FILE = OUTPUT_DIR / "data_quality_report.json"

KEY_COLUMNS = ["road_id", "date", "time"]

VALIDATION_COLUMNS = [
    "traffic_volume",
    "avg_speed",
    "occupancy"
]


# ==================================================
# 2. HELPERS
# ==================================================

def load_dataset(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def validate_schema(raw, dedup, validated):

    if not (
        list(raw.columns)
        == list(dedup.columns)
        == list(validated.columns)
    ):
        raise SystemExit(
            "ERROR: Dataset schemas do not match."
        )

    missing = [
        column
        for column in KEY_COLUMNS + VALIDATION_COLUMNS
        if column not in raw.columns
    ]

    if missing:
        raise SystemExit(
            f"ERROR: Required columns missing: {missing}"
        )


def build_keyed_dataset(df, name):

    keyed = df.set_index(
        KEY_COLUMNS,
        drop=False
    )

    if not keyed.index.is_unique:
        raise SystemExit(
            f"ERROR: Duplicate road/date/time keys in {name}."
        )

    return keyed


def count_blanks(df):

    return {
        column: int(
            (df[column].str.strip() == "").sum()
        )
        for column in df.columns
    }


# ==================================================
# 3. LOAD DATASETS
# ==================================================

def main():

    print("=" * 60)
    print("FLOWCAST — DATA QUARANTINE AND QUALITY AUDIT")
    print("=" * 60)

    raw = load_dataset(RAW_FILE)
    dedup = load_dataset(DEDUP_FILE)
    validated = load_dataset(VALIDATED_FILE)

    validate_schema(raw, dedup, validated)

    print(f"\nRaw rows:       {len(raw):,}")
    print(f"Deduplicated:   {len(dedup):,}")
    print(f"Validated:      {len(validated):,}")

    # ==================================================
    # 4. VERIFY EXACT DUPLICATE REMOVAL
    # ==================================================

    duplicate_mask = raw.duplicated(keep="first")

    quarantined = raw.loc[duplicate_mask].copy()

    quarantined["quarantine_reason"] = (
        "exact_duplicate_row"
    )

    expected_dedup = raw.drop_duplicates(
        keep="first"
    )

    expected_counter = Counter(
        expected_dedup.itertuples(
            index=False,
            name=None
        )
    )

    actual_counter = Counter(
        dedup.itertuples(
            index=False,
            name=None
        )
    )

    missing_records = sum(
        (expected_counter - actual_counter).values()
    )

    unexpected_records = sum(
        (actual_counter - expected_counter).values()
    )

    print("\n--- DUPLICATE RECONCILIATION ---")
    print(f"Exact duplicates removed: {int(duplicate_mask.sum()):,}")
    print(f"Missing records:          {missing_records:,}")
    print(f"Unexpected records:       {unexpected_records:,}")

    if missing_records or unexpected_records:
        raise SystemExit(
            "ERROR: Deduplicated dataset does not match "
            "raw data after exact duplicate removal."
        )

    # ==================================================
    # 5. VERIFY VALIDATION DATASET BY ROAD/TIME KEY
    # ==================================================

    before = build_keyed_dataset(
        dedup,
        "deduplicated dataset"
    )

    after = build_keyed_dataset(
        validated,
        "validated dataset"
    )

    if set(before.index) != set(after.index):
        raise SystemExit(
            "ERROR: Road/date/time key sets differ "
            "between deduplicated and validated datasets."
        )

    # Reorder validated records to match deduplicated keys.
    after = after.reindex(before.index)

    print("\n--- VALIDATION ALIGNMENT ---")
    print("Duplicate keys in deduplicated: 0")
    print("Duplicate keys in validated:   0")
    print("Same road/time key set:         PASS")

    # ==================================================
    # 6. IDENTIFY VALIDATION CHANGES
    # ==================================================

    changed_masks = {}

    for column in before.columns:

        changed_masks[column] = (
            before[column] != after[column]
        )

    changed_cells_per_column = {
        column: int(mask.sum())
        for column, mask in changed_masks.items()
    }

    changed_rows_mask = pd.DataFrame(
        changed_masks
    ).any(axis=1)

    changed_row_count = int(
        changed_rows_mask.sum()
    )

    changed_cell_count = int(
        sum(changed_cells_per_column.values())
    )

    unexpected_columns = [
        column
        for column, count in changed_cells_per_column.items()
        if count > 0
        and column not in VALIDATION_COLUMNS
    ]

    if unexpected_columns:
        raise SystemExit(
            "ERROR: Unexpected columns modified during validation: "
            f"{unexpected_columns}"
        )

    # ==================================================
    # 7. VERIFY VALIDATION RULES
    # ==================================================

    validation_rules = {
        "traffic_volume": {
            "reason": "negative_traffic_volume",
            "invalid": lambda x: x < 0
        },
        "avg_speed": {
            "reason": "invalid_avg_speed",
            "invalid": lambda x: (x <= 0) | (x > 120)
        },
        "occupancy": {
            "reason": "invalid_occupancy",
            "invalid": lambda x: (x < 0) | (x > 100)
        }
    }

    invalid_counts = {}
    corrections = []
    correction_reason_counts = {}

    for column, rule in validation_rules.items():

        old_numeric = pd.to_numeric(
            before[column],
            errors="coerce"
        )

        invalid_mask = (
            old_numeric.notna()
            & rule["invalid"](old_numeric)
        )

        changed_mask = changed_masks[column]

        # Every invalid value must have been modified.
        if (invalid_mask & ~changed_mask).any():
            raise SystemExit(
                f"ERROR: Invalid {column} values "
                "remain unchanged."
            )

        # Every invalid value must have been converted to blank.
        if (invalid_mask & (after[column] != "")).any():
            raise SystemExit(
                f"ERROR: Invalid {column} values "
                "were not converted to blank."
            )

        invalid_counts[column] = int(
            invalid_mask.sum()
        )

        # Every modification must correspond to the
        # expected validation rule.
        if (changed_mask & ~invalid_mask).any():
            raise SystemExit(
                f"ERROR: Unexpected modification detected "
                f"in {column}."
            )

        if (changed_mask & (after[column] != "")).any():
            raise SystemExit(
                f"ERROR: Unexpected replacement value "
                f"detected in {column}."
            )

        correction_reason_counts[
            rule["reason"]
        ] = int(changed_mask.sum())

    # ==================================================
    # 8. CREATE CORRECTION RECORDS
    # ==================================================

    for key in before.index[changed_rows_mask]:

        record = {
            "road_id": key[0],
            "date": key[1],
            "time": key[2]
        }

        reasons = []

        for column, rule in validation_rules.items():

            old_value = before.at[key, column]
            new_value = after.at[key, column]

            if old_value == new_value:
                continue

            record[f"{column}_before"] = old_value
            record[f"{column}_after"] = new_value
            record[f"{column}_reason"] = rule["reason"]

            reasons.append(rule["reason"])

        record["validation_reasons"] = "; ".join(reasons)

        corrections.append(record)

    corrections_df = pd.DataFrame(corrections)

    if len(corrections_df) != changed_row_count:
        raise SystemExit(
            "ERROR: Correction record count does not match "
            "modified row count."
        )

    # ==================================================
    # 9. QUALITY DIAGNOSTICS
    # ==================================================

    blank_values = count_blanks(raw)

    negative_values = {}

    for column in raw.columns:

        numeric = pd.to_numeric(
            raw[column],
            errors="coerce"
        )

        if numeric.notna().mean() > 0.90:

            negative_values[column] = int(
                (numeric < 0).sum()
            )

    # ==================================================
    # 10. RECONCILIATION
    # ==================================================

    duplicate_count = int(duplicate_mask.sum())

    reconciliation_passed = (
        len(raw) - duplicate_count == len(dedup)
        and len(dedup) == len(validated)
        and missing_records == 0
        and unexpected_records == 0
        and set(before.index) == set(after.index)
    )

    if not reconciliation_passed:
        raise SystemExit(
            "ERROR: Final dataset reconciliation failed."
        )

    # ==================================================
    # 11. BUILD REPORT
    # ==================================================

    report = {

        "project": "FlowCast",

        "audit": (
            "Raw, deduplicated and validated traffic datasets"
        ),

        "raw_rows": int(len(raw)),

        "deduplicated_rows": int(len(dedup)),

        "validated_rows": int(len(validated)),

        "duplicate_rows_removed": duplicate_count,

        "validation_rows_modified": changed_row_count,

        "validation_cells_modified": changed_cell_count,

        "changed_cells_per_column": {
            column: count
            for column, count in changed_cells_per_column.items()
            if count > 0
        },

        "invalid_measurements_detected": invalid_counts,

        "validation_correction_reasons": (
            correction_reason_counts
        ),

        "rows_removed_during_validation": 0,

        "deduplication_missing_records": missing_records,

        "deduplication_unexpected_records": unexpected_records,

        "duplicate_road_date_time_rows_in_raw": int(
            raw.duplicated(
                subset=KEY_COLUMNS,
                keep="first"
            ).sum()
        ),

        "deduplicated_duplicate_keys": int(
            dedup.duplicated(KEY_COLUMNS).sum()
        ),

        "validated_duplicate_keys": int(
            validated.duplicated(KEY_COLUMNS).sum()
        ),

        "same_validation_key_set": True,

        "row_reconciliation_passed": (
            reconciliation_passed
        ),

        "blank_values_per_column": blank_values,

        "negative_values_per_numeric_column": negative_values,

        "important_note": (
            "The original validation script was not located. "
            "Validation behaviour was reconstructed and verified "
            "by comparing deduplicated and validated datasets. "
            "Invalid measurements were converted to blank values, "
            "not removed as complete records. The correction CSV "
            "preserves the original and resulting values."
        )
    }

    # ==================================================
    # 12. SAVE OUTPUTS
    # ==================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    quarantined.to_csv(
        QUARANTINE_FILE,
        index=False
    )

    corrections_df.to_csv(
        CORRECTIONS_FILE,
        index=False
    )

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # ==================================================
    # 13. FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 60)
    print("FINAL DATA QUALITY AUDIT")
    print("=" * 60)

    print(f"Raw rows:                  {len(raw):,}")
    print(f"Deduplicated rows:         {len(dedup):,}")
    print(f"Validated rows:            {len(validated):,}")

    print(f"\nDuplicate rows removed:   {duplicate_count:,}")
    print(f"Validation rows modified: {changed_row_count:,}")
    print(f"Validation cells changed: {changed_cell_count:,}")

    print("\nInvalid measurements:")

    for column, count in invalid_counts.items():
        print(f"{column}: {count:,}")

    print("\nReconciliation:")
    print("PASS")

    print("\nGenerated files:")
    print(QUARANTINE_FILE)
    print(CORRECTIONS_FILE)
    print(REPORT_FILE)

    print("\nDATA QUALITY AUDIT COMPLETED")


if __name__ == "__main__":
    main()
