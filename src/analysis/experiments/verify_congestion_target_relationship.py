
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "data/model_ready/30min/train.csv"

df = pd.read_csv(TRAIN_FILE)

LABEL_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

volume = pd.to_numeric(
    df["target_traffic_volume_30min"], errors="coerce"
)
capacity = pd.to_numeric(df["road_capacity"], errors="coerce")

actual = df[
    "target_congestion_level_derived_30min"
].map(LABEL_MAP)

valid = (
    volume.notna()
    & capacity.notna()
    & actual.notna()
    & (capacity > 0)
)

ratio = volume[valid] / (capacity[valid] / 2)

calculated = np.select(
    [
        ratio < 0.5,
        (ratio >= 0.5) & (ratio < 0.8),
        (ratio >= 0.8) & (ratio < 1.0),
        ratio >= 1.0,
    ],
    [0, 1, 2, 3],
)

actual_valid = actual[valid].to_numpy(dtype=int)
matches = calculated == actual_valid

print("=" * 65)
print("CONGESTION TARGET RELATIONSHIP AUDIT")
print("=" * 65)

print("Training rows:", len(df))
print("Valid rows:", int(valid.sum()))
print("Invalid rows:", int((~valid).sum()))
print("Exact matches:", int(matches.sum()))
print("Exact match rate:", f"{matches.mean():.4%}")

print("\nMismatch distribution:")
mismatch = pd.DataFrame({
    "actual": actual_valid[~matches],
    "calculated": calculated[~matches],
})

if len(mismatch):
    print(mismatch.value_counts().to_string())
else:
    print("No mismatches.")

print("\nActual class distribution:")
print(actual.value_counts().sort_index())

print("\nTarget timestamp alignment:")
timestamp = pd.to_datetime(df["timestamp"])
target_timestamp = pd.to_datetime(df["target_timestamp"])

aligned = (
    target_timestamp == timestamp + pd.Timedelta(minutes=30)
)
print(f"30-minute alignment: {aligned.mean():.4%}")

print("\nTRAIN-ONLY AUDIT COMPLETE")
print("No validation/test access.")
print("No models or artifacts modified.")
