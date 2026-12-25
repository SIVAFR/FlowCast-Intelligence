
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "flowcast_features.csv"

REQUIRED_COLUMNS = [
    "road_id",
    "road_name",
    "latitude",
    "longitude",
    "timestamp",
    "traffic_volume",
    "avg_speed",
    "travel_time",
    "occupancy",
    "volume_capacity_ratio",
    "congestion_level_derived",
]

CONGESTION_LABELS = {
    0: "Free-flow",
    1: "Heavy",
    2: "Moderate",
    3: "Severe",
}


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    """Load the verified historical FlowCast dataset once."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.astype(str).str.strip()

    missing = [column for column in REQUIRED_COLUMNS if column not in df]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "road_id"]).copy()
    df = df.sort_values(["timestamp", "road_id"]).reset_index(drop=True)

    return df


def get_dataset_metadata() -> dict:
    df = load_dataset()
    latest = df["timestamp"].max()

    latest_rows = df[df["timestamp"] == latest]
    all_roads = set(df["road_id"].astype(str).unique())
    observed_roads = set(latest_rows["road_id"].astype(str))

    return {
        "dataset_mode": "historical",
        "record_count": int(len(df)),
        "road_count": int(len(all_roads)),
        "latest_snapshot_road_count": int(latest_rows["road_id"].nunique()),
        "missing_latest_road_ids": sorted(all_roads - observed_roads),
        "first_timestamp": df["timestamp"].min().isoformat(),
        "latest_timestamp": latest.isoformat(),
        "source": "data/processed/flowcast_features.csv",
    }


def get_latest_snapshot() -> pd.DataFrame:
    """Return only roads observed at the exact latest timestamp."""
    df = load_dataset()
    latest = df["timestamp"].max()

    snapshot = df.loc[df["timestamp"] == latest].copy()
    return snapshot.sort_values("road_id").reset_index(drop=True)


def get_road_history(road_id: str, limit: int = 500) -> pd.DataFrame:
    df = load_dataset()

    history = df.loc[df["road_id"].astype(str) == str(road_id)]
    return history.tail(limit).copy()


def get_corridor_features(snapshot: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduce the selected corridor model's five features.

    Same-time corridor values exclude the current road.
    Lag values use the overall corridor mean from the
    immediately preceding 30-minute timestamp.
    """
    df = snapshot.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    history = load_dataset()
    latest = df["timestamp"].max()
    previous_time = latest - pd.Timedelta(minutes=30)

    previous_rows = history.loc[
        history["timestamp"] == previous_time
    ]

    previous_vcr = previous_rows["volume_capacity_ratio"].mean()
    previous_speed = previous_rows["avg_speed"].mean()

    for source, destination in (
        ("volume_capacity_ratio", "cor_vcr"),
        ("avg_speed", "cor_speed"),
    ):
        total = df.groupby("timestamp")[source].transform("sum")
        count = df.groupby("timestamp")[source].transform("count")
        own = df[source]

        other_count = count - own.notna().astype(int)
        other_sum = total - own.fillna(0)

        df[destination] = other_sum / other_count.where(other_count > 0)

    df["cor_vcr_lag1"] = previous_vcr
    df["cor_speed_lag1"] = previous_speed

    df["own_vcr_minus_cor"] = (
        df["volume_capacity_ratio"] - df["cor_vcr"]
    )

    return df


def _json_safe(value):
    """Convert Pandas/NumPy values and non-finite floats to JSON-safe values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    return value


def serialize_roads(df: pd.DataFrame) -> list[dict]:
    """Convert observed road records into strictly JSON-safe dictionaries."""
    records = df.copy()

    return [
        {
            str(key): _json_safe(value)
            for key, value in record.items()
        }
        for record in records.to_dict(orient="records")
    ]
