
"""
FlowCast: Neighbouring-road feature feasibility audit.

READ-ONLY:
- Uses only the existing 30-minute training partition.
- Does not access validation or test data.
- Does not train models.
- Does not create or modify project artifacts.

Checks:
1. Road coordinate consistency.
2. Geographical nearest neighbours.
3. Exact timestamp overlap between roads.
4. Availability of neighbouring traffic volume and speed.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = (
    ROOT / "data" / "model_ready" / "30min" / "train.csv"
)

TOP_NEIGHBOURS = 3
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate geographical distance between two coordinates."""

    lat1, lon1, lat2, lon2 = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return float(
        2 * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(a))
    )


def main():

    print("=" * 70)
    print("FLOWCAST - NEIGHBOUR FEATURE FEASIBILITY AUDIT")
    print("=" * 70)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    print("\nLoading training partition...")
    df = pd.read_csv(TRAIN_FILE)

    # Handle duplicated CSV headers safely.
    duplicated = df.columns[df.columns.duplicated()].tolist()

    if duplicated:
        print(
            "Duplicate headers detected. "
            f"Keeping first occurrence: {duplicated}"
        )
        df = df.loc[:, ~df.columns.duplicated()].copy()

    required = [
        "road_id",
        "latitude",
        "longitude",
        "timestamp",
        "traffic_volume",
        "avg_speed",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print(f"Training rows: {len(df):,}")

    df["road_id"] = df["road_id"].astype(str)

    for column in [
        "latitude",
        "longitude",
        "traffic_volume",
        "avg_speed",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Invalid timestamps found. Investigate before continuing."
        )

    # --------------------------------------------------------
    # 1. ROAD COORDINATE CONSISTENCY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("1. ROAD COORDINATE CONSISTENCY")
    print("=" * 70)

    road_info = []

    for road_id, group in df.groupby("road_id"):

        valid = group.dropna(
            subset=["latitude", "longitude"]
        )

        if valid.empty:
            continue

        median_lat = float(valid["latitude"].median())
        median_lon = float(valid["longitude"].median())

        distances = [
            haversine_km(
                median_lat,
                median_lon,
                lat,
                lon
            )
            for lat, lon in zip(
                valid["latitude"],
                valid["longitude"]
            )
        ]

        road_info.append({
            "road_id": road_id,
            "latitude": median_lat,
            "longitude": median_lon,
            "rows": len(group),
            "coordinate_rows": len(valid),
            "coordinate_spread_max_km": max(distances),
            "unique_timestamps": group["timestamp"].nunique(),
            "duplicate_timestamp_rows": int(
                group["timestamp"].duplicated().sum()
            ),
            "volume_available": int(
                group["traffic_volume"].notna().sum()
            ),
            "speed_available": int(
                group["avg_speed"].notna().sum()
            ),
        })

    roads = pd.DataFrame(road_info)

    if roads.empty:
        raise ValueError("No roads with valid coordinates.")

    roads = roads.sort_values("road_id").reset_index(drop=True)

    print(f"\nUnique roads found: {len(roads)}")

    print(
        roads[
            [
                "road_id",
                "rows",
                "coordinate_spread_max_km",
                "unique_timestamps",
                "duplicate_timestamp_rows",
                "volume_available",
                "speed_available",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # 2. TIMESTAMP SETS
    # --------------------------------------------------------

    timestamp_sets = {
        road_id: set(group["timestamp"].tolist())
        for road_id, group in df.groupby("road_id")
    }

    # --------------------------------------------------------
    # 3. GEOGRAPHICAL NEAREST NEIGHBOURS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("2. GEOGRAPHICAL NEAREST NEIGHBOURS")
    print("=" * 70)

    neighbour_rows = []

    for _, road in roads.iterrows():

        candidates = []

        for _, other in roads.iterrows():

            if road["road_id"] == other["road_id"]:
                continue

            distance = haversine_km(
                road["latitude"],
                road["longitude"],
                other["latitude"],
                other["longitude"],
            )

            candidates.append({
                "road_id": other["road_id"],
                "distance_km": distance,
            })

        candidates.sort(
            key=lambda item: item["distance_km"]
        )

        for rank, neighbour in enumerate(
            candidates[:TOP_NEIGHBOURS],
            start=1
        ):

            road_times = timestamp_sets[road["road_id"]]
            neighbour_times = timestamp_sets[
                neighbour["road_id"]
            ]

            overlap = road_times.intersection(
                neighbour_times
            )

            denominator = min(
                len(road_times),
                len(neighbour_times)
            )

            overlap_pct = (
                len(overlap) / denominator * 100
                if denominator
                else 0.0
            )

            neighbour_rows.append({
                "road_id": road["road_id"],
                "neighbour_rank": rank,
                "neighbour_road_id": neighbour["road_id"],
                "distance_km": neighbour["distance_km"],
                "shared_timestamps": len(overlap),
                "overlap_percent": overlap_pct,
            })

    neighbours = pd.DataFrame(neighbour_rows)

    print(
        neighbours.round(3).to_string(index=False)
    )

    # --------------------------------------------------------
    # 4. PAIRWISE SYNCHRONIZATION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("3. TOP NEIGHBOUR TIMESTAMP SYNCHRONIZATION")
    print("=" * 70)

    pair_results = []

    for _, row in neighbours.iterrows():

        road_id = row["road_id"]
        neighbour_id = row["neighbour_road_id"]

        overlap = (
            timestamp_sets[road_id]
            & timestamp_sets[neighbour_id]
        )

        road_rows = df[df["road_id"] == road_id].set_index(
            "timestamp"
        )

        neighbour_rows_df = df[
            df["road_id"] == neighbour_id
        ].set_index("timestamp")

        shared_index = sorted(overlap)

        if shared_index:

            own = road_rows.loc[shared_index]
            other = neighbour_rows_df.loc[shared_index]

            volume_pairs = pd.DataFrame({
                "own": own["traffic_volume"],
                "neighbour": other["traffic_volume"],
            }).dropna()

            speed_pairs = pd.DataFrame({
                "own": own["avg_speed"],
                "neighbour": other["avg_speed"],
            }).dropna()

            volume_corr = (
                volume_pairs["own"].corr(
                    volume_pairs["neighbour"]
                )
                if len(volume_pairs) >= 3
                else np.nan
            )

            speed_corr = (
                speed_pairs["own"].corr(
                    speed_pairs["neighbour"]
                )
                if len(speed_pairs) >= 3
                else np.nan
            )

            volume_pair_count = len(volume_pairs)
            speed_pair_count = len(speed_pairs)

        else:
            volume_corr = np.nan
            speed_corr = np.nan
            volume_pair_count = 0
            speed_pair_count = 0

        pair_results.append({
            "road_id": road_id,
            "neighbour_road_id": neighbour_id,
            "distance_km": row["distance_km"],
            "shared_timestamps": len(overlap),
            "volume_pairs": volume_pair_count,
            "speed_pairs": speed_pair_count,
            "volume_correlation": volume_corr,
            "speed_correlation": speed_corr,
        })

    pair_df = pd.DataFrame(pair_results)

    print(
        pair_df.round(4).to_string(index=False)
    )

    # --------------------------------------------------------
    # 5. OVERALL FEASIBILITY SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("4. FEASIBILITY SUMMARY")
    print("=" * 70)

    print(f"Roads identified: {len(roads)}")
    print(f"Neighbour pairs checked: {len(neighbours)}")

    print(
        "Median nearest-neighbour distance: "
        f"{neighbours.groupby('road_id').first()['distance_km'].median():.3f} km"
    )

    print(
        "Median timestamp overlap: "
        f"{neighbours['overlap_percent'].median():.2f}%"
    )

    print(
        "Pairs with at least 90% timestamp overlap: "
        f"{int((neighbours['overlap_percent'] >= 90).sum())}"
    )

    print(
        "Pairs with at least 100 shared volume observations: "
        f"{int((pair_df['volume_pairs'] >= 100).sum())}"
    )

    print(
        "Pairs with at least 100 shared speed observations: "
        f"{int((pair_df['speed_pairs'] >= 100).sum())}"
    )

    print("\nAudit complete.")
    print("No models trained. No files modified.")
    print("No validation or test data accessed.")


if __name__ == "__main__":
    main()
