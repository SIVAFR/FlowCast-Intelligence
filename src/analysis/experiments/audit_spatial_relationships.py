
"""
FlowCast — Spatial Relationship Audit (Direction 1B)

READ-ONLY:
- Reads only data/model_ready/30min/train.csv
- Does not train models.
- Does not access validation or test data.
- Does not modify project artifacts.

Checks:
1. Reciprocal nearest-neighbour relationships.
2. Distance versus traffic correlation.
3. Congestion-class agreement between nearby roads.
4. Available road metadata that may indicate connectivity.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "data" / "model_ready" / "30min" / "train.csv"

TOP_NEIGHBOURS = 3
EARTH_RADIUS_KM = 6371.0

REQUIRED = [
    "road_id",
    "latitude",
    "longitude",
    "timestamp",
    "traffic_volume",
    "avg_speed",
]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = np.radians(
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return float(
        2 * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(a))
    )


def derive_congestion(df):
    """Use existing labels, or derive current-time PRD labels."""

    if "congestion_level_derived" in df.columns:
        labels = pd.to_numeric(
            df["congestion_level_derived"],
            errors="coerce"
        )
        if labels.notna().any():
            return labels

    if "road_capacity" not in df.columns:
        return None

    volume = pd.to_numeric(
        df["traffic_volume"], errors="coerce"
    )
    capacity = pd.to_numeric(
        df["road_capacity"], errors="coerce"
    )

    vc_ratio = volume / (capacity / 2)

    labels = pd.Series(
        np.select(
            [
                vc_ratio < 0.50,
                vc_ratio < 0.80,
                vc_ratio < 1.00,
            ],
            [0, 1, 2],
            default=3,
        ),
        index=df.index,
        dtype="float64",
    )

    labels[vc_ratio.isna()] = np.nan
    return labels


def main():
    print("=" * 72)
    print("FLOWCAST — SPATIAL RELATIONSHIP AUDIT")
    print("=" * 72)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    print("\nLoading training partition only...")
    df = pd.read_csv(TRAIN_FILE)

    duplicated = df.columns[df.columns.duplicated()].tolist()
    if duplicated:
        print(f"Duplicate headers: {duplicated}")
        df = df.loc[:, ~df.columns.duplicated()].copy()

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print(f"Training rows: {len(df):,}")

    df["road_id"] = df["road_id"].astype(str)

    for col in [
        "latitude", "longitude", "traffic_volume", "avg_speed"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")

    duplicate_count = int(
        df.duplicated(["road_id", "timestamp"]).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate road/timestamp rows. "
            "Resolve these before pairwise comparison."
        )

    df["_congestion_class"] = derive_congestion(df)

    # ------------------------------------------------------
    # 1. ROAD LOCATIONS AND METADATA
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("1. ROAD METADATA")
    print("=" * 72)

    metadata_candidates = [
        "road_name", "road_type", "road_category",
        "road_direction", "direction", "bearing",
        "orientation", "lanes", "road_capacity",
        "start_node", "end_node", "from_node", "to_node",
        "connected_roads", "upstream_road_id",
        "downstream_road_id", "junction_id",
    ]

    available_metadata = [
        c for c in metadata_candidates if c in df.columns
    ]

    print("Potential connectivity/direction columns:")
    print(available_metadata if available_metadata else "None found")

    roads = (
        df.groupby("road_id")
        .agg(
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            rows=("timestamp", "size"),
            timestamps=("timestamp", "nunique"),
        )
        .dropna(subset=["latitude", "longitude"])
        .reset_index()
    )

    print(f"\nRoads with valid coordinates: {len(roads)}")

    # ------------------------------------------------------
    # 2. BUILD TOP-3 GEOGRAPHICAL NEIGHBOURS
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("2. NEAREST-NEIGHBOUR RELATIONSHIPS")
    print("=" * 72)

    nearest = {}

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

            candidates.append((other["road_id"], distance))

        candidates.sort(key=lambda x: x[1])
        nearest[road["road_id"]] = candidates[:TOP_NEIGHBOURS]

    directed_pairs = []
    for road_id, candidates in nearest.items():
        for rank, (neighbour_id, distance) in enumerate(
            candidates, start=1
        ):
            directed_pairs.append({
                "road_id": road_id,
                "neighbour_id": neighbour_id,
                "rank": rank,
                "distance_km": distance,
            })

    pair_table = pd.DataFrame(directed_pairs)

    nearest_rank = {
        (row["road_id"], row["neighbour_id"]): row["rank"]
        for row in directed_pairs
    }

    pair_table["reciprocal"] = pair_table.apply(
        lambda r: (
            (r["neighbour_id"], r["road_id"]) in nearest_rank
        ),
        axis=1,
    )

    print(
        pair_table.round(3).to_string(index=False)
    )

    reciprocal_count = int(
        pair_table.drop_duplicates(
            subset=["road_id", "neighbour_id"]
        )["reciprocal"].sum()
    )

    print(
        f"\nReciprocal directed relationships: "
        f"{reciprocal_count}/{len(pair_table)}"
    )

    # ------------------------------------------------------
    # 3. MATCH TRAFFIC AT EXACT TIMESTAMPS
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("3. TRAFFIC AND CONGESTION RELATIONSHIPS")
    print("=" * 72)

    road_data = {}

    for road_id, group in df.groupby("road_id"):
        road_data[road_id] = (
            group.set_index("timestamp")
            .sort_index()
        )

    results = []

    for pair in directed_pairs:
        road_id = pair["road_id"]
        neighbour_id = pair["neighbour_id"]

        own = road_data[road_id]
        other = road_data[neighbour_id]

        shared = own.index.intersection(other.index)

        aligned = pd.DataFrame({
            "volume_own": own.loc[shared, "traffic_volume"],
            "volume_neighbour": other.loc[
                shared, "traffic_volume"
            ],
            "speed_own": own.loc[shared, "avg_speed"],
            "speed_neighbour": other.loc[
                shared, "avg_speed"
            ],
            "class_own": own.loc[
                shared, "_congestion_class"
            ],
            "class_neighbour": other.loc[
                shared, "_congestion_class"
            ],
        })

        volume = aligned[
            ["volume_own", "volume_neighbour"]
        ].dropna()

        speed = aligned[
            ["speed_own", "speed_neighbour"]
        ].dropna()

        classes = aligned[
            ["class_own", "class_neighbour"]
        ].dropna()

        volume_corr = (
            volume["volume_own"].corr(
                volume["volume_neighbour"]
            )
            if len(volume) >= 3 else np.nan
        )

        speed_corr = (
            speed["speed_own"].corr(
                speed["speed_neighbour"]
            )
            if len(speed) >= 3 else np.nan
        )

        if len(classes):
            exact_agreement = (
                classes["class_own"]
                == classes["class_neighbour"]
            ).mean()

            within_one_class = (
                (
                    classes["class_own"]
                    - classes["class_neighbour"]
                ).abs() <= 1
            ).mean()
        else:
            exact_agreement = np.nan
            within_one_class = np.nan

        results.append({
            **pair,
            "shared_timestamps": len(shared),
            "volume_pairs": len(volume),
            "speed_pairs": len(speed),
            "class_pairs": len(classes),
            "volume_correlation": volume_corr,
            "speed_correlation": speed_corr,
            "class_exact_agreement": exact_agreement,
            "class_within_one": within_one_class,
        })

    results_df = pd.DataFrame(results)

    print(
        results_df.round(4).to_string(index=False)
    )

    # ------------------------------------------------------
    # 4. DISTANCE VERSUS CORRELATION
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("4. DISTANCE VERSUS TRAFFIC CORRELATION")
    print("=" * 72)

    valid_volume = results_df.dropna(
        subset=["distance_km", "volume_correlation"]
    )

    valid_speed = results_df.dropna(
        subset=["distance_km", "speed_correlation"]
    )

    if len(valid_volume) >= 3:
        print(
            "Spearman(distance, volume correlation): "
            f"{valid_volume['distance_km'].corr(valid_volume['volume_correlation'], method='spearman'):.4f}"
        )

    if len(valid_speed) >= 3:
        print(
            "Spearman(distance, speed correlation): "
            f"{valid_speed['distance_km'].corr(valid_speed['speed_correlation'], method='spearman'):.4f}"
        )

    distance_bins = [0, 1, 2, 3, 5, 10, np.inf]
    distance_labels = [
        "0–1 km", "1–2 km", "2–3 km",
        "3–5 km", "5–10 km", ">10 km"
    ]

    results_df["distance_band"] = pd.cut(
        results_df["distance_km"],
        bins=distance_bins,
        labels=distance_labels,
        right=True,
    )

    print("\nMean correlations by distance band:")
    print(
        results_df.groupby(
            "distance_band",
            observed=False
        )[
            [
                "volume_correlation",
                "speed_correlation",
                "class_exact_agreement",
                "class_within_one",
            ]
        ]
        .mean()
        .round(4)
        .to_string()
    )

    # ------------------------------------------------------
    # 5. SUMMARY
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("5. AUDIT SUMMARY")
    print("=" * 72)

    print(f"Roads analysed: {len(roads)}")
    print(f"Directed neighbour pairs: {len(results_df)}")
    print(
        "Reciprocal directed relationships: "
        f"{int(pair_table['reciprocal'].sum())}"
    )

    print(
        "Median volume correlation: "
        f"{results_df['volume_correlation'].median():.4f}"
    )

    print(
        "Median speed correlation: "
        f"{results_df['speed_correlation'].median():.4f}"
    )

    print(
        "Median exact congestion agreement: "
        f"{results_df['class_exact_agreement'].median():.4f}"
    )

    print(
        "Median within-one-class agreement: "
        f"{results_df['class_within_one'].median():.4f}"
    )

    print("\nAudit complete.")
    print("No models trained.")
    print("No files modified.")
    print("No validation or test data accessed.")


if __name__ == "__main__":
    main()
