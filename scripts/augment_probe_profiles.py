from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree


ROOT = Path(__file__).resolve().parents[1]

BASE_FILE = ROOT / "data" / "processed" / "flowcast_features.csv"
EXTERNAL_DIR = (
    ROOT
    / "data"
    / "external"
    / "delhi_traffic_probe_2024"
    / "new_delhi_traffic_dataset"
    / "probe_counts"
    / "geojson"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "augmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_MATCH_DISTANCE_M = 500.0


def project_lonlat(lon, lat, origin_lon, origin_lat):
    """Approximate local metric projection suitable for Delhi-area distances."""
    x = (lon - origin_lon) * 111320.0 * math.cos(math.radians(origin_lat))
    y = (lat - origin_lat) * 110540.0
    return x, y


def main():
    print("=" * 70)
    print("FLOWCAST - 2024 PROBE PROFILE AUGMENTATION")
    print("=" * 70)

    base = pd.read_csv(BASE_FILE)

    # Obtain one coordinate per FlowCast road.
    roads = (
        base[["road_id", "road_name", "latitude", "longitude"]]
        .drop_duplicates("road_id")
        .sort_values("road_id")
        .reset_index(drop=True)
    )

    origin_lat = float(roads["latitude"].mean())
    origin_lon = float(roads["longitude"].mean())

    print(f"\nFlowCast roads: {len(roads)}")
    print(f"External files directory: {EXTERNAL_DIR}")

    files = sorted(EXTERNAL_DIR.glob("*.geojson"))

    if not files:
        raise FileNotFoundError(f"No GeoJSON files found in {EXTERNAL_DIR}")

    print(f"Daily GeoJSON files found: {len(files)}")

    # Aggregate probe counts by segment and hour across the external dates.
    segment_hour_sum = {}
    segment_hour_days = {}
    segment_geometry = {}
    segment_metadata = {}

    for file_idx, file_path in enumerate(files, start=1):
        print(f"\n[{file_idx}/{len(files)}] Processing {file_path.name}")

        with open(file_path, "r", encoding="utf-8") as f:
            geojson = json.load(f)

        features = geojson.get("features", [])

        # Feature 0 is dataset metadata, based on prior schema inspection.
        valid_features = features[1:]

        processed = 0

        for feature in valid_features:
            props = feature.get("properties", {})
            geom_data = feature.get("geometry")

            if not props or not geom_data:
                continue

            segment_id = str(props.get("segmentId"))

            if segment_id in {"None", ""}:
                continue

            coords = geom_data.get("coordinates", [])

            if geom_data.get("type") != "LineString" or len(coords) < 2:
                continue

            if segment_id not in segment_geometry:
                projected_coords = [
                    project_lonlat(
                        lon,
                        lat,
                        origin_lon,
                        origin_lat,
                    )
                    for lon, lat in coords
                ]

                try:
                    line = LineString(projected_coords)
                except Exception:
                    continue

                if line.is_empty or not line.is_valid:
                    continue

                segment_geometry[segment_id] = line

                segment_metadata[segment_id] = {
                    "segmentId": segment_id,
                    "streetName": props.get("streetName"),
                    "speedLimit": props.get("speedLimit"),
                    "frc": props.get("frc"),
                    "distance": props.get("distance"),
                    "newSegmentId": props.get("newSegmentId"),
                }

            observations = props.get("segmentProbeCounts", [])

            for observation in observations:
                timeset = observation.get("timeSet")
                probe_count = observation.get("probeCount")

                if timeset is None or probe_count is None:
                    continue

                # timeSet 2 -> hour 0, timeSet 25 -> hour 23.
                hour = int(timeset) - 2

                if not 0 <= hour <= 23:
                    continue

                key = (segment_id, hour)

                segment_hour_sum[key] = (
                    segment_hour_sum.get(key, 0.0)
                    + float(probe_count)
                )

                segment_hour_days[key] = (
                    segment_hour_days.get(key, 0)
                    + 1
                )

            processed += 1

        print(f"  Segments processed: {processed:,}")

    print("\nExternal profile aggregation complete.")
    print(f"Unique segments: {len(segment_geometry):,}")
    print(f"Segment-hour aggregates: {len(segment_hour_sum):,}")

    # Create segment-level average hourly profile.
    segment_profiles = {}

    for segment_id in segment_geometry:
        profile = []

        for hour in range(24):
            key = (segment_id, hour)

            if key in segment_hour_sum:
                count = segment_hour_days[key]
                average = segment_hour_sum[key] / count if count else np.nan
            else:
                average = np.nan

            profile.append(average)

        segment_profiles[segment_id] = np.array(profile, dtype=float)

    # Build spatial tree over external segment lines.
    segment_ids = list(segment_geometry.keys())
    lines = [segment_geometry[sid] for sid in segment_ids]
    tree = STRtree(lines)

    # Match each FlowCast location to its nearest external segment.
    matches = []

    for _, road in roads.iterrows():
        road_id = road["road_id"]
        road_name = road["road_name"]

        x, y = project_lonlat(
            float(road["longitude"]),
            float(road["latitude"]),
            origin_lon,
            origin_lat,
        )

        point = Point(x, y)

        nearest_index = tree.nearest(point)

        nearest_line = lines[int(nearest_index)]
        distance_m = float(point.distance(nearest_line))

        matched_segment_id = segment_ids[int(nearest_index)]
        metadata = segment_metadata[matched_segment_id]

        accepted = distance_m <= MAX_MATCH_DISTANCE_M

        matches.append(
            {
                "road_id": road_id,
                "flowcast_road_name": road_name,
                "latitude": road["latitude"],
                "longitude": road["longitude"],
                "matched_segment_id": matched_segment_id,
                "external_road_name": metadata["streetName"],
                "external_speed_limit": metadata["speedLimit"],
                "external_frc": metadata["frc"],
                "external_segment_distance": metadata["distance"],
                "match_distance_m": distance_m,
                "match_accepted_500m": accepted,
            }
        )

    match_df = pd.DataFrame(matches)

    print("\n" + "=" * 70)
    print("SPATIAL MATCHING RESULTS")
    print("=" * 70)

    print(
        f"Matches within {MAX_MATCH_DISTANCE_M:.0f}m: "
        f"{match_df['match_accepted_500m'].sum()}/{len(match_df)}"
    )

    print(
        "\nDistance summary:\n",
        match_df["match_distance_m"].describe().round(2),
    )

    print("\nRoad matching table:")
    print(
        match_df[
            [
                "road_id",
                "flowcast_road_name",
                "external_road_name",
                "match_distance_m",
                "match_accepted_500m",
            ]
        ].to_string(index=False)
    )

    # Build one row of historical external profile features per FlowCast road.
    augmented_rows = []

    for match in matches:
        segment_id = match["matched_segment_id"]
        profile = segment_profiles.get(segment_id)

        row = {
            "road_id": match["road_id"],
            "probe_match_distance_m": match["match_distance_m"],
            "probe_match_accepted_500m": match["match_accepted_500m"],
            "probe_external_road_name": match["external_road_name"],
            "probe_external_speed_limit": match["external_speed_limit"],
            "probe_external_frc": match["external_frc"],
        }

        if not match["match_accepted_500m"] or profile is None:
            for hour in range(24):
                row[f"probe_hist_hour_{hour:02d}"] = np.nan

            row["probe_hist_mean"] = np.nan
            row["probe_hist_std"] = np.nan
            row["probe_hist_max"] = np.nan
            row["probe_hist_peak_hour"] = np.nan
            row["probe_hist_night_mean"] = np.nan
            row["probe_hist_morning_peak_mean"] = np.nan
            row["probe_hist_evening_peak_mean"] = np.nan
            row["probe_hist_day_mean"] = np.nan
            row["probe_hist_coverage"] = 0.0

        else:
            for hour, value in enumerate(profile):
                row[f"probe_hist_hour_{hour:02d}"] = value

            valid = profile[~np.isnan(profile)]

            row["probe_hist_mean"] = (
                float(np.mean(valid)) if len(valid) else np.nan
            )
            row["probe_hist_std"] = (
                float(np.std(valid)) if len(valid) else np.nan
            )
            row["probe_hist_max"] = (
                float(np.max(valid)) if len(valid) else np.nan
            )

            row["probe_hist_peak_hour"] = (
                int(np.nanargmax(profile)) if len(valid) else np.nan
            )

            # These are probe-count profile periods, not FlowCast labels.
            row["probe_hist_night_mean"] = np.nanmean(profile[0:6])
            row["probe_hist_morning_peak_mean"] = np.nanmean(profile[7:11])
            row["probe_hist_evening_peak_mean"] = np.nanmean(profile[16:20])
            row["probe_hist_day_mean"] = np.nanmean(profile[10:16])

            row["probe_hist_coverage"] = float(
                np.mean(~np.isnan(profile))
            )

        augmented_rows.append(row)

    augmentation_df = pd.DataFrame(augmented_rows)

    # Save independently; never overwrite original dataset.
    match_path = OUTPUT_DIR / "probe_road_matching_report.csv"
    feature_path = OUTPUT_DIR / "probe_historical_profile_features.csv"

    match_df.to_csv(match_path, index=False)
    augmentation_df.to_csv(feature_path, index=False)

    print("\n" + "=" * 70)
    print("OUTPUTS")
    print("=" * 70)

    print(f"Road matching report: {match_path}")
    print(f"Historical profile features: {feature_path}")

    print("\nFeature table shape:", augmentation_df.shape)

    print("\nFeature preview:")
    print(augmentation_df.head().to_string(index=False))

    print("\nDone. Original FlowCast data was not modified.")


if __name__ == "__main__":
    main()