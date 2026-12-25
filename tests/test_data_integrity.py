

from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "flowcast_features.csv"

EXPECTED_COLUMNS = 49
EXPECTED_RECORDS = 176701
EXPECTED_ROADS = 25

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

VALID_CONGESTION_LABELS = {
    "Free-flow",
    "Moderate",
    "Heavy",
    "Severe",
}


@pytest.fixture(scope="module")
def dataset():
    assert DATA_PATH.exists(), f"Dataset not found: {DATA_PATH}"
    return pd.read_csv(DATA_PATH, low_memory=False)


# --------------------------------------------------
# DATASET STRUCTURE
# --------------------------------------------------

def test_dataset_has_expected_shape(dataset):
    assert len(dataset) == EXPECTED_RECORDS
    assert len(dataset.columns) == EXPECTED_COLUMNS


def test_dataset_has_required_columns(dataset):
    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataset.columns
    ]

    assert not missing, f"Missing columns: {missing}"


def test_dataset_has_no_duplicate_rows(dataset):
    assert dataset.duplicated().sum() == 0


# --------------------------------------------------
# ROAD AND TIMESTAMP INTEGRITY
# --------------------------------------------------

def test_dataset_has_expected_road_count(dataset):
    assert dataset["road_id"].nunique() == EXPECTED_ROADS


def test_dataset_has_no_missing_road_ids(dataset):
    assert dataset["road_id"].notna().all()


def test_dataset_timestamps_are_valid(dataset):
    timestamps = pd.to_datetime(
        dataset["timestamp"],
        errors="coerce",
    )

    assert timestamps.notna().all()


def test_dataset_timestamp_range(dataset):
    timestamps = pd.to_datetime(dataset["timestamp"])

    assert timestamps.min() == pd.Timestamp("2025-01-01 00:00:00")
    assert timestamps.max() == pd.Timestamp("2025-05-31 23:30:00")


# --------------------------------------------------
# NUMERIC DATA VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "column",
    [
        "traffic_volume",
        "avg_speed",
        "travel_time",
        "occupancy",
        "volume_capacity_ratio",
        "road_capacity",
    ],
)
def test_numeric_columns_have_no_missing_values(dataset, column):
    assert dataset[column].notna().all()


def test_traffic_volume_is_non_negative(dataset):
    assert (dataset["traffic_volume"] >= 0).all()


def test_average_speed_is_non_negative(dataset):
    assert (dataset["avg_speed"] >= 0).all()


def test_travel_time_is_positive(dataset):
    assert (dataset["travel_time"] > 0).all()


def test_vehicle_shares_are_within_valid_range(dataset):
    columns = [
        "vehicle_share_2W",
        "vehicle_share_Car",
        "vehicle_share_LCV",
        "vehicle_share_HCV",
    ]

    assert dataset[columns].ge(0).all().all()
    assert dataset[columns].le(1).all().all()


def test_vehicle_shares_sum_within_rounding_tolerance(dataset):
    columns = [
        "vehicle_share_2W",
        "vehicle_share_Car",
        "vehicle_share_LCV",
        "vehicle_share_HCV",
    ]

    totals = dataset[columns].sum(axis=1)

    assert totals.between(0.98, 1.02).all()


# --------------------------------------------------
# CONGESTION DATA VALIDATION
# --------------------------------------------------

def test_derived_congestion_has_no_missing_values(dataset):
    assert dataset["congestion_level_derived"].notna().all()


def test_derived_congestion_labels_are_valid(dataset):
    actual_labels = set(
        dataset["congestion_level_derived"].unique()
    )

    assert actual_labels == VALID_CONGESTION_LABELS


def test_accident_count_is_non_negative(dataset):
    assert (dataset["accident_count"] >= 0).all()


# --------------------------------------------------
# FEATURE DATA VALIDATION
# --------------------------------------------------

def test_calendar_features_are_within_valid_ranges(dataset):
    assert dataset["hour"].between(0, 23).all()
    assert dataset["minute"].between(0, 59).all()
    assert dataset["day_of_week"].between(0, 6).all()
    assert dataset["month"].between(1, 12).all()


def test_binary_features_contain_only_zero_or_one(dataset):
    columns = [
        "public_holiday",
        "event_flag",
        "roadwork_flag",
        "is_weekend",
        "traffic_volume_was_missing",
        "avg_speed_was_missing",
        "occupancy_was_missing",
    ]

    for column in columns:
        assert set(dataset[column].dropna().unique()).issubset(
            {0, 1}
        ), f"Invalid binary values in {column}"


def test_cyclical_features_are_within_unit_range(dataset):
    columns = [
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
    ]

    for column in columns:
        assert dataset[column].between(-1.001, 1.001).all()
