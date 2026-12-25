
import numpy as np
import pandas as pd
import pytest

from backend import service


@pytest.fixture
def sample_dataset():
    return pd.DataFrame(
        [
            {
                "road_id": "R002",
                "road_name": "Road Two",
                "latitude": 11.1,
                "longitude": 75.3,
                "timestamp": "2025-01-01 10:30:00",
                "traffic_volume": 150,
                "avg_speed": 40,
                "travel_time": 120,
                "occupancy": 0.5,
                "volume_capacity_ratio": 0.7,
                "congestion_level_derived": 2,
            },
            {
                "road_id": "R001",
                "road_name": "Road One",
                "latitude": 11.2,
                "longitude": 75.4,
                "timestamp": "2025-01-01 10:00:00",
                "traffic_volume": 100,
                "avg_speed": 50,
                "travel_time": 100,
                "occupancy": 0.3,
                "volume_capacity_ratio": 0.4,
                "congestion_level_derived": 1,
            },
            {
                "road_id": "R001",
                "road_name": "Road One",
                "latitude": 11.2,
                "longitude": 75.4,
                "timestamp": "2025-01-01 10:30:00",
                "traffic_volume": 120,
                "avg_speed": 45,
                "travel_time": 110,
                "occupancy": 0.4,
                "volume_capacity_ratio": 0.5,
                "congestion_level_derived": 1,
            },
        ]
    )


@pytest.fixture
def temporary_dataset(tmp_path, monkeypatch, sample_dataset):
    path = tmp_path / "flowcast_features.csv"
    sample_dataset.to_csv(path, index=False)

    monkeypatch.setattr(service, "DATA_PATH", path)
    service.load_dataset.cache_clear()

    yield path

    service.load_dataset.cache_clear()


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

def test_load_dataset_successfully(temporary_dataset):
    result = service.load_dataset()

    assert len(result) == 3
    assert "road_id" in result.columns
    assert "timestamp" in result.columns


def test_load_dataset_parses_timestamps(temporary_dataset):
    result = service.load_dataset()

    assert pd.api.types.is_datetime64_any_dtype(
        result["timestamp"]
    )


def test_load_dataset_sorts_records(temporary_dataset):
    result = service.load_dataset()

    assert result["timestamp"].is_monotonic_increasing


def test_load_dataset_rejects_missing_file(tmp_path, monkeypatch):
    missing_path = tmp_path / "missing.csv"

    monkeypatch.setattr(service, "DATA_PATH", missing_path)
    service.load_dataset.cache_clear()

    try:
        with pytest.raises(FileNotFoundError):
            service.load_dataset()
    finally:
        service.load_dataset.cache_clear()


def test_load_dataset_rejects_missing_required_columns(
    temporary_dataset,
):
    data = pd.read_csv(temporary_dataset)
    data = data.drop(columns=["travel_time"])
    data.to_csv(temporary_dataset, index=False)

    service.load_dataset.cache_clear()

    try:
        with pytest.raises(ValueError, match="travel_time"):
            service.load_dataset()
    finally:
        service.load_dataset.cache_clear()


def test_load_dataset_removes_invalid_timestamps_and_road_ids(
    temporary_dataset,
):
    data = pd.read_csv(temporary_dataset)

    invalid_timestamp = data.iloc[0].copy()
    invalid_timestamp["timestamp"] = "invalid-date"

    missing_road = data.iloc[1].copy()
    missing_road["road_id"] = np.nan

    data = pd.concat(
        [
            data,
            pd.DataFrame([invalid_timestamp, missing_road]),
        ],
        ignore_index=True,
    )

    data.to_csv(temporary_dataset, index=False)
    service.load_dataset.cache_clear()

    try:
        result = service.load_dataset()

        assert len(result) == 3
        assert result["timestamp"].notna().all()
        assert result["road_id"].notna().all()
    finally:
        service.load_dataset.cache_clear()


# --------------------------------------------------
# DATASET METADATA AND SNAPSHOTS
# --------------------------------------------------

def test_get_dataset_metadata(temporary_dataset):
    result = service.get_dataset_metadata()

    assert result["dataset_mode"] == "historical"
    assert result["record_count"] == 3
    assert result["road_count"] == 2
    assert result["latest_snapshot_road_count"] == 2
    assert result["missing_latest_road_ids"] == []


def test_get_latest_snapshot_returns_latest_records(
    temporary_dataset,
):
    result = service.get_latest_snapshot()

    assert len(result) == 2
    assert result["timestamp"].nunique() == 1
    assert result["road_id"].tolist() == ["R001", "R002"]


# --------------------------------------------------
# ROAD HISTORY
# --------------------------------------------------

def test_get_road_history_returns_correct_road(
    temporary_dataset,
):
    result = service.get_road_history("R001")

    assert len(result) == 2
    assert result["road_id"].eq("R001").all()


def test_get_road_history_respects_limit(temporary_dataset):
    result = service.get_road_history("R001", limit=1)

    assert len(result) == 1
    assert result.iloc[0]["timestamp"] == pd.Timestamp(
        "2025-01-01 10:30:00"
    )


def test_get_road_history_returns_empty_for_unknown_road(
    temporary_dataset,
):
    result = service.get_road_history("UNKNOWN")

    assert result.empty


# --------------------------------------------------
# JSON SERIALIZATION
# --------------------------------------------------

def test_serialize_roads_converts_timestamps_and_numpy_values():
    data = pd.DataFrame(
        [
            {
                "road_id": "R001",
                "timestamp": pd.Timestamp("2025-01-01 10:00:00"),
                "traffic_volume": np.int64(120),
                "avg_speed": np.float64(45.5),
            }
        ]
    )

    result = service.serialize_roads(data)

    assert isinstance(result, list)
    assert result[0]["timestamp"] == "2025-01-01T10:00:00"
    assert result[0]["traffic_volume"] == 120
    assert result[0]["avg_speed"] == 45.5


def test_serialize_roads_converts_non_finite_values_to_none():
    data = pd.DataFrame(
        [
            {
                "road_id": "R001",
                "missing_value": np.nan,
                "infinite_value": np.inf,
            }
        ]
    )

    result = service.serialize_roads(data)

    assert result[0]["missing_value"] is None
    assert result[0]["infinite_value"] is None


def test_serialize_roads_handles_pandas_missing_values():
    data = pd.DataFrame(
        {
            "road_id": ["R001"],
            "optional_value": pd.Series([pd.NA], dtype="object"),
        }
    )

    result = service.serialize_roads(data)

    assert result[0]["optional_value"] is None
