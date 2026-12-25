
from fastapi.testclient import TestClient
from unittest.mock import patch
import pytest

from backend.main import app, _records_from_payload

client = TestClient(app)


# --------------------------------------------------
# BASIC API TESTS
# --------------------------------------------------

def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "FlowCast"
    assert response.json()["status"] == "running"


def test_api_routes_are_registered():
    paths = {route.path for route in app.routes}

    assert "/api/health" in paths
    assert "/api/overview" in paths
    assert "/api/roads" in paths
    assert "/api/predict/regression/{target}" in paths
    assert "/api/predict/congestion" in paths
    assert "/api/predict/accident-risk" in paths


# --------------------------------------------------
# REGRESSION VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "target",
    ["traffic_volume", "avg_speed", "travel_time"],
)
def test_regression_accepts_supported_targets(target):
    with patch(
        "backend.main.predict_regression",
        return_value={"status": "mocked"},
    ) as mocked:
        response = client.get(
            f"/api/predict/regression/{target}?horizon=30"
        )

    assert response.status_code == 200
    assert response.json()["status"] == "mocked"
    mocked.assert_called_once()


def test_regression_rejects_invalid_target():
    response = client.get(
        "/api/predict/regression/invalid_target?horizon=30"
    )

    assert response.status_code == 400


@pytest.mark.parametrize("horizon", [30, 60, 90, 120])
def test_regression_accepts_supported_horizons(horizon):
    with patch(
        "backend.main.predict_regression",
        return_value={"status": "mocked"},
    ):
        response = client.get(
            f"/api/predict/regression/traffic_volume?horizon={horizon}"
        )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "horizon, expected_status",
    [
        (45, 400),
        (150, 422),
        (200, 422),
    ],
)
def test_regression_rejects_unsupported_horizons(
    horizon,
    expected_status,
):
    response = client.get(
        f"/api/predict/regression/traffic_volume?horizon={horizon}"
    )

    assert response.status_code == expected_status


# --------------------------------------------------
# CONGESTION AND ACCIDENT VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/predict/congestion",
        "/api/predict/accident-risk",
    ],
)
def test_classification_endpoints_accept_valid_horizon(endpoint):
    function = (
        "backend.main.predict_congestion"
        if "congestion" in endpoint
        else "backend.main.predict_accident_risk"
    )

    with patch(function, return_value={"status": "mocked"}):
        response = client.get(f"{endpoint}?horizon=60")

    assert response.status_code == 200


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/predict/congestion",
        "/api/predict/accident-risk",
    ],
)
def test_classification_endpoints_reject_invalid_horizon(endpoint):
    response = client.get(f"{endpoint}?horizon=45")

    assert response.status_code == 400


# --------------------------------------------------
# INPUT RECORD VALIDATION
# --------------------------------------------------

def test_empty_records_are_rejected():
    with pytest.raises(Exception) as error:
        _records_from_payload({"records": []})

    assert getattr(error.value, "status_code", None) == 400


def test_missing_records_are_rejected():
    with pytest.raises(Exception) as error:
        _records_from_payload({})

    assert getattr(error.value, "status_code", None) == 400


def test_non_object_records_are_rejected():
    with pytest.raises(Exception) as error:
        _records_from_payload({"records": ["invalid"]})

    assert getattr(error.value, "status_code", None) == 400


def test_valid_records_are_converted_to_dataframe():
    result = _records_from_payload(
        {
            "records": [
                {"road_id": "R001", "traffic_volume": 120},
                {"road_id": "R002", "traffic_volume": 150},
            ]
        }
    )

    assert len(result) == 2
    assert "road_id" in result.columns
    assert "traffic_volume" in result.columns


# --------------------------------------------------
# POST REGRESSION VALIDATION
# --------------------------------------------------

def test_post_regression_rejects_invalid_target():
    response = client.post(
        "/api/predict/regression/invalid",
        json={
            "horizon": 30,
            "records": [{"road_id": "R001"}],
        },
    )

    assert response.status_code == 400


def test_post_regression_rejects_invalid_horizon():
    response = client.post(
        "/api/predict/regression/traffic_volume",
        json={
            "horizon": 45,
            "records": [{"road_id": "R001"}],
        },
    )

    assert response.status_code == 400


def test_post_regression_rejects_empty_records():
    response = client.post(
        "/api/predict/regression/traffic_volume",
        json={
            "horizon": 30,
            "records": [],
        },
    )

    assert response.status_code == 400


def test_post_regression_uses_mocked_inference():
    with patch(
        "backend.main.predict_regression",
        return_value={"status": "mocked"},
    ) as mocked:
        response = client.post(
            "/api/predict/regression/traffic_volume",
            json={
                "horizon": 30,
                "records": [{"road_id": "R001"}],
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "mocked"
    mocked.assert_called_once()


# --------------------------------------------------
# API ERROR HANDLING
# --------------------------------------------------

PREDICTION_ENDPOINTS = [
    (
        "/api/predict/regression/traffic_volume?horizon=30",
        "backend.main.predict_regression",
    ),
    (
        "/api/predict/congestion?horizon=30",
        "backend.main.predict_congestion",
    ),
    (
        "/api/predict/accident-risk?horizon=30",
        "backend.main.predict_accident_risk",
    ),
]


@pytest.mark.parametrize(
    "endpoint,function",
    PREDICTION_ENDPOINTS,
)
@pytest.mark.parametrize(
    "exception,status_code",
    [
        (FileNotFoundError, 404),
        (ValueError, 400),
        (RuntimeError, 500),
    ],
)
def test_get_prediction_error_handling(
    endpoint,
    function,
    exception,
    status_code,
):
    with patch(
        function,
        side_effect=exception("Test error"),
    ):
        response = client.get(endpoint)

    assert response.status_code == status_code


# --------------------------------------------------
# POST CONGESTION AND ACCIDENT TESTS
# --------------------------------------------------

@pytest.mark.parametrize(
    "endpoint,function",
    [
        (
            "/api/predict/congestion",
            "backend.main.predict_congestion",
        ),
        (
            "/api/predict/accident-risk",
            "backend.main.predict_accident_risk",
        ),
    ],
)
def test_post_classification_uses_mocked_inference(
    endpoint,
    function,
):
    with patch(
        function,
        return_value={"status": "mocked"},
    ) as mocked:
        response = client.post(
            endpoint,
            json={
                "horizon": 30,
                "records": [{"road_id": "R001"}],
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "mocked"
    mocked.assert_called_once()


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/predict/congestion",
        "/api/predict/accident-risk",
    ],
)
def test_post_classification_rejects_invalid_horizon(endpoint):
    response = client.post(
        endpoint,
        json={
            "horizon": 45,
            "records": [{"road_id": "R001"}],
        },
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/predict/congestion",
        "/api/predict/accident-risk",
    ],
)
def test_post_classification_rejects_empty_records(endpoint):
    response = client.post(
        endpoint,
        json={
            "horizon": 30,
            "records": [],
        },
    )

    assert response.status_code == 400
