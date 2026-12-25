
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from backend.service import (
    get_corridor_features,
    get_latest_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]

STANDARD_MODEL_DIRS = {
    30: ROOT / "outputs" / "advanced_models" / "models",
    90: ROOT / "outputs" / "advanced_models" / "models",
    60: ROOT / "outputs" / "advanced_models_extended" / "models",
    120: ROOT / "outputs" / "advanced_models_extended" / "models",
}

REGRESSION_TARGETS = {
    "traffic_volume": "best_traffic_volume",
    "avg_speed": "best_avg_speed",
    "travel_time": "best_travel_time",
}

SUPPORTED_HORIZONS = (30, 60, 90, 120)

ACCIDENT_MODEL_PATHS = {
    30: (
        ROOT / "outputs" / "accident_risk_final"
        / "accident_risk_30min_xgboost.joblib"
    ),
    60: (
        ROOT / "outputs" / "accident_horizon_models_01"
        / "accident_risk_60min_xgboost.joblib"
    ),
    90: (
        ROOT / "outputs" / "accident_horizon_models_01"
        / "accident_risk_90min_xgboost.joblib"
    ),
    120: (
        ROOT / "outputs" / "accident_horizon_models_01"
        / "accident_risk_120min_xgboost.joblib"
    ),
}

CORRIDOR_CONGESTION_MODEL_PATH = (
    ROOT / "outputs" / "congestion_corridor_final_test_01"
    / "plus_corridor_v1_seed42.cbm"
)

CORRIDOR_CONGESTION_LABELS = {
    0: "Free-flow",
    1: "Heavy",
    2: "Moderate",
    3: "Severe",
}

CONGESTION_CATEGORICAL_FEATURES = [
    "road_id",
    "weather_station_id",
    "weather_condition",
    "congestion_level_derived",
]


def _check_horizon(horizon: int) -> None:
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon}. "
            f"Choose one of {SUPPORTED_HORIZONS}."
        )


@lru_cache(maxsize=20)
def load_joblib_model(path_string: str) -> Any:
    """Load a saved joblib model once and cache it."""
    path = Path(path_string)

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    return joblib.load(path)


@lru_cache(maxsize=1)
def load_corridor_congestion_model() -> CatBoostClassifier:
    """Load the selected 45-feature corridor CatBoost model."""
    if not CORRIDOR_CONGESTION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Corridor model not found: {CORRIDOR_CONGESTION_MODEL_PATH}"
        )

    model = CatBoostClassifier()
    model.load_model(str(CORRIDOR_CONGESTION_MODEL_PATH))
    return model


def _regression_model_path(target: str, horizon: int) -> Path:
    _check_horizon(horizon)

    if target not in REGRESSION_TARGETS:
        raise ValueError(f"Unsupported regression target: {target}")

    filename = (
        f"{REGRESSION_TARGETS[target]}_{horizon}min.joblib"
    )

    return STANDARD_MODEL_DIRS[horizon] / filename


def _validate_prediction_count(
    predictions: np.ndarray,
    expected_count: int,
    model_name: str,
) -> None:
    if len(predictions) != expected_count:
        raise ValueError(
            f"{model_name} returned {len(predictions)} predictions "
            f"for {expected_count} input records."
        )


def _prepare_pipeline_input(
    model: Any,
    records: pd.DataFrame,
) -> pd.DataFrame:
    """Prepare columns in the exact order expected by a saved pipeline."""
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Saved pipeline does not expose feature_names_in_."
        )

    features = list(model.feature_names_in_)
    missing = [column for column in features if column not in records.columns]

    if missing:
        raise ValueError(
            f"Input data is missing model features: {missing}"
        )

    X = records.loc[:, features].copy()

    preprocessor = model.named_steps.get("preprocessor")
    categorical_columns = []

    if preprocessor is not None and hasattr(preprocessor, "transformers_"):
        for name, _, columns in preprocessor.transformers_:
            if name == "categorical":
                categorical_columns = list(columns)
                break

    for column in categorical_columns:
        X[column] = X[column].fillna("missing").astype(str)

    return X


def _prepare_accident_input(
    package: dict,
    records: pd.DataFrame,
) -> pd.DataFrame:
    features = package["feature_columns"]
    missing = [column for column in features if column not in records.columns]

    if missing:
        raise ValueError(
            f"Input data is missing accident-model features: {missing}"
        )

    X = records.loc[:, features].copy()

    for column in package["categorical_columns"]:
        X[column] = X[column].fillna("missing").astype(str)

    return X


def _prepare_corridor_input(
    model: CatBoostClassifier,
    records: pd.DataFrame,
) -> pd.DataFrame:
    features = list(model.feature_names_)
    missing = [column for column in features if column not in records.columns]

    if missing:
        raise ValueError(
            f"Input data is missing corridor-model features: {missing}"
        )

    X = records.loc[:, features].copy()

    for column in CONGESTION_CATEGORICAL_FEATURES:
        X[column] = X[column].fillna("missing").astype(str)

    return X


def _forecast_timestamp(
    observed_timestamp: Any,
    horizon: int,
) -> str:
    timestamp = pd.Timestamp(observed_timestamp)
    return (timestamp + pd.Timedelta(minutes=horizon)).isoformat()


def _base_prediction_record(
    row: pd.Series,
    horizon: int,
    model_name: str,
) -> dict:
    return {
        "road_id": str(row["road_id"]),
        "road_name": str(row.get("road_name", row["road_id"])),
        "observed_timestamp": pd.Timestamp(
            row["timestamp"]
        ).isoformat(),
        "forecast_timestamp": _forecast_timestamp(
            row["timestamp"], horizon
        ),
        "horizon_minutes": horizon,
        "model": model_name,
    }


def predict_regression(
    target: str,
    horizon: int,
    snapshot: pd.DataFrame | None = None,
) -> dict:
    """
    Predict traffic volume, average speed or travel time
    for each road in the latest observed snapshot.
    """
    _check_horizon(horizon)

    if target not in REGRESSION_TARGETS:
        raise ValueError(f"Unsupported regression target: {target}")

    records = (
        get_latest_snapshot()
        if snapshot is None
        else snapshot.copy()
    )

    if records.empty:
        raise ValueError("No road observations are available.")

    path = _regression_model_path(target, horizon)
    model = load_joblib_model(str(path))
    X = _prepare_pipeline_input(model, records)

    predictions = np.asarray(model.predict(X)).reshape(-1)

    _validate_prediction_count(
        predictions, len(records), path.name
    )

    results = []

    for (_, row), prediction in zip(records.iterrows(), predictions):
        result = _base_prediction_record(
            row,
            horizon,
            path.name,
        )
        result["target"] = target
        result["predicted_value"] = float(prediction)
        results.append(result)

    return {
        "target": target,
        "horizon_minutes": horizon,
        "model": path.name,
        "prediction_count": len(results),
        "predictions": results,
    }


def _load_standard_congestion_labels(horizon: int) -> dict:
    model_dir = STANDARD_MODEL_DIRS[horizon]
    label_path = model_dir / f"congestion_label_map_{horizon}min.json"

    if label_path.exists():
        with label_path.open("r", encoding="utf-8") as file:
            raw = json.load(file)

        return {int(key): value for key, value in raw.items()}

    # The 60-minute model uses string class labels.
    # This verified mapping provides their corresponding numeric IDs.
    return CORRIDOR_CONGESTION_LABELS.copy()


def _resolve_congestion_class(
    raw_class: Any,
    labels: dict[int, str],
) -> tuple[str, int]:
    """Resolve both the congestion label and its numeric class ID."""

    if isinstance(raw_class, (str, np.str_)):
        category = str(raw_class).strip()

        reverse_labels = {
            str(label).strip(): int(class_id)
            for class_id, label in labels.items()
        }

        if category not in reverse_labels:
            raise ValueError(
                f"Unknown congestion class returned by model: {category}"
            )

        return category, reverse_labels[category]

    class_id = int(raw_class)

    if class_id not in labels:
        raise ValueError(
            f"Unknown congestion class ID returned by model: {class_id}"
        )

    return labels[class_id], class_id


def predict_congestion(
    horizon: int,
    snapshot: pd.DataFrame | None = None,
) -> dict:
    """
    Predict congestion per road.

    The selected 45-feature corridor CatBoost is used at 30 minutes.
    Saved standard congestion pipelines are used at 60, 90 and 120 minutes.
    """
    _check_horizon(horizon)

    records = (
        get_latest_snapshot()
        if snapshot is None
        else snapshot.copy()
    )

    if records.empty:
        raise ValueError("No road observations are available.")

    if horizon == 30:
        model = load_corridor_congestion_model()

        corridor_features = [
            "cor_vcr",
            "cor_vcr_lag1",
            "cor_speed",
            "cor_speed_lag1",
            "own_vcr_minus_cor",
        ]

        if not all(
            column in records.columns
            for column in corridor_features
        ):
            records = get_corridor_features(records)

        X = _prepare_corridor_input(model, records)

        predictions = np.asarray(model.predict(X)).reshape(-1)
        probabilities = np.asarray(model.predict_proba(X))
        labels = CORRIDOR_CONGESTION_LABELS
        model_name = CORRIDOR_CONGESTION_MODEL_PATH.name

    else:
        path = (
            STANDARD_MODEL_DIRS[horizon]
            / f"best_congestion_{horizon}min.joblib"
        )
        model = load_joblib_model(str(path))
        X = _prepare_pipeline_input(model, records)

        predictions = np.asarray(model.predict(X)).reshape(-1)

        probabilities = (
            np.asarray(model.predict_proba(X))
            if hasattr(model, "predict_proba")
            else None
        )

        labels = _load_standard_congestion_labels(horizon)
        model_name = path.name

    _validate_prediction_count(
        predictions, len(records), model_name
    )

    if probabilities is not None:
        if probabilities.ndim != 2:
            raise ValueError(
                f"{model_name} returned an invalid probability array."
            )

        if probabilities.shape[0] != len(records):
            raise ValueError(
                f"{model_name} returned probabilities for "
                f"{probabilities.shape[0]} records, "
                f"expected {len(records)}."
            )

    results = []

    for index, (_, row) in enumerate(records.iterrows()):
        category, class_id = _resolve_congestion_class(
            predictions[index],
            labels,
        )

        result = _base_prediction_record(
            row,
            horizon,
            model_name,
        )

        result["target"] = "congestion"
        result["predicted_class"] = category
        result["predicted_class_id"] = class_id

        if probabilities is not None:
            result["class_score"] = float(
                np.max(probabilities[index])
            )
            result["score_type"] = "maximum_class_probability"
            result["calibrated"] = False

        results.append(result)

    return {
        "target": "congestion",
        "horizon_minutes": horizon,
        "model": model_name,
        "prediction_count": len(results),
        "predictions": results,
    }


def predict_accident_risk(
    horizon: int,
    snapshot: pd.DataFrame | None = None,
) -> dict:
    """Generate accident-risk scores per observed road and horizon."""
    _check_horizon(horizon)

    records = (
        get_latest_snapshot()
        if snapshot is None
        else snapshot.copy()
    )

    if records.empty:
        raise ValueError("No road observations are available.")

    model_path = ACCIDENT_MODEL_PATHS[horizon]
    package = load_joblib_model(str(model_path))

    if not isinstance(package, dict) or "pipeline" not in package:
        raise ValueError(
            f"Unexpected accident-model package format: {model_path.name}"
        )

    pipeline = package["pipeline"]
    X = _prepare_accident_input(package, records)

    probabilities = np.asarray(pipeline.predict_proba(X))

    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError(
            "Accident model did not return binary probabilities."
        )

    if probabilities.shape[0] != len(records):
        raise ValueError(
            "Accident model returned an unexpected number of predictions."
        )

    classes = list(pipeline.classes_)

    if 1 not in classes:
        raise ValueError(
            "Accident model does not expose the expected positive class 1."
        )

    positive_class_index = classes.index(1)
    risk_scores = probabilities[:, positive_class_index]

    results = []

    for (_, row), score in zip(records.iterrows(), risk_scores):
        result = _base_prediction_record(
            row,
            horizon,
            model_path.name,
        )

        result["target"] = "accident_risk"
        result["risk_score"] = float(score)
        result["score_type"] = package.get(
            "score_type",
            "positive_class_probability",
        )
        result["calibrated"] = False
        result["status"] = "experimental"

        results.append(result)

    return {
        "target": "accident_risk",
        "horizon_minutes": horizon,
        "model": model_path.name,
        "prediction_count": len(results),
        "predictions": results,
        "warning": (
            "Experimental risk scores. The PRD ROC-AUC target "
            "of 0.75 was not achieved."
        ),
    }
