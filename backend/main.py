
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from backend.service import (
    get_dataset_metadata,
    get_latest_snapshot,
    get_road_history,
    load_dataset,
    serialize_roads,
)

from backend.model_service import (
    predict_regression,
    predict_congestion,
    predict_accident_risk,
)

app = FastAPI(
    title="FlowCast API",
    description="Historical traffic analytics and ML forecasting API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "project": "FlowCast",
        "status": "running",
        "mode": "historical",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    try:
        df = load_dataset()
        return {
            "status": "healthy",
            "dataset_loaded": True,
            "records": len(df),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset health check failed: {exc}",
        )


@app.get("/api/overview")
def overview():
    try:
        return get_dataset_metadata()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/roads")
def roads():
    try:
        snapshot = get_latest_snapshot()
        return {
            "timestamp": snapshot["timestamp"].max().isoformat(),
            "count": len(snapshot),
            "roads": serialize_roads(snapshot),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/roads/{road_id}/history")
def road_history(
    road_id: str,
    limit: int = Query(default=500, ge=1, le=5000),
):
    try:
        history = get_road_history(road_id, limit)

        if history.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No historical records found for road {road_id}",
            )

        return {
            "road_id": road_id,
            "count": len(history),
            "history": serialize_roads(history),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/roads/{road_id}")
def road_detail(road_id: str):
    try:
        df = load_dataset()
        road = df.loc[df["road_id"].astype(str) == road_id]

        if road.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Road {road_id} was not found",
            )

        latest = road["timestamp"].max()
        record = road.loc[road["timestamp"] == latest]

        return serialize_roads(record)[0]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------
# MACHINE LEARNING INFERENCE - LATEST DATASET SNAPSHOT
# ---------------------------------------------------------

@app.get("/api/predict/regression/{target}")
def regression_prediction(
    target: str,
    horizon: int = Query(default=30, ge=30, le=120),
):
    try:
        if horizon not in (30, 60, 90, 120):
            raise HTTPException(
                status_code=400,
                detail="Supported horizons: 30, 60, 90, 120 minutes",
            )

        if target not in ("traffic_volume", "avg_speed", "travel_time"):
            raise HTTPException(
                status_code=400,
                detail="Supported targets: traffic_volume, avg_speed, travel_time",
            )

        return predict_regression(target=target, horizon=horizon)

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Regression prediction failed: {exc}",
        )


@app.get("/api/predict/congestion")
def congestion_prediction(
    horizon: int = Query(default=30, ge=30, le=120),
):
    try:
        if horizon not in (30, 60, 90, 120):
            raise HTTPException(
                status_code=400,
                detail="Supported horizons: 30, 60, 90, 120 minutes",
            )

        return predict_congestion(horizon=horizon)

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Congestion prediction failed: {exc}",
        )


@app.get("/api/predict/accident-risk")
def accident_risk_prediction(
    horizon: int = Query(default=30, ge=30, le=120),
):
    try:
        if horizon not in (30, 60, 90, 120):
            raise HTTPException(
                status_code=400,
                detail="Supported horizons: 30, 60, 90, 120 minutes",
            )

        return predict_accident_risk(horizon=horizon)

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Accident-risk prediction failed: {exc}",
        )


# ---------------------------------------------------------
# MACHINE LEARNING INFERENCE - SUPPLIED HISTORICAL RECORDS
# ---------------------------------------------------------

def _records_from_payload(payload: dict) -> pd.DataFrame:
    records = payload.get("records")

    if not isinstance(records, list) or not records:
        raise HTTPException(
            status_code=400,
            detail="Records must be a non-empty list.",
        )

    if not all(isinstance(record, dict) for record in records):
        raise HTTPException(
            status_code=400,
            detail="Every record must be a JSON object.",
        )

    return pd.DataFrame(records)


@app.post("/api/predict/regression/{target}")
def regression_prediction_from_records(
    target: str,
    payload: dict = Body(...),
):
    try:
        if target not in ("traffic_volume", "avg_speed", "travel_time"):
            raise HTTPException(
                status_code=400,
                detail="Supported targets: traffic_volume, avg_speed, travel_time",
            )

        horizon = payload.get("horizon")

        if horizon not in (30, 60, 90, 120):
            raise HTTPException(
                status_code=400,
                detail="Supported horizons: 30, 60, 90, 120 minutes",
            )

        records = _records_from_payload(payload)

        return predict_regression(
            target=target,
            horizon=horizon,
            snapshot=records,
        )

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Regression prediction failed: {exc}",
        )


@app.post("/api/predict/congestion")
def congestion_prediction_from_records(
    payload: dict = Body(...),
):
    try:
        horizon = payload.get("horizon")

        if horizon not in (30, 60, 90, 120):
            raise HTTPException(
                status_code=400,
                detail="Supported horizons: 30, 60, 90, 120 minutes",
            )

        records = _records_from_payload(payload)

        return predict_congestion(
            horizon=horizon,
            snapshot=records,
        )

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Congestion prediction failed: {exc}",
        )


@app.post("/api/predict/accident-risk")
def accident_risk_prediction_from_records(
    payload: dict = Body(...),
):
    try:
        horizon = payload.get("horizon")

        if horizon not in (30, 60, 90, 120):
            raise HTTPException(
                status_code=400,
                detail="Supported horizons: 30, 60, 90, 120 minutes",
            )

        records = _records_from_payload(payload)

        return predict_accident_risk(
            horizon=horizon,
            snapshot=records,
        )

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Accident-risk prediction failed: {exc}",
        )
