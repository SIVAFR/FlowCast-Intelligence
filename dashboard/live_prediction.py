
"""
FlowCast - Traffic Intelligence
View 1 — Live Prediction (Historical Replay Inference via FastAPI Backend)

PRD Compliance Rules:
- Uses actual project datasets and frozen saved model artifacts through FastAPI.
- All inference is handled by the central backend.
- Includes all 5 PRD targets.
- Clearly labels Accident risk as an uncalibrated ranking score.
- Shows explicit diagnostic messages when backend inference fails.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from data_access import (
    CONGESTION_COLORS,
    PROJECT_ROOT,
    _THIS_DIR,
)


BACKEND_API_URL = "http://127.0.0.1:8000"


def _locate_inference_input_df(
    horizon_minutes: int, corridor_df: Optional[pd.DataFrame] = None
) -> Tuple[Optional[pd.DataFrame], str, List[str]]:
    """
    Loads the latest model-ready feature rows per road_id for the chosen horizon.
    Checks data/model_ready/{horizon}min/test.csv, validation.csv, and falls back
    to corridor_df ONLY if model-ready CSVs are absent.
    """
    checked: List[str] = []

    for split_name in ("test.csv", "validation.csv"):
        for base in (PROJECT_ROOT, _THIS_DIR):
            candidate = (
                base
                / "data"
                / "model_ready"
                / f"{horizon_minutes}min"
                / split_name
            )
            checked.append(str(candidate))

            if candidate.exists() and candidate.is_file():
                raw = pd.read_csv(candidate, low_memory=False)
                raw = raw.loc[:, ~raw.columns.duplicated()].copy()

                if (
                    "timestamp" not in raw.columns
                    and {"date", "time"} <= set(raw.columns)
                ):
                    raw["timestamp"] = (
                        raw["date"].astype(str)
                        + " "
                        + raw["time"].astype(str)
                    )

                raw["_ts"] = pd.to_datetime(
                    raw["timestamp"], errors="coerce"
                )

                return raw, str(candidate), checked

    if corridor_df is not None and not corridor_df.empty:
        df_copy = corridor_df.copy()
        df_copy["_ts"] = pd.to_datetime(
            df_copy["timestamp"], errors="coerce"
        )
        return df_copy, "active_corridor_dataset", checked

    return None, "", checked


def _post_backend_predictions(
    endpoint: str,
    input_df: pd.DataFrame,
    road_ids: Optional[List[str]] = None,
    horizon_minutes: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Send the selected historical snapshot to the central FastAPI service."""

    work = input_df.copy()

    if road_ids:
        work = work[
            work["road_id"].astype(str).isin(
                [str(value) for value in road_ids]
            )
        ].copy()

    if work.empty:
        return None, "No matching rows found for the selected road segments."

    # Safely serialize pandas timestamps and missing values.
    records = json.loads(
        work.to_json(
            orient="records",
            date_format="iso",
        )
    )

    payload: Dict[str, Any] = {
        "records": records,
    }

    if horizon_minutes is not None:
        payload["horizon"] = horizon_minutes

    try:
        response = requests.post(
            f"{BACKEND_API_URL}{endpoint}",
            json=payload,
            timeout=120,
        )

        response.raise_for_status()
        result = response.json()

    except requests.RequestException as exc:
        return None, (
            f"Backend inference request failed: {exc}. "
            "Check that FastAPI is running at "
            f"{BACKEND_API_URL}."
        )

    except ValueError as exc:
        return None, (
            f"Backend returned an invalid JSON response: {exc}"
        )

    if (
        not isinstance(result, dict)
        or not isinstance(result.get("predictions"), list)
    ):
        return None, (
            "Backend response is missing the predictions list."
        )

    return result, None




def _attach_regression_prediction_intervals(
    predictions: pd.DataFrame,
    target: str,
    horizon_minutes: int,
) -> tuple[pd.DataFrame, Optional[str]]:
    """Attach validation-residual prediction intervals to regression outputs."""

    calibration_file = (
        PROJECT_ROOT
        / "outputs"
        / "uncertainty_calibration_01"
        / "calibration_summary.csv"
    )

    try:
        calibration = pd.read_csv(calibration_file)

        match = calibration[
            (calibration["target"].astype(str) == target)
            & (
                pd.to_numeric(
                    calibration["horizon_minutes"],
                    errors="coerce",
                ) == int(horizon_minutes)
            )
        ]

        if match.empty:
            return predictions, "No matching calibration row was found."

        q90 = float(match.iloc[0]["q90"])
        q95 = float(match.iloc[0]["q95"])

        if not (np.isfinite(q90) and np.isfinite(q95)):
            return predictions, "Calibration values are not finite."

        if q90 < 0 or q95 < 0:
            return predictions, "Calibration values cannot be negative."

        out = predictions.copy()
        point = pd.to_numeric(
            out["predicted_value"],
            errors="coerce",
        )

        out["prediction_lower_90"] = (point - q90).clip(lower=0)
        out["prediction_upper_90"] = point + q90
        out["prediction_lower_95"] = (point - q95).clip(lower=0)
        out["prediction_upper_95"] = point + q95

        return out, None

    except Exception as exc:
        return predictions, f"Could not load calibration intervals: {exc}"

def run_saved_regression_inference(
    target_key: str,
    horizon_minutes: int,
    input_df: pd.DataFrame,
    road_ids: Optional[List[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str], str]:
    """Run regression inference through the central FastAPI backend."""

    target_map = {
        "Traffic volume": "traffic_volume",
        "Average speed": "avg_speed",
        "Travel time": "travel_time",
    }

    if target_key not in target_map:
        return (
            None,
            f"Unsupported regression target: {target_key}",
            "",
        )

    target = target_map[target_key]
    endpoint = f"/api/predict/regression/{target}"

    result, error = _post_backend_predictions(
        endpoint,
        input_df,
        road_ids,
        horizon_minutes,
    )

    if error:
        return None, error, endpoint

    predictions = result["predictions"]

    if not predictions:
        return (
            None,
            "Backend returned no regression predictions.",
            endpoint,
        )

    out = pd.DataFrame(predictions)

    out = out.rename(
        columns={
            "model": "model_artifact",
        }
    )

    out["target"] = target_key

    required = {
        "road_id",
        "road_name",
        "observed_timestamp",
        "forecast_timestamp",
        "predicted_value",
        "model_artifact",
    }

    missing = sorted(required - set(out.columns))

    if missing:
        return (
            None,
            "Backend regression response is missing fields: "
            + ", ".join(missing),
            endpoint,
        )

    out, interval_error = _attach_regression_prediction_intervals(
        out,
        target,
        horizon_minutes,
    )

    if interval_error:
        st.warning(
            "Prediction intervals unavailable: " + interval_error
            + " Showing point forecasts only."
        )

    return (
        out,
        None,
        str(out["model_artifact"].iloc[0]),
    )


def add_corridor_congestion_features(
    history_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reproduces the five corridor features used by the improved
    30-minute congestion model.

    Corridor means exclude the current road.
    Lag features use the corridor-wide mean from 30 minutes earlier.
    """

    df = history_df.copy()

    required = {
        "timestamp",
        "volume_capacity_ratio",
        "avg_speed",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Missing columns required for corridor features: "
            + ", ".join(sorted(missing))
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    df = df.sort_values("timestamp").copy()

    def other_road_mean(column: str) -> pd.Series:
        grouped = df.groupby("timestamp")[column]

        total = grouped.transform("sum")
        count = grouped.transform("count")
        own = df[column]

        other_count = count - own.notna().astype(int)

        return (
            (total - own.fillna(0))
            / other_count.where(other_count > 0)
        )

    def lagged_corridor_mean(column: str) -> pd.Series:
        corridor_mean = (
            df.groupby("timestamp")[column].mean()
        )

        if corridor_mean.empty:
            return pd.Series(
                np.nan,
                index=df.index,
            )

        full_range = pd.date_range(
            start=corridor_mean.index.min(),
            end=corridor_mean.index.max(),
            freq="30min",
        )

        corridor_mean = (
            corridor_mean
            .reindex(full_range)
            .shift(1)
        )

        return df["timestamp"].map(corridor_mean)

    df["cor_vcr"] = other_road_mean(
        "volume_capacity_ratio"
    )

    df["cor_vcr_lag1"] = lagged_corridor_mean(
        "volume_capacity_ratio"
    )

    df["cor_speed"] = other_road_mean(
        "avg_speed"
    )

    df["cor_speed_lag1"] = lagged_corridor_mean(
        "avg_speed"
    )

    df["own_vcr_minus_cor"] = (
        df["volume_capacity_ratio"] - df["cor_vcr"]
    )

    return df


def run_saved_congestion_inference(
    horizon_minutes: int,
    input_df: pd.DataFrame,
    road_ids: Optional[List[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str], str]:
    """Run congestion inference through the central FastAPI backend."""

    endpoint = "/api/predict/congestion"

    result, error = _post_backend_predictions(
        endpoint,
        input_df,
        road_ids,
        horizon_minutes,
    )

    if error:
        return None, error, endpoint

    predictions = result["predictions"]

    if not predictions:
        return (
            None,
            "Backend returned no congestion predictions.",
            endpoint,
        )

    out = pd.DataFrame(predictions)

    out = out.rename(
        columns={
            "model": "model_artifact",
            "class_score": "uncalibrated_class_score",
            "predicted_class": "predicted_congestion",
        }
    )

    required = {
        "road_id",
        "road_name",
        "observed_timestamp",
        "forecast_timestamp",
        "predicted_congestion",
        "uncalibrated_class_score",
        "model_artifact",
    }

    missing = sorted(required - set(out.columns))

    if missing:
        return (
            None,
            "Backend congestion response is missing fields: "
            + ", ".join(missing),
            endpoint,
        )

    return (
        out,
        None,
        str(out["model_artifact"].iloc[0]),
    )


def run_saved_accident_risk_inference(
    horizon_minutes: int,
    input_df: pd.DataFrame,
    road_ids: Optional[List[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str], str]:
    """Run the supported 30-minute accident-risk inference through FastAPI."""

    endpoint = "/api/predict/accident-risk"

    if horizon_minutes != 30:
        return (
            None,
            "The backend currently supports the final accident-risk "
            "model at 30 minutes only.",
            endpoint,
        )

    result, error = _post_backend_predictions(
        endpoint,
        input_df,
        road_ids,
    )

def run_saved_accident_risk_inference(
    horizon_minutes: int,
    input_df: pd.DataFrame,
    road_ids: Optional[List[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str], str]:
    """Run accident-risk inference through the central FastAPI backend."""

    endpoint = "/api/predict/accident-risk"

    result, error = _post_backend_predictions(
        endpoint,
        input_df,
        road_ids,
        horizon_minutes,
    )

    if error:
        return None, error, endpoint

    predictions = result["predictions"]

    if not predictions:
        return (
            None,
            "Backend returned no accident-risk predictions.",
            endpoint,
        )

    out = pd.DataFrame(predictions)

    out = out.rename(
        columns={
            "model": "model_artifact",
            "risk_score": "uncalibrated_risk_score",
        }
    )

    required = {
        "road_id",
        "road_name",
        "observed_timestamp",
        "forecast_timestamp",
        "uncalibrated_risk_score",
        "model_artifact",
    }

    missing = sorted(required - set(out.columns))

    if missing:
        return (
            None,
            "Backend accident-risk response is missing fields: "
            + ", ".join(missing),
            endpoint,
        )

    return (
        out,
        None,
        str(out["model_artifact"].iloc[0]),
    )

def _render_scrollable_bar_chart(
    df: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    color: str,
    chart_key: str,
    color_col: Optional[str] = None,
    y_range: Optional[List[float]] = None,
) -> None:
    kwargs: Dict[str, Any] = {
        "x": "road_id",
        "y": y_col,
        "hover_name": (
            "road_name"
            if "road_name" in df.columns
            else "road_id"
        ),
        "title": title,
    }

    if color_col and color_col in df.columns:
        kwargs["color"] = color_col
        kwargs["color_discrete_map"] = CONGESTION_COLORS
    else:
        kwargs["color_discrete_sequence"] = [color]

    fig = px.bar(df, **kwargs)

    fig.update_layout(
        paper_bgcolor="#0E141F",
        plot_bgcolor="#0E141F",
        font=dict(
            color="#DCE4EE",
            size=11,
        ),
        width=max(
            680,
            min(1200, len(df) * 46),
        ),
        height=280,
        margin=dict(
            l=48,
            r=20,
            t=42,
            b=58,
        ),
        xaxis=dict(
            title="",
            tickangle=-35,
            showgrid=False,
            fixedrange=True,
        ),
        yaxis=dict(
            title=y_label,
            gridcolor="#1B2433",
            fixedrange=True,
            range=y_range,
        ),
        bargap=0.28,
    )

    fig.update_traces(
        marker_line_width=0
    )

    st.plotly_chart(
        fig,
        use_container_width=False,
        config={
            "displayModeBar": False,
        },
        key=chart_key,
    )


def render_live_prediction(
    corridor_df: Optional[pd.DataFrame] = None,
) -> None:
    st.markdown(
        '<div class="page-heading">Prediction Explorer</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="page-description">Historical replay inference using frozen FlowCast models. Forecasts are derived from recorded batch data, not live road telemetry or traffic-signal control.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 1.3, 1.7])

    with c1:
        horizon_options = [
            "30 minutes",
            "60 minutes",
            "90 minutes",
            "120 minutes",
        ]

        selected_horizon_str = st.selectbox(
            "Forecast horizon",
            horizon_options,
            index=0,
            key="pred_horizon_select",
        )

        horizon_minutes = int(
            selected_horizon_str.split()[0]
        )

    raw_input_df, source_label, checked_paths = (
        _locate_inference_input_df(
            horizon_minutes,
            corridor_df,
        )
    )

    if raw_input_df is None or raw_input_df.empty:
        st.error(
            f"No model-ready input split found for the "
            f"{horizon_minutes}-minute horizon. Checked:\n- "
            + "\n- ".join(checked_paths)
        )
        return

    # Use one shared observation timestamp across all road segments.
    valid_input = (
        raw_input_df.dropna(
            subset=["_ts", "road_id"]
        )
        .sort_values(["_ts", "road_id"])
        .copy()
    )

    if valid_input.empty:
        st.error(
            "No valid timestamped road records are available for inference."
        )
        return

    # Prepare corridor features using the full historical input.
    # These features are passed directly to FastAPI.
    try:
        valid_input = add_corridor_congestion_features(
            valid_input
        )
    except Exception as exc:
        st.error(
            f"Could not prepare congestion features: {exc}"
        )
        return

    all_road_ids = (
        valid_input["road_id"].dropna().unique()
    )

    total_roads = len(all_road_ids)

    roads_per_timestamp = (
        valid_input.groupby("_ts")["road_id"]
        .nunique()
    )

    common_timestamps = roads_per_timestamp[
        roads_per_timestamp == total_roads
    ].index

    if len(common_timestamps) > 0:
        # Select the latest timestamp containing every road segment.
        selected_timestamp = common_timestamps.max()

        latest_per_road = (
            valid_input[
                valid_input["_ts"] == selected_timestamp
            ]
            .sort_values(["road_id"])
            .drop_duplicates(
                subset=["road_id"],
                keep="last",
            )
            .reset_index(drop=True)
        )

    else:
        # If no complete shared snapshot exists, retain the latest
        # actual row per road without combining values across records.
        latest_per_road = (
            valid_input.sort_values(
                ["road_id", "_ts"]
            )
            .drop_duplicates(
                subset=["road_id"],
                keep="last",
            )
            .sort_values("road_id")
            .reset_index(drop=True)
        )

    all_roads = (
        latest_per_road["road_id"]
        .astype(str)
        .tolist()
    )

    with c2:
        selected_roads = st.multiselect(
            "Road segments (empty = all segments)",
            options=all_roads,
            default=all_roads,
            key="pred_road_multiselect",
        )

    target_roads = (
        selected_roads
        if selected_roads
        else all_roads
    )

    with c3:
        available_targets = [
            "Traffic volume",
            "Average speed",
            "Travel time",
            "Congestion level",
            "Accident risk",
        ]

        selected_targets = st.multiselect(
            "Prediction targets",
            available_targets,
            default=available_targets,
            key="pred_targets_multiselect",
        )

    st.caption(
        f"Inference input source: `{source_label}` "
        f"| Segments selected: {len(target_roads)}"
    )

    if not selected_targets:
        st.info(
            "Select at least one prediction target above "
            "to run saved-model inference."
        )
        return

    run_inference = st.button(
        "Run saved-model inference",
        type="primary",
        key="run_live_pred_btn",
    )

    st.divider()

    if not run_inference:
        st.info(
            "Select your options, then run inference."
        )
        return

    combined_downloads: List[pd.DataFrame] = []

    for target in selected_targets:

        if target in (
            "Traffic volume",
            "Average speed",
            "Travel time",
        ):
            res_df, err, model_ref = (
                run_saved_regression_inference(
                    target,
                    horizon_minutes,
                    latest_per_road,
                    target_roads,
                )
            )

            st.subheader(
                f"{target} — {horizon_minutes}-minute Forecast"
            )

            if err:
                st.error(err)
                continue

            assert res_df is not None

            st.markdown(
                f"**Model:** `{res_df['model_artifact'].iloc[0]}` "
                f"&nbsp;|&nbsp; "
                f"**Observed timestamp:** "
                f"`{res_df['observed_timestamp'].iloc[0]}` "
                f"&nbsp;|&nbsp; "
                f"**Forecast timestamp:** "
                f"`{res_df['forecast_timestamp'].iloc[0]}`"
            )

            st.dataframe(
                res_df,
                use_container_width=True,
                height=230,
            )

            color_hex = {
                "Traffic volume": "#38BDF8",
                "Average speed": "#00C896",
                "Travel time": "#C084FC",
            }[target]

            unit_lbl = {
                "Traffic volume": "veh/hr",
                "Average speed": "km/h",
                "Travel time": "minutes",
            }[target]

            _render_scrollable_bar_chart(
                res_df,
                y_col="predicted_value",
                y_label=unit_lbl,
                title=(
                    f"Predicted {target} ({horizon_minutes}m) "
                    "— scroll horizontally for all segments"
                ),
                color=color_hex,
                chart_key=(
                    f"plotly_{target.lower().replace(' ', '_')}"
                    f"_{horizon_minutes}"
                ),
            )

            combined_downloads.append(res_df)

        elif target == "Congestion level":
            res_df, err, model_ref = (
                run_saved_congestion_inference(
                    horizon_minutes,
                    latest_per_road,
                    target_roads,
                )
            )

            st.subheader(
                f"Congestion Level — "
                f"{horizon_minutes}-minute Forecast"
            )

            if err:
                st.error(err)
                continue

            assert res_df is not None

            st.warning(
                "Forecasts are estimates based on historical traffic patterns."
            )

            st.markdown(
                f"**Model:** `{res_df['model_artifact'].iloc[0]}` "
                f"&nbsp;|&nbsp; "
                f"**Observed timestamp:** "
                f"`{res_df['observed_timestamp'].iloc[0]}` "
                f"&nbsp;|&nbsp; "
                f"**Forecast timestamp:** "
                f"`{res_df['forecast_timestamp'].iloc[0]}`"
            )

            st.dataframe(
                res_df,
                use_container_width=True,
                height=230,
            )

            _render_scrollable_bar_chart(
                res_df,
                y_col="uncalibrated_class_score",
                y_label="uncalibrated score",
                title=(
                    f"Congestion Classification Scores "
                    f"({horizon_minutes}m)"
                ),
                color="#F5C542",
                chart_key=f"plotly_cong_{horizon_minutes}",
                color_col="predicted_congestion",
                y_range=[0, 1.05],
            )

            combined_downloads.append(res_df)

        elif target == "Accident risk":
            res_df, err, model_ref = (
                run_saved_accident_risk_inference(
                    horizon_minutes,
                    latest_per_road,
                    target_roads,
                )
            )

            st.subheader(
                f"Accident Risk (Experimental) — "
                f"{horizon_minutes}-minute Window"
            )

            if err:
                st.error(err)
                continue

            assert res_df is not None

            st.warning(
                "Experimental estimates — not intended for real-time alerts."
            )

            st.markdown(
                f"**Model:** `{res_df['model_artifact'].iloc[0]}` "
                f"&nbsp;|&nbsp; "
                f"**Observed timestamp:** "
                f"`{res_df['observed_timestamp'].iloc[0]}` "
                f"&nbsp;|&nbsp; "
                f"**Forecast timestamp:** "
                f"`{res_df['forecast_timestamp'].iloc[0]}`"
            )

            st.dataframe(
                res_df,
                use_container_width=True,
                height=230,
            )

            _render_scrollable_bar_chart(
                res_df,
                y_col="uncalibrated_risk_score",
                y_label="uncalibrated risk score",
                title=(
                    "Uncalibrated Accident-Risk Ranking Score "
                    f"({horizon_minutes}m)"
                ),
                color="#F04452",
                chart_key=f"plotly_acc_risk_{horizon_minutes}",
                y_range=[
                    0,
                    max(
                        0.25,
                        float(
                            res_df[
                                "uncalibrated_risk_score"
                            ].max()
                        ) * 1.15,
                    ),
                ],
            )

            combined_downloads.append(res_df)

    if combined_downloads:
        merged_csv = (
            pd.concat(
                combined_downloads,
                ignore_index=True,
            )
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            label="Download model predictions CSV",
            data=merged_csv,
            file_name=(
                f"flowcast_predictions_{horizon_minutes}min.csv"
            ),
            mime="text/csv",
            key=f"dl_pred_{horizon_minutes}",
        )

    st.divider()

    st.caption(
        "Traceability: every prediction above is returned by the "
        "central FastAPI backend using the frozen FlowCast model "
        "artifacts and the model-ready historical input split shown."
    )
