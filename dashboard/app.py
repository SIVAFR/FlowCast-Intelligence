import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_access as _data_access_mod
import live_prediction as _live_prediction_mod

importlib.reload(_data_access_mod)
importlib.reload(_live_prediction_mod)

from data_access import (
    CONGESTION_CLASSES,
    CONGESTION_COLORS,
    PROJECT_ROOT,
    discover_evaluation_reports,
    extract_real_feature_importance,
    get_congestion_color,
    get_latest_snapshot,
    list_saved_models,
    load_actual_dataset,
    resolve_project_path,
    validate_and_quarantine_upload,
)
from live_prediction import (
    _locate_inference_input_df,
    render_live_prediction,
    run_saved_regression_inference,
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FlowCast | Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================
# DESIGN SYSTEM & HEADER CLIPPING FIX
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #090D14;
        color: #F8FAFC;
    }

    header[data-testid="stHeader"] {
        background: rgba(9, 13, 20, 0.88);
        backdrop-filter: blur(8px);
    }

    [data-testid="stSidebar"] {
        background-color: #0D121B;
        border-right: 1px solid #202938;
    }

    .block-container {
        padding-top: 3.75rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100%;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 3.75rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }

    [data-testid="stPlotlyChart"] {
        overflow-x: auto !important;
        overflow-y: hidden !important;
    }

    .brand-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.6px;
        line-height: 1.2;
    }

    .brand-subtitle {
        color: #8995A7;
        font-size: 0.78rem;
        margin-top: 2px;
    }

    .sidebar-section-label {
        color: #8995A7;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }

    .sidebar-meta-item {
        color: #9BA7B8;
        font-size: 0.80rem;
        line-height: 1.65;
        word-break: break-word;
    }

    .page-heading {
        font-size: 1.7rem;
        font-weight: 750;
        color: #F8FAFC;
        line-height: 1.25;
        margin-top: 0.15rem;
        margin-bottom: 0.2rem;
    }

    .page-description {
        color: #8B98AA;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
    }

    .metric-card {
        background: #101722;
        border: 1px solid #202B3A;
        border-radius: 10px;
        padding: 16px;
        min-height: 105px;
    }

    .metric-label {
        color: #8E9BAC;
        font-size: 0.76rem;
        font-weight: 600;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .metric-value {
        color: #F8FAFC;
        font-size: 1.55rem;
        font-weight: 750;
        line-height: 1.2;
        font-family: monospace;
    }

    .metric-caption {
        color: #8491A3;
        font-size: 0.72rem;
        margin-top: 7px;
    }

    .panel-heading {
        color: #F1F5F9;
        font-size: 1.05rem;
        font-weight: 700;
    }

    .panel-subtitle {
        color: #8995A7;
        font-size: 0.78rem;
        margin-bottom: 8px;
    }

    .hotspot-card {
        background: #0B1019;
        border: 1px solid #202B3A;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
    }

    .hotspot-title-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        margin-bottom: 6px;
    }

    .hotspot-name {
        font-weight: 600;
        font-size: 0.88rem;
        color: #F8FAFC;
    }

    .status-badge {
        color: #FFFFFF;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 10px;
        font-weight: 750;
        letter-spacing: 0.5px;
        white-space: nowrap;
    }

    .hotspot-detail-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #8E9BAC;
        font-family: monospace;
        padding-top: 6px;
        border-top: 1px solid #141C2A;
    }

    hr {
        border-color: #202B3A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================================
# LOAD ACTUAL PROJECT DATASET (OR VALIDATED SESSION UPLOAD)
# ==================================================

df = st.session_state.get("validated_upload_df")
data_error = None
data_meta = {"source": "validated_session_upload"}

if df is None:
    df, data_error, data_meta = load_actual_dataset()

# ==================================================
# SIDEBAR NAVIGATION (Reached within 1 click)
# ==================================================

with st.sidebar:
    st.markdown(
        '<div class="brand-title">▥ FlowCast</div>'
        '<div class="brand-subtitle">Predict. Optimise. Understand.</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Live Prediction",
            "Historical Trends",
            "Congestion Heatmap",
            "Road Comparison",
            "Model Performance",
            "Feature Importance",
            "Forecast Visualisation",
            "Prediction Confidence",
            "Weather vs Traffic",
            "Data, Training & Reports",
        ],
        index=0,
    )

    st.divider()

    if df is not None and not df.empty:
        ts_min = pd.to_datetime(df["timestamp"]).min()
        ts_max = pd.to_datetime(df["timestamp"]).max()
        st.markdown(
            f'<div class="sidebar-section-label">DATASET STATUS</div>'
            f'<div class="sidebar-meta-item">Batch historical data</div>'
            f'<div class="sidebar-meta-item">{df["road_id"].nunique()} road segments</div>'
            f'<div class="sidebar-meta-item">{len(df):,} records loaded</div>'
            f'<div class="sidebar-meta-item">{ts_min.strftime("%d %b %Y")} – {ts_max.strftime("%d %b %Y")}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-section-label">DATASET STATUS</div>'
            '<div class="sidebar-meta-item" style="color:#F04452;">Source dataset missing</div>',
            unsafe_allow_html=True,
        )


def render_footer():
    st.divider()
    src = data_meta.get("source") or "Unavailable"
    st.caption(f"FlowCast Decision-Support System | Source: {src} | Historical batch analytics (not live telemetry)")


# Views that do NOT strictly require the full feature CSV can still show diagnostics/reports
PAGES_WITHOUT_REQUIRED_FEATURE_CSV = {
    "Model Performance",
    "Feature Importance",
    "Prediction Confidence",
    "Data, Training & Reports",
}

if (df is None or df.empty) and selected_page not in PAGES_WITHOUT_REQUIRED_FEATURE_CSV:
    st.markdown(f'<div class="page-heading">{selected_page}</div>', unsafe_allow_html=True)
    st.error(data_error or "Processed FlowCast dataset is unavailable.")
    st.stop()


# ==================================================
# VIEW 1 — LIVE PREDICTION
# ==================================================

if selected_page == "Live Prediction":
    render_live_prediction(df)
    st.stop()


# ==================================================
# VIEW 2 — HISTORICAL TRENDS
# ==================================================

if selected_page == "Historical Trends":
    st.markdown('<div class="page-heading">Historical Traffic Trends</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Actual recorded traffic volume and average speed patterns from the project dataset.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.2, 1, 1.3])
    with c1:
        road_options = ["All corridor segments"] + sorted(df["road_id"].astype(str).unique().tolist())
        seg_choice = st.selectbox("Road segment", road_options, index=0, key="hist_seg_select")

    with c2:
        metric_options = [m for m in ["traffic_volume", "avg_speed", "travel_time", "occupancy"] if m in df.columns]
        metric = st.selectbox("Metric", metric_options, index=0, key="hist_metric_select")

    work = df.dropna(subset=["timestamp", metric]).copy()
    if seg_choice != "All corridor segments":
        work = work[work["road_id"].astype(str) == seg_choice]

    min_d = work["timestamp"].min().date()
    max_d = work["timestamp"].max().date()
    with c3:
        date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="hist_dates")

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
        work = work[(work["timestamp"].dt.date >= start_d) & (work["timestamp"].dt.date <= end_d)]

    if work.empty:
        st.warning("No observations found in the selected range.")
        st.stop()

    ts_series = work.groupby("timestamp", as_index=False)[metric].mean().sort_values("timestamp")
    fig_ts = px.line(
        ts_series,
        x="timestamp",
        y=metric,
        title=f"Observed {metric} over time ({seg_choice})",
        color_discrete_sequence=["#38BDF8"],
    )
    fig_ts.update_layout(
        paper_bgcolor="#090D14",
        plot_bgcolor="#090D14",
        font=dict(color="#DCE4EE", size=11),
        height=330,
        margin=dict(l=20, r=20, t=40, b=25),
        xaxis=dict(gridcolor="#161F2E"),
        yaxis=dict(gridcolor="#1B2433"),
    )
    st.plotly_chart(fig_ts, use_container_width=True, key=f"hist_ts_{seg_choice}_{metric}")

    work["Hour of day"] = work["timestamp"].dt.hour
    work["Day type"] = np.where(work["timestamp"].dt.dayofweek >= 5, "Weekend", "Weekday")
    hourly = work.groupby(["Hour of day", "Day type"], as_index=False)[metric].mean()

    fig_peak = px.line(
        hourly,
        x="Hour of day",
        y=metric,
        color="Day type",
        markers=True,
        title=f"Peak-hour diurnal pattern — {metric}",
        color_discrete_map={"Weekday": "#7CC4FA", "Weekend": "#0B6BCB"},
    )
    fig_peak.update_layout(
        paper_bgcolor="#090D14",
        plot_bgcolor="#090D14",
        font=dict(color="#DCE4EE", size=11),
        height=330,
        margin=dict(l=20, r=20, t=40, b=25),
        xaxis=dict(gridcolor="#161F2E", dtick=2),
        yaxis=dict(gridcolor="#1B2433"),
    )
    st.plotly_chart(fig_peak, use_container_width=True, key=f"hist_peak_{seg_choice}_{metric}")

    render_footer()
    st.stop()


# ==================================================
# VIEW 3 — CONGESTION HEATMAP
# ==================================================

if selected_page == "Congestion Heatmap":
    st.markdown('<div class="page-heading">Historical Congestion Heatmap</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Road segment versus time-window congestion severity using actual dataset labels (Free-flow, Moderate, Heavy, Severe).</div>',
        unsafe_allow_html=True,
    )

    sev_encode = {"Free-flow": 0, "Moderate": 1, "Heavy": 2, "Severe": 3}
    h_df = df.dropna(subset=["timestamp"]).copy()
    h_df["_sev"] = h_df["congestion_category"].map(sev_encode)
    h_df = h_df.dropna(subset=["_sev"])

    if h_df.empty:
        st.error("No valid congestion labels found in the dataset (`Free-flow`, `Moderate`, `Heavy`, `Severe`).")
        st.stop()

    view_mode = st.radio(
        "Heatmap view",
        ["Road segment × Hour of day", "Weekday × Hour of day"],
        horizontal=True,
        key="heatmap_mode_radio",
    )

    colorscale_4 = [
        [0.0, CONGESTION_COLORS["Free-flow"]],
        [0.33, CONGESTION_COLORS["Moderate"]],
        [0.66, CONGESTION_COLORS["Heavy"]],
        [1.0, CONGESTION_COLORS["Severe"]],
    ]

    if view_mode == "Road segment × Hour of day":
        h_df["Hour"] = h_df["timestamp"].dt.hour
        piv = h_df.pivot_table(index="road_id", columns="Hour", values="_sev", aggfunc="mean")
        piv = piv.reindex(columns=list(range(24)))
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=piv.values,
                x=list(piv.columns),
                y=list(piv.index),
                colorscale=colorscale_4,
                zmin=0,
                zmax=3,
                colorbar=dict(
                    title="Severity",
                    tickvals=[0, 1, 2, 3],
                    ticktext=["Free-flow", "Moderate", "Heavy", "Severe"],
                ),
                hovertemplate="Road: <b>%{y}</b><br>Hour: %{x}:00<br>Mean severity: %{z:.2f}<extra></extra>",
            )
        )
        fig_heat.update_layout(height=580, yaxis=dict(title="Road Segment", autorange="reversed"))
    else:
        weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        h_df["Weekday"] = h_df["timestamp"].dt.day_name()
        h_df["Hour"] = h_df["timestamp"].dt.hour
        piv = h_df.pivot_table(index="Weekday", columns="Hour", values="_sev", aggfunc="mean")
        piv = piv.reindex(index=weekdays, columns=list(range(24)))
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=piv.values,
                x=list(piv.columns),
                y=list(piv.index),
                colorscale=colorscale_4,
                zmin=0,
                zmax=3,
                colorbar=dict(
                    title="Severity",
                    tickvals=[0, 1, 2, 3],
                    ticktext=["Free-flow", "Moderate", "Heavy", "Severe"],
                ),
                hovertemplate="<b>%{y}</b> at %{x}:00<br>Mean severity: %{z:.2f}<extra></extra>",
            )
        )
        fig_heat.update_layout(height=420, yaxis=dict(title="Weekday", autorange="reversed"))

    fig_heat.update_layout(
        paper_bgcolor="#090D14",
        plot_bgcolor="#090D14",
        font=dict(color="#DCE4EE", size=11),
        margin=dict(l=20, r=20, t=20, b=30),
        xaxis=dict(title="Hour of day", dtick=2),
    )
    st.plotly_chart(fig_heat, use_container_width=True, key=f"heatmap_{view_mode}")
    st.caption("Severity encoding: Free-flow (0) → Moderate (1) → Heavy (2) → Severe (3). Unknown labels excluded.")

    render_footer()
    st.stop()


# ==================================================
# VIEW 4 — ROAD COMPARISON
# ==================================================

if selected_page == "Road Comparison":
    st.markdown('<div class="page-heading">Road Segment Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Side-by-side comparison of actual traffic volume, average speed, and historical reliability per road segment.</div>',
        unsafe_allow_html=True,
    )

    all_roads = sorted(df["road_id"].astype(str).unique().tolist())
    selected_roads = st.multiselect(
        "Select 2 to 3 road segments",
        options=all_roads,
        default=all_roads[:3],
        max_selections=3,
        key="cmp_roads_select",
    )

    if not selected_roads:
        st.info("Select up to 3 road segments to compare.")
        st.stop()

    sub = df[df["road_id"].astype(str).isin(selected_roads)].copy()
    agg = (
        sub.groupby("road_id", as_index=False)
        .agg(
            observations=("traffic_volume", "count"),
            mean_volume=("traffic_volume", "mean"),
            mean_speed=("avg_speed", "mean"),
            speed_std=("avg_speed", "std"),
            severe_or_heavy_pct=("congestion_category", lambda s: float(s.isin(["Heavy", "Severe"]).mean() * 100.0)),
        )
        .round(2)
    )
    if "travel_time" in sub.columns:
        tt_agg = sub.groupby("road_id", as_index=False)["travel_time"].mean().rename(columns={"travel_time": "mean_travel_time"})
        agg = agg.merge(tt_agg.round(2), on="road_id", how="left")

    st.subheader("Corridor Historical Summary & Speed Reliability")
    st.dataframe(agg, use_container_width=True, hide_index=True)

    metric_cols = [c for c in ["mean_volume", "mean_speed", "speed_std", "severe_or_heavy_pct", "mean_travel_time"] if c in agg.columns]
    cmp_metric = st.selectbox("Comparison chart metric", metric_cols, index=0, key="cmp_metric_select")

    fig_cmp = px.bar(
        agg,
        x="road_id",
        y=cmp_metric,
        text=cmp_metric,
        color="road_id",
        color_discrete_sequence=["#38BDF8", "#00C896", "#F5C542"],
    )
    fig_cmp.update_layout(
        paper_bgcolor="#090D14",
        plot_bgcolor="#090D14",
        font=dict(color="#DCE4EE", size=11),
        height=340,
        showlegend=False,
        margin=dict(l=20, r=20, t=25, b=30),
        xaxis_title="",
        yaxis=dict(title=cmp_metric, gridcolor="#1B2433"),
    )
    st.plotly_chart(fig_cmp, use_container_width=True, key=f"road_cmp_{cmp_metric}")

    render_footer()
    st.stop()


# ==================================================
# VIEW 5 — MODEL PERFORMANCE
# ==================================================

if selected_page == "Model Performance":
    st.markdown('<div class="page-heading">Model Performance & Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Loaded directly from saved FlowCast evaluation reports and model cards under outputs/ and model_cards/. No fabricated metrics.</div>',
        unsafe_allow_html=True,
    )

    reports = discover_evaluation_reports()
    json_reports = reports["json_reports"]
    csv_reports = reports["csv_reports"]
    model_cards = reports["model_cards"]

    if not json_reports and not csv_reports and not model_cards:
        st.error(
            "No saved evaluation reports or model cards found on disk. Checked directories:\n- "
            + "\n- ".join(reports["checked_dirs"])
            + "\n\nEnsure `outputs/` evaluation artifacts and `model_cards/` exist in the project root."
        )
        st.stop()

    def _filter_reports(items, keyword_list):
        return [
            it
            for it in items
            if any(kw in it["folder"].lower() or kw in it["filename"].lower() for kw in keyword_list)
        ]

    st.subheader("1. Saved Classical Regression & Sequence (GRU vs Classical) Reports")
    reg_seq_csv = _filter_reports(csv_reports, ["advanced_models", "gru", "sequence", "classical"])
    reg_seq_json = _filter_reports(json_reports, ["advanced_models", "gru", "sequence", "classical"])

    if not reg_seq_csv and not reg_seq_json:
        st.warning("No regression/sequence JSON or CSV files found under `outputs/advanced_models` or `outputs/gru_extended_search_01`.")
    else:
        for item in reg_seq_csv:
            st.markdown(f"**`{item['folder']}/{item['filename']}`**")
            if "df" in item:
                st.dataframe(item["df"], use_container_width=True, hide_index=True)
            else:
                st.error(item.get("error"))
        for item in reg_seq_json:
            with st.expander(f"JSON Report: {item['folder']}/{item['filename']}", expanded=True):
                if "data" in item:
                    st.json(item["data"])
                else:
                    st.error(item.get("error"))

    st.divider()
    st.subheader("2. Congestion Classification Evaluation (CatBoost Corridor)")
    cong_csv = _filter_reports(csv_reports, ["congestion"])
    cong_json = _filter_reports(json_reports, ["congestion"])
    if not cong_csv and not cong_json:
        st.warning("No congestion evaluation reports found under `outputs/congestion_corridor_*`.")
    else:
        for item in cong_csv:
            st.markdown(f"**`{item['folder']}/{item['filename']}`**")
            if "df" in item:
                st.dataframe(item["df"], use_container_width=True, hide_index=True)
            else:
                st.error(item.get("error"))
        for item in cong_json:
            with st.expander(f"JSON Report: {item['folder']}/{item['filename']}", expanded=True):
                if "data" in item:
                    st.json(item["data"])
                else:
                    st.error(item.get("error"))

    st.divider()
    st.subheader("3. Accident Risk Evaluation (Frozen XGBoost)")
    acc_csv = _filter_reports(csv_reports, ["accident"])
    acc_json = _filter_reports(json_reports, ["accident"])
    if not acc_csv and not acc_json:
        st.warning("No accident-risk evaluation reports found under `outputs/accident_risk_final*`.")
    else:
        for item in acc_csv:
            st.markdown(f"**`{item['folder']}/{item['filename']}`**")
            if "df" in item:
                st.dataframe(item["df"], use_container_width=True, hide_index=True)
            else:
                st.error(item.get("error"))
        for item in acc_json:
            with st.expander(f"JSON Report: {item['folder']}/{item['filename']}", expanded=True):
                if "data" in item:
                    st.json(item["data"])
                else:
                    st.error(item.get("error"))

    if model_cards:
        st.divider()
        st.subheader("4. Project Model Cards (Validation vs Held-out Test Disclosure)")
        for card in model_cards:
            with st.expander(f"model_cards/{card['filename']}", expanded=True):
                st.markdown(card["text"])

    render_footer()
    st.stop()


# ==================================================
# VIEW 6 — FEATURE IMPORTANCE
# ==================================================

if selected_page == "Feature Importance":
    st.markdown('<div class="page-heading">Feature Importance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Extracted directly from fitted saved tree models (.joblib / .cbm). Importance scores are model-based, not causal explanations.</div>',
        unsafe_allow_html=True,
    )

    saved_models = list_saved_models()
    if not saved_models:
        st.error(
            f"No saved `.joblib` or `.cbm` models discovered under `{PROJECT_ROOT / 'outputs'}` or `models/`."
        )
        st.stop()

    labels = [f"{m['family']} — {m['filename']}" for m in saved_models]
    selected_idx = st.selectbox("Saved model artifact", range(len(labels)), format_func=lambda i: labels[i], key="fi_select")
    chosen = saved_models[selected_idx]

    top_n = st.slider("Top features to display", min_value=5, max_value=30, value=20, key="fi_topn")
    imp_df, err = extract_real_feature_importance(Path(chosen["path"]), top_n=top_n)

    if err:
        st.error(err)
        st.stop()

    assert imp_df is not None
    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Ranked Feature Drivers — {chosen['filename']}",
        color_discrete_sequence=["#7CC4FA"],
    )
    fig_imp.update_layout(
        paper_bgcolor="#090D14",
        plot_bgcolor="#090D14",
        font=dict(color="#DCE4EE", size=11),
        height=max(380, len(imp_df) * 26),
        margin=dict(l=20, r=24, t=42, b=40),
        xaxis=dict(title="Model importance", gridcolor="#1B2433", rangemode="tozero", automargin=True),
        yaxis=dict(title="", automargin=True),
    )
    st.plotly_chart(fig_imp, use_container_width=True, key=f"fi_plot_{chosen['filename']}")

    render_footer()
    st.stop()


# ==================================================
# VIEW 7 — FORECAST VISUALISATION
# ==================================================

if selected_page == "Forecast Visualisation":
    st.markdown('<div class="page-heading">Forecast Visualisation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Predicted-versus-actual overlay generated directly from frozen saved models and chronological validation/test splits.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        horizon_str = st.selectbox("Forecast horizon", ["30 minutes", "60 minutes", "90 minutes", "120 minutes"], key="fv_hz")
        hz = int(horizon_str.split()[0])
    with c2:
        road_ids = sorted(df["road_id"].astype(str).unique().tolist())
        sel_road = st.selectbox("Road segment", road_ids, index=0, key="fv_road")
    with c3:
        fv_target = st.selectbox("Target", ["Traffic volume", "Average speed", "Travel time"], index=0, key="fv_target")

    obs_limit = st.slider("Historical points to plot", min_value=24, max_value=200, value=84, key="fv_obs")

    split_df, split_src, checked_splits = _locate_inference_input_df(hz, df)
    if split_df is None or split_df.empty:
        st.error("Model-ready split not found for overlay:\n- " + "\n- ".join(checked_splits))
        st.stop()

    seg_split = (
        split_df[split_df["road_id"].astype(str) == sel_road]
        .dropna(subset=["_ts"])
        .sort_values("_ts")
        .tail(obs_limit)
        .copy()
    )

    if seg_split.empty:
        st.warning(f"No rows available for `{sel_road}` in `{split_src}`.")
        st.stop()

    preds_df, pred_err, _ = run_saved_regression_inference(fv_target, hz, seg_split, [sel_road])
    if pred_err:
        st.error(pred_err)
        st.stop()

    assert preds_df is not None
    actual_col_map = {
        "Traffic volume": f"target_traffic_volume_{hz}min",
        "Average speed": f"target_avg_speed_{hz}min",
        "Travel time": f"target_travel_time_{hz}min",
    }
    actual_col = actual_col_map[fv_target]

    fig_fv = go.Figure()
    if actual_col in seg_split.columns:
        fig_fv.add_trace(
            go.Scatter(
                x=pd.to_datetime(preds_df["forecast_timestamp"]),
                y=pd.to_numeric(seg_split[actual_col], errors="coerce").values,
                mode="lines",
                name=f"Actual ({actual_col})",
                line=dict(color="#7CC4FA", width=2.2),
            )
        )
    else:
        raw_col = {"Traffic volume": "traffic_volume", "Average speed": "avg_speed", "Travel time": "travel_time"}[fv_target]
        if raw_col in seg_split.columns:
            fig_fv.add_trace(
                go.Scatter(
                    x=pd.to_datetime(preds_df["observed_timestamp"]),
                    y=pd.to_numeric(seg_split[raw_col], errors="coerce").values,
                    mode="lines",
                    name=f"Observed ({raw_col})",
                    line=dict(color="#7CC4FA", width=2.2),
                )
            )

    fig_fv.add_trace(
        go.Scatter(
            x=pd.to_datetime(preds_df["forecast_timestamp"]),
            y=preds_df["predicted_value"],
            mode="lines+markers",
            name=f"Predicted ({hz}m saved model)",
            line=dict(color="#00C896", width=2.0, dash="dash"),
            marker=dict(size=5),
        )
    )

    fig_fv.update_layout(
        paper_bgcolor="#090D14",
        plot_bgcolor="#090D14",
        font=dict(color="#DCE4EE", size=11),
        title=f"{fv_target} ({hz}m) — {sel_road} | Source: {Path(split_src).name}",
        height=400,
        margin=dict(l=20, r=20, t=42, b=30),
        xaxis=dict(title="Timestamp", gridcolor="#161F2E"),
        yaxis=dict(title=fv_target, gridcolor="#1B2433"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_fv, use_container_width=True, key=f"fv_overlay_{sel_road}_{fv_target}_{hz}")

    render_footer()
    st.stop()


# ==================================================
# VIEW 8 — PREDICTION CONFIDENCE
# ==================================================

if selected_page == "Prediction Confidence":
    st.markdown(
        '<div class="page-heading">Prediction Confidence & Calibration</div>',
        unsafe_allow_html=True,
    )

    calibration_file = (
        PROJECT_ROOT
        / "outputs"
        / "uncertainty_calibration_01"
        / "calibration_summary.csv"
    )
    test_file = (
        PROJECT_ROOT
        / "outputs"
        / "uncertainty_test_evaluation_01"
        / "test_interval_evaluation.csv"
    )

    if calibration_file.exists() and test_file.exists():
        calibration_df = pd.read_csv(calibration_file)
        evaluation_df = pd.read_csv(test_file)

        st.success(
            "Regression prediction intervals are calibrated using "
            "validation-set absolute residuals and evaluated on a "
            "separate held-out test split."
        )

        st.subheader("Held-out test coverage")

        display_df = evaluation_df.copy()
        display_df["Target"] = display_df["target"].map({
            "traffic_volume": "Traffic volume",
            "avg_speed": "Average speed",
            "travel_time": "Travel time",
        }).fillna(display_df["target"])

        display_df["90% coverage"] = (
            pd.to_numeric(display_df["coverage_90_actual"], errors="coerce")
            * 100
        ).round(2).astype(str) + "%"

        display_df["95% coverage"] = (
            pd.to_numeric(display_df["coverage_95_actual"], errors="coerce")
            * 100
        ).round(2).astype(str) + "%"

        display_df = display_df[
            ["horizon_minutes", "Target", "90% coverage", "95% coverage"]
        ].rename(columns={"horizon_minutes": "Horizon (minutes)"})

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Coverage is the percentage of held-out test observations "
            "that fell inside the corresponding prediction interval. "
            "These are empirical results, not guaranteed future coverage."
        )

        chart_df = evaluation_df.copy()
        chart_df["90% target"] = 90
        chart_df["95% target"] = 95
        chart_df["90% actual"] = (
            pd.to_numeric(chart_df["coverage_90_actual"], errors="coerce") * 100
        )
        chart_df["95% actual"] = (
            pd.to_numeric(chart_df["coverage_95_actual"], errors="coerce") * 100
        )

        chart_df["Label"] = (
            chart_df["target"].astype(str)
            + " - "
            + chart_df["horizon_minutes"].astype(str)
            + "m"
        )

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=chart_df["Label"],
            y=chart_df["90% actual"],
            name="Actual 90% interval coverage",
        ))
        fig.add_trace(go.Bar(
            x=chart_df["Label"],
            y=chart_df["95% actual"],
            name="Actual 95% interval coverage",
        ))
        fig.update_layout(
            barmode="group",
            title="Empirical coverage on the held-out test split",
            yaxis_title="Coverage (%)",
            yaxis=dict(range=[0, 100]),
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("What the intervals mean")
        st.markdown(
            """
            - Regression intervals use absolute residual quantiles
              calculated from the validation split.
            - The same target-and-horizon quantile is applied to each
              road prediction for that target and horizon.
            - The 90% and 95% labels describe calibration targets;
              actual test coverage can differ.
            - Lower bounds are clipped at zero.
            """
        )

        st.subheader("Calibration values")
        st.dataframe(
            calibration_df[
                ["horizon_minutes", "target", "q90", "q95"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning(
            "Calibration or test evaluation CSV files were not found. "
            "Prediction confidence results cannot be displayed."
        )

    st.subheader("Other model limitations")
    st.markdown(
        """
        - **Congestion classifier:** Scores remain uncalibrated. Do not
          interpret them as verified probabilities.
        - **Accident risk:** The model output remains an uncalibrated
          ranking score and is not suitable for operational alerts.
        """
    )

    reports = discover_evaluation_reports()
    if reports["model_cards"]:
        st.subheader("Limitation Statements from Model Cards")
        for card in reports["model_cards"]:
            with st.expander(
                f"model_cards/{card['filename']}",
                expanded=False,
            ):
                st.markdown(card["text"])

    render_footer()
    st.stop()


# VIEW 9 — WEATHER VS TRAFFIC
# ==================================================

if selected_page == "Weather vs Traffic":
    st.markdown('<div class="page-heading">Weather vs Traffic</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Historical associations between recorded weather conditions, visibility, precipitation, and traffic metrics. Observed associations do not prove causation.</div>',
        unsafe_allow_html=True,
    )

    weather_cols = [c for c in ["weather_condition", "visibility", "precipitation", "rainfall"] if c in df.columns]
    if not weather_cols:
        st.error("No weather columns (`weather_condition`, `visibility`, `precipitation`, or `rainfall`) found in the loaded dataset.")
        st.stop()

    metric_opts = [m for m in ["traffic_volume", "avg_speed", "travel_time"] if m in df.columns]
    w_metric = st.selectbox("Traffic metric", metric_opts, index=0, key="w_metric_sel")

    if "weather_condition" in df.columns:
        st.subheader("Breakdown by Recorded Weather Condition")
        w_df = (
            df.dropna(subset=["weather_condition", w_metric])
            .groupby("weather_condition", as_index=False)[w_metric]
            .agg(mean="mean", median="median", count="count")
            .sort_values("mean", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(w_df, use_container_width=True, hide_index=True)

        fig_w = px.bar(w_df, x="weather_condition", y="mean", color_discrete_sequence=["#7CC4FA"])
        fig_w.update_layout(
            paper_bgcolor="#090D14",
            plot_bgcolor="#090D14",
            font=dict(color="#DCE4EE", size=11),
            height=320,
            margin=dict(l=20, r=20, t=20, b=30),
            xaxis_title="",
            yaxis=dict(title=f"Mean {w_metric}", gridcolor="#1B2433"),
        )
        st.plotly_chart(fig_w, use_container_width=True, key=f"weather_bar_{w_metric}")

    for num_weather in ("rainfall", "precipitation", "visibility"):
        if num_weather in df.columns and df[num_weather].notna().any():
            sample_w = df[[num_weather, w_metric]].dropna()
            if len(sample_w) > 5000:
                sample_w = sample_w.sample(5000, random_state=42)
            corr = float(sample_w[num_weather].corr(sample_w[w_metric]))
            st.subheader(f"{num_weather.title()} vs {w_metric} (Pearson r = {corr:.3f})")
            fig_sc = px.scatter(
                sample_w,
                x=num_weather,
                y=w_metric,
                opacity=0.35,
                color_discrete_sequence=["#38BDF8"],
            )
            fig_sc.update_layout(
                paper_bgcolor="#090D14",
                plot_bgcolor="#090D14",
                font=dict(color="#DCE4EE", size=11),
                height=300,
                margin=dict(l=20, r=20, t=20, b=30),
            )
            st.plotly_chart(fig_sc, use_container_width=True, key=f"weather_sc_{num_weather}_{w_metric}")

    render_footer()
    st.stop()


# ==================================================
# SUPPORTING MODULES — DATA UPLOAD, PIPELINE TRAINING & REPORTS
# ==================================================

if selected_page == "Data, Training & Reports":
    st.markdown('<div class="page-heading">Data Upload, Controlled Training & Report Export</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Validate uploaded files with quarantine logging, inspect controlled pipeline retraining, and export real-data analytics summaries.</div>',
        unsafe_allow_html=True,
    )

    tab_upload, tab_train, tab_reports = st.tabs(["1. Data Upload & Quarantine", "2. Controlled Model Training", "3. Export Reports & Insights"])

    with tab_upload:
        st.subheader("Upload & Validate Traffic CSV")
        st.caption("Invalid rows are quarantined and reported explicitly—original datasets on disk are never overwritten.")
        up_file = st.file_uploader("Choose a FlowCast-formatted CSV", type=["csv"], key="upload_csv_widget")
        if up_file is not None:
            try:
                raw_up = pd.read_csv(up_file, low_memory=False)
                audit = validate_and_quarantine_upload(raw_up)
                if not audit["passed"]:
                    st.error(audit["error"])
                else:
                    st.success(
                        f"Validated {audit['summary']['valid_rows']:,} clean rows out of {audit['summary']['total_rows']:,} uploaded rows."
                    )
                    st.json(audit["summary"])
                    if not audit["quarantined_df"].empty:
                        st.warning(f"Quarantined {len(audit['quarantined_df']):,} invalid/duplicate rows:")
                        st.dataframe(audit["quarantined_df"].head(100), use_container_width=True)
                        q_csv = audit["quarantined_df"].to_csv(index=False).encode("utf-8")
                        st.download_button("Download quarantine log CSV", data=q_csv, file_name="quarantined_rows.csv", mime="text/csv")
                    if st.button("Apply validated upload to dashboard session", type="primary"):
                        st.session_state["validated_upload_df"] = audit["clean_df"]
                        st.rerun()
            except Exception as exc:
                st.error(f"Upload processing failed: {exc}")

        if "validated_upload_df" in st.session_state:
            if st.button("Reset to project dataset on disk"):
                del st.session_state["validated_upload_df"]
                st.rerun()

    with tab_train:
        st.subheader("Controlled Pipeline Runner (`run_pipeline.py`)")
        st.warning(
            "Model retraining NEVER runs automatically. Frozen production models in `outputs/` must not be overwritten unless explicitly confirmed on a copy of the project."
        )
        runner_path = resolve_project_path("run_pipeline.py")
        if not runner_path.exists():
            st.error(f"`run_pipeline.py` not found at `{runner_path}`.")
        else:
            stages = st.multiselect(
                "Stages to execute",
                ["data", "classical", "sequence", "congestion", "accident"],
                default=["classical"],
                key="train_stages_sel",
            )
            dry_run = st.checkbox("Dry-run verification only (`--dry-run`, modifies nothing)", value=True)
            confirm_overwrite = st.checkbox(
                "I explicitly confirm overwriting outputs/data in this working copy (`--allow-overwrite`)",
                value=False,
                disabled=dry_run,
            )
            if st.button("Run Pipeline Command", disabled=(not stages or (not dry_run and not confirm_overwrite))):
                cmd = [sys.executable, str(runner_path), "--stages", ",".join(stages)]
                cmd.append("--dry-run" if dry_run else "--allow-overwrite")
                with st.spinner("Executing pipeline..."):
                    proc = subprocess.run(cmd, cwd=str(runner_path.parent), capture_output=True, text=True)
                if proc.returncode == 0:
                    st.success("Pipeline completed successfully.")
                else:
                    st.error(f"Pipeline exited with code {proc.returncode}.")
                st.code(proc.stdout + "\n" + proc.stderr)

    with tab_reports:
        st.subheader("Export Verified Analytics & Evaluation Summary")
        if df is None or df.empty:
            st.warning("Load a dataset first to export time-range analytics.")
        else:
            min_d = df["timestamp"].min().date()
            max_d = df["timestamp"].max().date()
            r_dates = st.date_input("Select report time range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="rep_dates")
            if isinstance(r_dates, (tuple, list)) and len(r_dates) == 2:
                sub = df[(df["timestamp"].dt.date >= r_dates[0]) & (df["timestamp"].dt.date <= r_dates[1])]
                rep_obj = {
                    "source": data_meta.get("source"),
                    "date_range": [str(r_dates[0]), str(r_dates[1])],
                    "records": int(len(sub)),
                    "road_segments": int(sub["road_id"].nunique()),
                    "mean_traffic_volume": round(float(sub["traffic_volume"].mean()), 3) if not sub.empty else None,
                    "mean_avg_speed": round(float(sub["avg_speed"].mean()), 3) if not sub.empty else None,
                    "congestion_counts": sub["congestion_category"].value_counts().to_dict(),
                }
                st.json(rep_obj)
                st.download_button(
                    "Download Analytics Summary (JSON)",
                    data=json.dumps(rep_obj, indent=2).encode("utf-8"),
                    file_name=f"flowcast_report_{r_dates[0]}_{r_dates[1]}.json",
                    mime="application/json",
                )

    render_footer()
    st.stop()


# ==================================================
# OVERVIEW LANDING PAGE
# ==================================================

header_col1, header_col2 = st.columns([4, 1])
with header_col1:
    st.markdown('<div class="page-heading">FlowCast — Corridor Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Traffic conditions, congestion monitoring and corridor intelligence</div>',
        unsafe_allow_html=True,
    )
with header_col2:
    st.markdown(
        '<div style="text-align:right; padding-top:10px; color:#8995A7; font-size:0.8rem; font-weight:700; font-family:monospace;">NORTHLINE CORRIDOR</div>',
        unsafe_allow_html=True,
    )

st.divider()

latest = get_latest_snapshot(df)
if latest.empty:
    st.error("No valid timestamped road observations found.")
    st.stop()

road_count = latest["road_id"].nunique()
total_volume = latest["traffic_volume"].sum()
average_speed = latest["avg_speed"].mean()
congested_count = latest[latest["congestion_category"].isin(["Moderate", "Heavy", "Severe"])]["road_id"].nunique()
severe_count = latest[latest["congestion_category"] == "Severe"]["road_id"].nunique()
latest_ts = pd.to_datetime(latest["timestamp"]).max()
earliest_ts = pd.to_datetime(latest["timestamp"]).min()


def render_metric(column, label, value, caption):
    with column:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'<div class="metric-caption">{caption}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


k1, k2, k3, k4, k5 = st.columns(5)
render_metric(k1, "ROAD SEGMENTS", f"{road_count}", "Latest available record per road")
render_metric(k2, "TRAFFIC VOLUME", f"{total_volume:,.0f}", "Sum of latest road observations")
render_metric(k3, "AVERAGE SPEED", f"{average_speed:.1f} km/h", "Across available road segments")
render_metric(k4, "CONGESTED SEGMENTS", f"{congested_count}", "Moderate, heavy or severe")
render_metric(k5, "SEVERE SEGMENTS", f"{severe_count}", "Based on recorded labels")

st.markdown(
    f'<div style="color:#8491A3; font-size:0.75rem; margin-top:12px; margin-bottom:18px;">'
    f'Latest observation: {latest_ts.strftime("%d %b %Y, %H:%M")} &nbsp;|&nbsp; '
    f'Road observation range: {earliest_ts.strftime("%H:%M")} – {latest_ts.strftime("%H:%M")} &nbsp;|&nbsp; '
    f'Historical batch dataset — not live monitoring</div>',
    unsafe_allow_html=True,
)

map_column, hotspot_column = st.columns([1.65, 1])

with map_column:
    st.markdown('<div class="panel-heading">Northline Corridor Map</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-subtitle">Locations and recorded congestion labels</div>', unsafe_allow_html=True)

    if not {"latitude", "longitude"} <= set(latest.columns):
        st.warning("Latitude/longitude columns are absent from the loaded dataset; geographic map unavailable.")
    else:
        map_data = latest.dropna(subset=["latitude", "longitude"]).copy()
        map_search = st.text_input(
            "Search road segment",
            placeholder="Search road name or ID...",
            key="overview_map_search",
            label_visibility="collapsed",
        )
        if map_search:
            mask = (
                map_data["road_name"].fillna("").astype(str).str.contains(map_search, case=False, na=False)
                | map_data["road_id"].astype(str).str.contains(map_search, case=False, na=False)
            )
            map_data = map_data[mask]

        if map_data.empty:
            st.warning("No road segments with matching geographic coordinates.")
        else:
            map_data["map_label"] = map_data["road_name"].fillna(map_data["road_id"])
            fig = px.scatter_map(
                map_data,
                lat="latitude",
                lon="longitude",
                color="congestion_category",
                color_discrete_map=CONGESTION_COLORS,
                category_orders={"congestion_category": [*CONGESTION_CLASSES, "Unknown"]},
                hover_name="map_label",
                hover_data={
                    "road_id": True,
                    "traffic_volume": True,
                    "avg_speed": True,
                    "congestion_category": True,
                    "latitude": False,
                    "longitude": False,
                },
                zoom=11,
                center={"lat": float(map_data["latitude"].mean()), "lon": float(map_data["longitude"].mean())},
                height=540,
                map_style="carto-darkmatter",
            )
            fig.update_layout(
                paper_bgcolor="#101722",
                plot_bgcolor="#101722",
                margin={"l": 0, "r": 0, "t": 28, "b": 0},
                legend=dict(
                    title="",
                    orientation="h",
                    yanchor="bottom",
                    y=1.01,
                    xanchor="left",
                    x=0,
                    font=dict(color="#DCE4EE", size=11),
                    bgcolor="rgba(13,18,27,0.85)",
                ),
            )
            fig.update_traces(marker={"size": 13, "opacity": 0.95})
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": True}, key="overview_map")
            st.caption(f"Displaying {len(map_data)} road locations from the latest timestamp per road.")

with hotspot_column:
    st.markdown('<div class="panel-heading">Congestion Hotspots</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-subtitle">Road segments ranked by recorded congestion</div>', unsafe_allow_html=True)

    selected_severity = st.selectbox(
        "Filter congestion",
        ["All", *CONGESTION_CLASSES, "Unknown"],
        index=0,
        label_visibility="collapsed",
        key="overview_hotspot_filter",
    )

    hotspot_data = latest.copy()
    if selected_severity != "All":
        hotspot_data = hotspot_data[hotspot_data["congestion_category"] == selected_severity]

    sev_order = {"Severe": 0, "Heavy": 1, "Moderate": 2, "Free-flow": 3, "Unknown": 4}
    sev_score = {"Free-flow": 0.25, "Moderate": 0.55, "Heavy": 0.80, "Severe": 1.00, "Unknown": 0.0}
    hotspot_data["_order"] = hotspot_data["congestion_category"].map(sev_order).fillna(4)
    hotspot_data = hotspot_data.sort_values(["_order", "avg_speed"], ascending=[True, True], na_position="last")

    st.caption(f"{len(hotspot_data)} matching road segments")

    if hotspot_data.empty:
        st.info("No road segments match this filter.")
    else:
        with st.container(height=515):
            for _, road in hotspot_data.iterrows():
                cat = road["congestion_category"]
                col = get_congestion_color(cat)
                r_name = road["road_name"] if pd.notna(road["road_name"]) else road["road_id"]
                spd = f"{road['avg_speed']:.1f}" if pd.notna(road["avg_speed"]) else "N/A"
                vol = f"{road['traffic_volume']:.1f}" if pd.notna(road["traffic_volume"]) else "N/A"
                score = sev_score.get(cat, 0.25)
                ts_str = pd.to_datetime(road["timestamp"]).strftime("%d %b %Y, %H:%M")

                card_html = (
                    f'<div class="hotspot-card">'
                    f'<div class="hotspot-title-row">'
                    f'<div class="hotspot-name">{r_name}</div>'
                    f'<span class="status-badge" style="background:{col};">{cat.upper()}</span>'
                    f'</div>'
                    f'<div style="background:#1A2436; height:4px; border-radius:3px; margin-bottom:8px; overflow:hidden;">'
                    f'<div style="background:{col}; height:100%; width:{int(score * 100)}%;"></div>'
                    f'</div>'
                    f'<div class="hotspot-detail-row">'
                    f'<span>ID: {road["road_id"]}</span>'
                    f'<span>Speed: {spd}</span>'
                    f'<span>Volume: {vol}</span>'
                    f'</div>'
                    f'<div style="font-size:10px; color:#606D80; margin-top:4px;">Latest record: {ts_str}</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

st.divider()
st.subheader("Corridor Congestion Distribution")

distribution = (
    latest["congestion_category"]
    .value_counts()
    .reindex([*CONGESTION_CLASSES, "Unknown"], fill_value=0)
    .reset_index()
)
distribution.columns = ["Congestion Level", "Road Segments"]

distribution_fig = px.bar(
    distribution,
    x="Congestion Level",
    y="Road Segments",
    color="Congestion Level",
    color_discrete_map=CONGESTION_COLORS,
    text="Road Segments",
)
distribution_fig.update_layout(
    paper_bgcolor="#090D14",
    plot_bgcolor="#090D14",
    font_color="#DCE4EE",
    showlegend=False,
    height=300,
    margin={"l": 10, "r": 10, "t": 20, "b": 10},
    yaxis_title="Number of road segments",
    xaxis_title="",
)
st.plotly_chart(distribution_fig, use_container_width=True, key="overview_dist_chart")

render_footer()