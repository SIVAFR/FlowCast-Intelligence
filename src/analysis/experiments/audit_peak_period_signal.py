
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "model_ready" / "30min" / "train.csv"

VALIDATION_DIAGNOSTICS = (
    ROOT
    / "outputs"
    / "congestion_targeted_error_investigation"
    / "all_validation_diagnostics.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "peak_period_signal_audit"

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]

TARGET_PAIRS = {
    "Moderate_to_Heavy": (1, 2),
    "Heavy_to_Severe": (2, 3),
    "Severe_to_Heavy": (3, 2),
}

EXPECTED_MACRO_F1 = 0.7681789301


def require_columns(df, columns, source):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{source} missing columns: {missing}")


def derive_hour(df):
    if "hour" in df.columns:
        return pd.to_numeric(df["hour"], errors="coerce")

    if "timestamp" not in df.columns:
        raise ValueError("Neither hour nor timestamp is available.")

    return pd.to_datetime(
        df["timestamp"], errors="coerce"
    ).dt.hour


def build_training_peak_profile(train):
    require_columns(
        train,
        ["road_id", "traffic_volume", "road_capacity", "avg_speed"],
        "Training data",
    )

    train = train.copy()
    train["hour"] = derive_hour(train)

    train["volume_capacity_ratio_audit"] = (
        pd.to_numeric(train["traffic_volume"], errors="coerce")
        / (
            pd.to_numeric(train["road_capacity"], errors="coerce")
            / 2.0
        )
    )

    train["avg_speed"] = pd.to_numeric(
        train["avg_speed"], errors="coerce"
    )

    train = train.replace([np.inf, -np.inf], np.nan)

    # First average within each road/hour, then take the median
    # across roads so high-volume roads do not dominate.
    road_hour = (
        train.groupby(["road_id", "hour"], observed=True)
        .agg(
            road_hour_vc=("volume_capacity_ratio_audit", "mean"),
            road_hour_speed=("avg_speed", "mean"),
            observations=("traffic_volume", "size"),
        )
        .reset_index()
    )

    profile = (
        road_hour.groupby("hour", observed=True)
        .agg(
            median_road_vc=("road_hour_vc", "median"),
            median_road_speed=("road_hour_speed", "median"),
            roads_observed=("road_id", "nunique"),
            road_hour_pairs=("road_id", "size"),
        )
        .reset_index()
        .sort_values("hour")
    )

    if len(profile) < 12:
        raise ValueError(
            "Insufficient hourly coverage to define peak periods."
        )

    # Peak definition is determined entirely from training data:
    # highest quartile of hourly median road-level V/C.
    threshold = float(profile["median_road_vc"].quantile(0.75))

    profile["is_peak_period"] = (
        profile["median_road_vc"] >= threshold
    )

    peak_hours = sorted(
        profile.loc[profile["is_peak_period"], "hour"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    return profile, threshold, peak_hours


def calculate_group_metrics(group, name):
    y = group["actual_class"].astype(int).to_numpy()
    pred = group["current_prediction"].astype(int).to_numpy()

    result = {
        "period": name,
        "rows": len(group),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(
            y, pred, labels=[0, 1, 2, 3],
            average="macro", zero_division=0
        ),
    }

    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = y == class_id
        result[f"{class_name}_support"] = int(mask.sum())
        result[f"{class_name}_f1"] = f1_score(
            y, pred, labels=[class_id],
            average="macro", zero_division=0
        )

    return result


def calculate_pair_rates(group, period):
    rows = []

    y = group["actual_class"].astype(int)
    pred = group["current_prediction"].astype(int)

    for name, (actual, predicted) in TARGET_PAIRS.items():
        support = int((y == actual).sum())
        errors = int(((y == actual) & (pred == predicted)).sum())

        rows.append({
            "period": period,
            "error_pair": name,
            "actual_class_support": support,
            "error_count": errors,
            "error_rate_within_actual_class": (
                errors / support if support else np.nan
            ),
        })

    return rows


def main():
    print("=" * 76)
    print("FLOWCAST — PEAK PERIOD SIGNAL AUDIT")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Rename/archive it before running again. Nothing overwritten."
        )

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not VALIDATION_DIAGNOSTICS.exists():
        raise FileNotFoundError(VALIDATION_DIAGNOSTICS)

    print("\n1. LOADING TRAINING DATA")
    train = pd.read_csv(TRAIN_PATH)

    profile, threshold, peak_hours = build_training_peak_profile(train)

    print("\n2. TRAINING-ONLY HOURLY PROFILE")
    print(profile.to_string(index=False))

    print(f"\nTraining V/C peak threshold (75th percentile): {threshold:.6f}")
    print(f"Peak hours selected: {peak_hours}")

    if not peak_hours:
        raise ValueError("No peak hours were selected.")

    peak_speeds = profile.loc[
        profile["is_peak_period"], "median_road_speed"
    ].dropna()

    offpeak_speeds = profile.loc[
        ~profile["is_peak_period"], "median_road_speed"
    ].dropna()

    print("\n3. SPEED CROSS-CHECK")
    print(
        "Peak-hour median road speed:",
        round(float(peak_speeds.median()), 4)
        if len(peak_speeds) else "Unavailable",
    )
    print(
        "Off-peak median road speed:",
        round(float(offpeak_speeds.median()), 4)
        if len(offpeak_speeds) else "Unavailable",
    )

    print("\n4. LOADING SAVED VALIDATION DIAGNOSTICS")
    validation = pd.read_csv(VALIDATION_DIAGNOSTICS)

    require_columns(
        validation,
        ["actual_class", "current_prediction", "timestamp"],
        "Validation diagnostics",
    )

    validation["hour"] = derive_hour(validation)

    validation["actual_class"] = pd.to_numeric(
        validation["actual_class"], errors="coerce"
    )
    validation["current_prediction"] = pd.to_numeric(
        validation["current_prediction"], errors="coerce"
    )

    validation = validation.dropna(
        subset=["hour", "actual_class", "current_prediction"]
    ).copy()

    validation["actual_class"] = validation[
        "actual_class"
    ].astype(int)

    validation["current_prediction"] = validation[
        "current_prediction"
    ].astype(int)

    if not validation["actual_class"].isin([0, 1, 2, 3]).all():
        raise ValueError("Unexpected actual class values.")

    if not validation["current_prediction"].isin([0, 1, 2, 3]).all():
        raise ValueError("Unexpected prediction values.")

    overall_score = f1_score(
        validation["actual_class"],
        validation["current_prediction"],
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )

    print(f"Validation rows: {len(validation):,}")
    print(f"Reconstructed Macro-F1: {overall_score:.10f}")

    if len(validation) != 25787 or abs(
        overall_score - EXPECTED_MACRO_F1
    ) > 1e-6:
        raise ValueError(
            "Incumbent validation benchmark mismatch. "
            "Peak analysis stopped."
        )

    print("Benchmark verification: PASSED")

    validation["period"] = np.where(
        validation["hour"].isin(peak_hours),
        "Peak",
        "Off-peak",
    )

    print("\n5. PEAK VS OFF-PEAK CLASSIFICATION METRICS")

    metric_rows = []

    for period in ["Peak", "Off-peak"]:
        group = validation[validation["period"] == period]
        metric_rows.append(calculate_group_metrics(group, period))

    metrics = pd.DataFrame(metric_rows)
    print(metrics.to_string(index=False))

    print("\n6. TARGETED BOUNDARY ERROR RATES")

    pair_rows = []

    for period in ["Peak", "Off-peak"]:
        group = validation[validation["period"] == period]
        pair_rows.extend(calculate_pair_rates(group, period))

    pair_report = pd.DataFrame(pair_rows)
    print(pair_report.to_string(index=False))

    print("\n7. VALIDATION HOURLY BREAKDOWN")

    hourly_rows = []

    for hour, group in validation.groupby("hour"):
        row = calculate_group_metrics(group, f"{int(hour):02d}:00")
        row["hour"] = int(hour)
        row["period"] = (
            "Peak" if int(hour) in peak_hours else "Off-peak"
        )
        hourly_rows.append(row)

    hourly = pd.DataFrame(hourly_rows).sort_values("hour")
    print(
        hourly[
            ["hour", "period", "rows", "accuracy", "macro_f1",
             "Heavy_support", "Heavy_f1", "Severe_support", "Severe_f1"]
        ].to_string(index=False)
    )

    OUTPUT_DIR.mkdir(parents=True)

    profile.to_csv(OUTPUT_DIR / "training_hourly_peak_profile.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "peak_vs_offpeak_metrics.csv", index=False)
    pair_report.to_csv(OUTPUT_DIR / "peak_boundary_error_rates.csv", index=False)
    hourly.to_csv(OUTPUT_DIR / "validation_hourly_metrics.csv", index=False)

    summary = {
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "incumbent_macro_f1": float(overall_score),
        "training_vc_peak_threshold": threshold,
        "peak_hours": peak_hours,
        "peak_hour_count": len(peak_hours),
        "definition": (
            "Top quartile of hourly median road-level mean "
            "traffic_volume / (road_capacity / 2), calculated "
            "using training data only."
        ),
        "no_models_trained": True,
        "no_models_modified": True,
        "test_data_accessed": False,
    }

    with open(OUTPUT_DIR / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 76)
    print("PEAK PERIOD SIGNAL AUDIT COMPLETE")
    print(f"Reports saved to: {OUTPUT_DIR}")
    print("No models trained or modified.")
    print("No test data accessed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
