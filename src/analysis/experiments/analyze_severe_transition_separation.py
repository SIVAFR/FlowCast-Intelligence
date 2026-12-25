
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


# ============================================================
# FLOWCAST - SEVERE TRANSITION SEPARATION ANALYSIS
#
# Reuses the existing train/validation datasets.
# Does not train models, modify artifacts, or access test data.
#
# Question:
# Within CURRENT Severe cases, how distinguishable are
# FUTURE Heavy and FUTURE Severe cases?
#
# We compare that separation between train and validation.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "model_ready" / "30min"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "congestion_error_diagnostics_2026-11-10"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HOURS = [7, 8, 9, 17, 18]

FEATURES = [
    "traffic_volume",
    "avg_speed",
    "occupancy",
    "travel_time",
    "accident_count",
    "signal_timing",
    "road_capacity",
    "temperature",
    "rainfall",
    "visibility",
    "vehicle_share_2W",
    "vehicle_share_Car",
    "vehicle_share_HCV",
    "vehicle_share_LCV",
    "volume_capacity_ratio",
]

CURRENT_CLASS_COL = "congestion_level_derived"
FUTURE_CLASS_COL = "target_congestion_level_derived_30min"


def normalize_class(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
    )


def load_split(path, split_name):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {split_name} dataset: {path}"
        )

    df = pd.read_csv(path, low_memory=False)

    required = [
        CURRENT_CLASS_COL,
        FUTURE_CLASS_COL,
        "timestamp",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{split_name} is missing required columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["analysis_hour"] = df["timestamp"].dt.hour

    df["current_class_normalized"] = normalize_class(
        df[CURRENT_CLASS_COL]
    )

    df["future_class_normalized"] = normalize_class(
        df[FUTURE_CLASS_COL]
    )

    return df


def histogram_overlap(a, b, bins=20):
    """
    Histogram-based overlap coefficient.

    0 = no observed overlap
    1 = identical histogram distributions

    This is descriptive and depends on binning.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) < 2 or len(b) < 2:
        return np.nan

    combined = np.concatenate([a, b])

    low = np.min(combined)
    high = np.max(combined)

    if np.isclose(low, high):
        return 1.0

    edges = np.linspace(low, high, bins + 1)

    hist_a, _ = np.histogram(
        a,
        bins=edges,
        density=True
    )

    hist_b, _ = np.histogram(
        b,
        bins=edges,
        density=True
    )

    widths = np.diff(edges)

    overlap = np.sum(
        np.minimum(hist_a, hist_b) * widths
    )

    return float(np.clip(overlap, 0.0, 1.0))


def standardized_mean_difference(a, b):
    """
    Absolute standardized mean difference:
    (mean Severe - mean Heavy) / pooled standard deviation.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) < 2 or len(b) < 2:
        return np.nan

    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)

    pooled_variance = (
        ((len(a) - 1) * var_a)
        + ((len(b) - 1) * var_b)
    ) / (len(a) + len(b) - 2)

    if pooled_variance <= 0:
        return np.nan

    return float(
        abs(np.mean(a) - np.mean(b))
        / np.sqrt(pooled_variance)
    )


def calculate_feature_metrics(
    train_severe,
    train_heavy,
    validation_severe,
    validation_heavy,
    feature,
):
    def metrics(severe, heavy):
        severe = pd.to_numeric(
            severe[feature],
            errors="coerce"
        ).dropna()

        heavy = pd.to_numeric(
            heavy[feature],
            errors="coerce"
        ).dropna()

        if len(severe) < 2 or len(heavy) < 2:
            return {
                "severe_mean": np.nan,
                "heavy_mean": np.nan,
                "severe_median": np.nan,
                "heavy_median": np.nan,
                "severe_samples": len(severe),
                "heavy_samples": len(heavy),
                "absolute_smd": np.nan,
                "histogram_overlap": np.nan,
            }

        return {
            "severe_mean": severe.mean(),
            "heavy_mean": heavy.mean(),
            "severe_median": severe.median(),
            "heavy_median": heavy.median(),
            "severe_samples": len(severe),
            "heavy_samples": len(heavy),
            "absolute_smd": standardized_mean_difference(
                severe,
                heavy
            ),
            "histogram_overlap": histogram_overlap(
                severe,
                heavy
            ),
        }

    train_metrics = metrics(
        train_severe,
        train_heavy
    )

    validation_metrics = metrics(
        validation_severe,
        validation_heavy
    )

    return {
        "feature": feature,

        "train_severe_mean": train_metrics["severe_mean"],
        "train_heavy_mean": train_metrics["heavy_mean"],
        "train_severe_median": train_metrics["severe_median"],
        "train_heavy_median": train_metrics["heavy_median"],
        "train_severe_samples": train_metrics["severe_samples"],
        "train_heavy_samples": train_metrics["heavy_samples"],
        "train_absolute_smd": train_metrics["absolute_smd"],
        "train_histogram_overlap": train_metrics["histogram_overlap"],

        "validation_severe_mean": validation_metrics["severe_mean"],
        "validation_heavy_mean": validation_metrics["heavy_mean"],
        "validation_severe_median": validation_metrics["severe_median"],
        "validation_heavy_median": validation_metrics["heavy_median"],
        "validation_severe_samples": validation_metrics["severe_samples"],
        "validation_heavy_samples": validation_metrics["heavy_samples"],
        "validation_absolute_smd": validation_metrics["absolute_smd"],
        "validation_histogram_overlap": validation_metrics["histogram_overlap"],

        "smd_difference_validation_minus_train": (
            validation_metrics["absolute_smd"]
            - train_metrics["absolute_smd"]
        ),

        "overlap_difference_validation_minus_train": (
            validation_metrics["histogram_overlap"]
            - train_metrics["histogram_overlap"]
        ),
    }


def main():
    print("=" * 76)
    print("FLOWCAST - SEVERE TRANSITION SEPARATION ANALYSIS")
    print("=" * 76)

    train = load_split(TRAIN_FILE, "TRAIN")
    validation = load_split(VALIDATION_FILE, "VALIDATION")

    available_features = [
        feature
        for feature in FEATURES
        if feature in train.columns and feature in validation.columns
    ]

    missing_features = sorted(
        set(FEATURES) - set(available_features)
    )

    if missing_features:
        print("\nWARNING - Features unavailable in both datasets:")
        print(missing_features)

    # Restrict analysis to current Severe cases and future
    # Heavy or Severe outcomes.
    def select_groups(df):
        subset = df[
            (df["current_class_normalized"] == "severe")
            & (
                df["future_class_normalized"].isin(
                    ["heavy", "severe"]
                )
            )
            & (df["analysis_hour"].isin(HOURS))
        ].copy()

        severe = subset[
            subset["future_class_normalized"] == "severe"
        ]

        heavy = subset[
            subset["future_class_normalized"] == "heavy"
        ]

        return severe, heavy

    train_severe, train_heavy = select_groups(train)
    validation_severe, validation_heavy = select_groups(
        validation
    )

    counts = pd.DataFrame([
        {
            "split": "train",
            "future_class": "Severe",
            "samples": len(train_severe),
        },
        {
            "split": "train",
            "future_class": "Heavy",
            "samples": len(train_heavy),
        },
        {
            "split": "validation",
            "future_class": "Severe",
            "samples": len(validation_severe),
        },
        {
            "split": "validation",
            "future_class": "Heavy",
            "samples": len(validation_heavy),
        },
    ])

    print("\n===== OVERALL SAMPLE COUNTS =====")
    print(counts.to_string(index=False))

    counts.to_csv(
        OUTPUT_DIR / "severe_separation_sample_counts.csv",
        index=False
    )

    all_results = []

    for hour in HOURS:
        print(f"\n{'=' * 25} HOUR {hour} {'=' * 25}")

        ts = train_severe[
            train_severe["analysis_hour"] == hour
        ]
        th = train_heavy[
            train_heavy["analysis_hour"] == hour
        ]

        vs = validation_severe[
            validation_severe["analysis_hour"] == hour
        ]
        vh = validation_heavy[
            validation_heavy["analysis_hour"] == hour
        ]

        print(
            f"TRAIN: future Severe={len(ts)}, "
            f"future Heavy={len(th)}"
        )

        print(
            f"VALIDATION: future Severe={len(vs)}, "
            f"future Heavy={len(vh)}"
        )

        for feature in available_features:
            result = calculate_feature_metrics(
                ts,
                th,
                vs,
                vh,
                feature
            )

            result["hour"] = hour

            all_results.append(result)

    results = pd.DataFrame(all_results)

    results = results[
        [
            "hour",
            "feature",
            "train_severe_samples",
            "train_heavy_samples",
            "train_absolute_smd",
            "train_histogram_overlap",
            "validation_severe_samples",
            "validation_heavy_samples",
            "validation_absolute_smd",
            "validation_histogram_overlap",
            "smd_difference_validation_minus_train",
            "overlap_difference_validation_minus_train",
            "train_severe_mean",
            "train_heavy_mean",
            "validation_severe_mean",
            "validation_heavy_mean",
            "train_severe_median",
            "train_heavy_median",
            "validation_severe_median",
            "validation_heavy_median",
        ]
    ]

    output_file = (
        OUTPUT_DIR
        / "severe_transition_separation_metrics.csv"
    )

    results.to_csv(output_file, index=False)

    print("\n===== SEPARATION RESULTS =====")

    display_columns = [
        "hour",
        "feature",
        "train_absolute_smd",
        "validation_absolute_smd",
        "smd_difference_validation_minus_train",
        "train_histogram_overlap",
        "validation_histogram_overlap",
        "overlap_difference_validation_minus_train",
    ]

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # Aggregate descriptive results by feature.
    summary = (
        results.groupby("feature", as_index=False)
        .agg(
            mean_train_smd=("train_absolute_smd", "mean"),
            mean_validation_smd=("validation_absolute_smd", "mean"),
            mean_smd_difference=(
                "smd_difference_validation_minus_train",
                "mean"
            ),
            mean_train_overlap=("train_histogram_overlap", "mean"),
            mean_validation_overlap=(
                "validation_histogram_overlap",
                "mean"
            ),
            mean_overlap_difference=(
                "overlap_difference_validation_minus_train",
                "mean"
            ),
            hours_compared=("hour", "nunique"),
        )
    )

    summary = summary.sort_values(
        "mean_smd_difference",
        ascending=True
    )

    summary.to_csv(
        OUTPUT_DIR / "severe_transition_separation_summary.csv",
        index=False
    )

    print("\n===== AGGREGATED FEATURE SEPARATION =====")
    print(summary.round(4).to_string(index=False))

    print("\n===== INTERPRETATION GUIDE =====")
    print(
        "Absolute SMD: larger values mean stronger mean separation "
        "between future Severe and Heavy."
    )
    print(
        "Histogram overlap: closer to 1 means more overlapping "
        "observed distributions."
    )
    print(
        "Negative SMD difference means weaker mean separation "
        "in validation."
    )
    print(
        "Positive overlap difference means greater distribution "
        "overlap in validation."
    )
    print(
        "These are descriptive diagnostics, not significance tests "
        "or proof of causality."
    )

    print("\nAnalysis completed.")
    print("No models trained or modified.")
    print("No final test data accessed.")
    print(f"\nSaved results to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )
    main()
