
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scipy.spatial.distance import jensenshannon


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/model_ready/30min/train.csv"

BASELINE_FILE = (
    ROOT / "outputs/hybrid_v2_oof_baseline_01/"
    "hybrid_oof_predictions.csv"
)

GRU_OOF_FILE = (
    ROOT / "outputs/congestion_gru_classifier_oof_recovery_01/"
    "gru_classifier_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs/congestion_fold_distribution_audit_01"

TARGET = "target_congestion_level_derived_30min"

LABEL_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

CLASS_NAMES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}

NUMERIC_FEATURES = [
    "latitude", "longitude", "traffic_volume", "avg_speed",
    "occupancy", "travel_time", "accident_count",
    "signal_timing", "road_capacity",
    "traffic_volume_was_missing", "avg_speed_was_missing",
    "occupancy_was_missing", "temperature", "rainfall",
    "visibility", "public_holiday", "event_flag", "roadwork_flag",
    "vehicle_share_2W", "vehicle_share_Car",
    "vehicle_share_LCV", "vehicle_share_HCV",
    "hour", "minute", "day_of_week", "day_of_month",
    "day_of_year", "month", "is_weekend",
    "hour_sin", "hour_cos", "day_of_week_sin",
    "day_of_week_cos", "month_sin", "month_cos",
    "volume_capacity_ratio",
]

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_station_id",
    "weather_condition",
    "congestion_level_derived",
]

SEQ_LEN = 12
INTERVAL_MINUTES = 30


def calculate_sequence_validity(df):
    """Mark rows with 12 contiguous observations on the same road."""
    valid = np.zeros(len(df), dtype=bool)

    roads = df["road_id"].to_numpy()
    timestamps = df["timestamp"].to_numpy()

    for road in pd.unique(roads):
        indices = np.flatnonzero(roads == road)
        times = timestamps[indices].astype("datetime64[m]").astype(np.int64)

        gaps = np.diff(times)
        boundaries = np.where(gaps != INTERVAL_MINUTES)[0] + 1

        blocks = np.split(np.arange(len(indices)), boundaries)

        for block in blocks:
            if len(block) >= SEQ_LEN:
                endpoints = indices[block[SEQ_LEN - 1:]]
                valid[endpoints] = True

    return valid


def make_partitions(df, baseline, gru_oof):
    """Reproduce the original chronological fold partitions."""
    partitions = {}

    gru_sources = set(
        gru_oof["source_row_index"].astype(int).tolist()
    )

    for fold in sorted(baseline["fold"].unique()):
        fold_baseline = baseline[
            baseline["fold"] == fold
        ].copy()

        fold_start = fold_baseline["timestamp"].min()

        eligible = df["target_timestamp"] < fold_start
        eligible_indices = np.flatnonzero(eligible.to_numpy())

        eligible_times = np.sort(
            df.iloc[eligible_indices]["target_timestamp"].unique()
        )

        fit_cut = int(len(eligible_times) * 0.80)
        early_cut = int(len(eligible_times) * 0.90)

        fit_times = set(eligible_times[:fit_cut])
        early_times = set(eligible_times[fit_cut:early_cut])

        fit_indices = np.flatnonzero(
            df["target_timestamp"].isin(fit_times).to_numpy()
        )

        early_indices = np.flatnonzero(
            df["target_timestamp"].isin(early_times).to_numpy()
        )

        oof_indices = fold_baseline[
            "df_position"
        ].to_numpy(dtype=int)

        matched_oof_indices = np.asarray(
            [
                i for i in oof_indices
                if int(df.iloc[i]["source_row_index"]) in gru_sources
            ],
            dtype=int,
        )

        partitions[int(fold)] = {
            "fit": fit_indices,
            "early": early_indices,
            "oof": oof_indices,
            "matched_oof": matched_oof_indices,
        }

    return partitions


def distribution_summary(df, indices, fold, partition, sequence_valid):
    part = df.iloc[indices]

    result = {
        "fold": fold,
        "partition": partition,
        "rows": len(part),
        "sequence_valid_rows": int(sequence_valid[indices].sum()),
        "sequence_valid_rate": float(sequence_valid[indices].mean()),
        "start_timestamp": str(part["timestamp"].min()),
        "end_timestamp": str(part["timestamp"].max()),
        "target_start": str(part["target_timestamp"].min()),
        "target_end": str(part["target_timestamp"].max()),
        "unique_roads": int(part["road_id"].nunique()),
        "unique_days": int(part["timestamp"].dt.date.nunique()),
    }

    counts = part["actual_class"].value_counts(normalize=True)

    for class_index, class_name in CLASS_NAMES.items():
        result[f"class_{class_index}_{class_name}_share"] = float(
            counts.get(class_index, 0.0)
        )

    return result


def psi(reference, comparison, bins=10):
    """Population Stability Index using reference quantile bins."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    comp = pd.to_numeric(comparison, errors="coerce").dropna().to_numpy()

    if len(ref) == 0 or len(comp) == 0:
        return np.nan

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))

    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    comp_counts = np.histogram(comp, bins=edges)[0].astype(float)

    ref_pct = ref_counts / ref_counts.sum()
    comp_pct = comp_counts / comp_counts.sum()

    epsilon = 1e-6
    ref_pct = np.clip(ref_pct, epsilon, None)
    comp_pct = np.clip(comp_pct, epsilon, None)

    return float(np.sum(
        (comp_pct - ref_pct) * np.log(comp_pct / ref_pct)
    ))


def categorical_js(reference, comparison):
    ref = reference.fillna("<MISSING>").astype(str)
    comp = comparison.fillna("<MISSING>").astype(str)

    categories = sorted(set(ref.unique()) | set(comp.unique()))

    ref_counts = ref.value_counts(normalize=True).reindex(
        categories, fill_value=0
    ).to_numpy()

    comp_counts = comp.value_counts(normalize=True).reindex(
        categories, fill_value=0
    ).to_numpy()

    return float(jensenshannon(ref_counts, comp_counts, base=2) ** 2)


def build_drift_tables(df, partitions):
    numeric_rows = []
    categorical_rows = []
    missing_rows = []

    for fold, parts in partitions.items():
        reference_indices = parts["fit"]
        reference = df.iloc[reference_indices]

        comparisons = {
            name: df.iloc[indices]
            for name, indices in parts.items()
        }

        for partition_name, comparison in comparisons.items():
            if partition_name == "fit":
                continue

            for column in NUMERIC_FEATURES:
                if column not in df.columns:
                    continue

                numeric_rows.append({
                    "fold": fold,
                    "comparison": partition_name,
                    "feature": column,
                    "psi": psi(
                        reference[column],
                        comparison[column],
                    ),
                    "reference_mean": pd.to_numeric(
                        reference[column], errors="coerce"
                    ).mean(),
                    "comparison_mean": pd.to_numeric(
                        comparison[column], errors="coerce"
                    ).mean(),
                    "reference_median": pd.to_numeric(
                        reference[column], errors="coerce"
                    ).median(),
                    "comparison_median": pd.to_numeric(
                        comparison[column], errors="coerce"
                    ).median(),
                })

            for column in CATEGORICAL_FEATURES:
                if column not in df.columns:
                    continue

                categorical_rows.append({
                    "fold": fold,
                    "comparison": partition_name,
                    "feature": column,
                    "jensen_shannon_distance_squared": categorical_js(
                        reference[column],
                        comparison[column],
                    ),
                    "reference_unique": int(
                        reference[column].nunique(dropna=False)
                    ),
                    "comparison_unique": int(
                        comparison[column].nunique(dropna=False)
                    ),
                })

            for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
                if column not in df.columns:
                    continue

                missing_rows.append({
                    "fold": fold,
                    "comparison": partition_name,
                    "feature": column,
                    "reference_missing_rate": float(
                        reference[column].isna().mean()
                    ),
                    "comparison_missing_rate": float(
                        comparison[column].isna().mean()
                    ),
                    "missing_rate_delta": float(
                        comparison[column].isna().mean()
                        - reference[column].isna().mean()
                    ),
                })

    return (
        pd.DataFrame(numeric_rows),
        pd.DataFrame(categorical_rows),
        pd.DataFrame(missing_rows),
    )


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    for path in [TRAIN_FILE, BASELINE_FILE, GRU_OOF_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    print("=" * 72)
    print("FLOWCAST - CHRONOLOGICAL FOLD DISTRIBUTION SHIFT AUDIT")
    print("=" * 72)

    df = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["timestamp"],
    )

    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])

    labels = df[TARGET].map(LABEL_MAP)

    if labels.isna().any():
        raise ValueError("Unknown target labels.")

    df["actual_class"] = labels.astype(int)
    df["source_row_index"] = np.arange(len(df))

    baseline = pd.read_csv(BASELINE_FILE)
    baseline["timestamp"] = pd.to_datetime(baseline["timestamp"])
    baseline["target_timestamp"] = pd.to_datetime(
        baseline["target_timestamp"]
    )

    gru_oof = pd.read_csv(GRU_OOF_FILE)

    # Verify the existing baseline source-row alignment.
    source_indices = baseline["source_row_index"].to_numpy(dtype=int)
    original = df.iloc[source_indices].reset_index(drop=True)

    if not np.array_equal(
        original["timestamp"].to_numpy(),
        baseline["timestamp"].to_numpy(),
    ):
        raise RuntimeError("Baseline timestamp alignment failed.")

    if not np.array_equal(
        original["actual_class"].to_numpy(),
        baseline["actual"].to_numpy(dtype=int),
    ):
        raise RuntimeError("Baseline target alignment failed.")

    df = df.sort_values(
        ["road_id", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    row_lookup = {
        int(source): int(position)
        for position, source in enumerate(
            df["source_row_index"].to_numpy()
        )
    }

    baseline["df_position"] = baseline[
        "source_row_index"
    ].map(row_lookup)

    if baseline["df_position"].isna().any():
        raise RuntimeError("Baseline row mapping failed.")

    baseline["df_position"] = baseline["df_position"].astype(int)

    sequence_valid = calculate_sequence_validity(df)

    partitions = make_partitions(df, baseline, gru_oof)

    summary_rows = []

    for fold, parts in partitions.items():
        for name, indices in parts.items():
            summary_rows.append(
                distribution_summary(
                    df,
                    indices,
                    fold,
                    name,
                    sequence_valid,
                )
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        OUTPUT_DIR / "partition_summary.csv",
        index=False,
    )

    numeric_df, categorical_df, missing_df = build_drift_tables(
        df, partitions
    )

    numeric_df.to_csv(
        OUTPUT_DIR / "numeric_feature_drift.csv",
        index=False,
    )

    categorical_df.to_csv(
        OUTPUT_DIR / "categorical_feature_drift.csv",
        index=False,
    )

    missing_df.to_csv(
        OUTPUT_DIR / "missing_value_drift.csv",
        index=False,
    )

    # Focused Fold 2 comparisons.
    fold2_numeric = numeric_df[
        (numeric_df["fold"] == 2)
        & (numeric_df["comparison"].isin(["early", "oof", "matched_oof"]))
    ].sort_values("psi", ascending=False)

    fold2_categorical = categorical_df[
        (categorical_df["fold"] == 2)
        & (categorical_df["comparison"].isin(["early", "oof", "matched_oof"]))
    ].sort_values(
        "jensen_shannon_distance_squared",
        ascending=False,
    )

    fold2_numeric.to_csv(
        OUTPUT_DIR / "fold2_top_numeric_drift.csv",
        index=False,
    )

    fold2_categorical.to_csv(
        OUTPUT_DIR / "fold2_top_categorical_drift.csv",
        index=False,
    )

    summary = {
        "experiment": "congestion_fold_distribution_shift_audit",
        "data_scope": "training_only",
        "validation_accessed": False,
        "test_accessed": False,
        "models_trained": False,
        "models_modified": False,
        "frozen_models_modified": False,
        "folds": [int(fold) for fold in partitions],
        "sequence_length": SEQ_LEN,
        "note": (
            "Feature distribution diagnostics only. "
            "PSI and Jensen-Shannon divergence indicate distribution "
            "differences, not proof of causal model failure."
        ),
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nPARTITION SUMMARY")
    print(summary_df.to_string(index=False))

    print("\nFOLD 2 - TOP NUMERIC DRIFT")
    print(fold2_numeric.head(20).to_string(index=False))

    print("\nFOLD 2 - CATEGORICAL DRIFT")
    print(fold2_categorical.to_string(index=False))

    print("\nOutput:", OUTPUT_DIR)
    print("Validation accessed: NO")
    print("Test accessed: NO")
    print("Models trained: NO")
    print("Models modified: NO")


if __name__ == "__main__":
    main()
