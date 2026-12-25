
"""
FlowCast - Evaluate the effect of imputed input measurements.

Validation-only inference audit.
- Loads an existing frozen model.
- Does not train or modify models.
- Does not read test data.
- Does not modify source datasets.
- Writes results only to a new output folder.

Input-imputed:
Any of the three measurement missing flags is 1.

Target-imputed:
The future traffic-volume target's missing flag is 1.

The primary comparison uses observed targets only, so target
imputation does not confound the input-imputation comparison.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


CLASSES = ["Free-flow", "Moderate", "Heavy", "Severe"]

CLASS_MAP = {
    name: index for index, name in enumerate(CLASSES)
}

INPUT_FLAGS = [
    "traffic_volume_was_missing",
    "avg_speed_was_missing",
    "occupancy_was_missing",
]

ap = argparse.ArgumentParser()

ap.add_argument("--model", required=True)
ap.add_argument("--validation", required=True)
ap.add_argument(
    "--features",
    default="data/processed/flowcast_features.csv",
)
ap.add_argument("--out", required=True)
ap.add_argument("--horizon", type=int, default=30)

a = ap.parse_args()

# --------------------------------------------------
# SAFETY CHECKS
# --------------------------------------------------

validation_path = Path(a.validation)

if not validation_path.exists():
    sys.exit(f"Validation file not found: {validation_path}")

if any("test" in part.lower() for part in validation_path.parts):
    sys.exit("Refusing: validation path contains a test component.")

model_path = Path(a.model)

if not model_path.exists():
    sys.exit(f"Model file not found: {model_path}")

feature_path = Path(a.features)

if not feature_path.exists():
    sys.exit(f"Feature dataset not found: {feature_path}")

out = Path(a.out)

if out.exists():
    if not out.is_dir():
        sys.exit(f"Output path exists but is not a folder: {out}")

    if any(out.iterdir()):
        sys.exit(
            f"Refusing to write into non-empty folder: {out}"
        )

# --------------------------------------------------
# LOAD FROZEN MODEL
# --------------------------------------------------

obj = joblib.load(model_path)

features = None

if isinstance(obj, dict):

    features = (
        obj.get("features")
        or obj.get("feature_columns")
        or obj.get("columns")
    )

    for key in ("pipeline", "model", "estimator", "regressor"):
        if key in obj:
            obj = obj[key]
            break
    else:
        sys.exit("Model artifact dictionary has no model object.")

columns = (
    list(features)
    if features is not None
    else list(getattr(obj, "feature_names_in_", []))
)

if not columns and getattr(obj, "steps", None):

    for _, step in obj.steps:
        if hasattr(step, "feature_names_in_"):
            columns = list(step.feature_names_in_)
            break

if not columns:
    sys.exit("Cannot determine model input columns.")

if not hasattr(obj, "predict"):
    sys.exit("Loaded model does not support predict().")

# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

df = pd.read_csv(validation_path)

df = df.loc[:, ~df.columns.duplicated()].copy()

horizon = a.horizon

volume_target = f"target_traffic_volume_{horizon}min"

congestion_target = (
    f"target_congestion_level_derived_{horizon}min"
)

required = [
    *columns,
    volume_target,
    congestion_target,
    "road_capacity",
    "road_id",
    "target_timestamp",
    *INPUT_FLAGS,
]

missing = sorted(set(required) - set(df.columns))

if missing:
    sys.exit(f"FAIL SAFE: missing validation columns: {missing}")

if df.empty:
    sys.exit("Validation dataset is empty.")

# --------------------------------------------------
# IDENTIFY FUTURE TARGET IMPUTATION
# --------------------------------------------------

feature_data = pd.read_csv(
    feature_path,
    usecols=[
        "road_id",
        "timestamp",
        "traffic_volume_was_missing",
    ],
)

feature_data["timestamp"] = pd.to_datetime(
    feature_data["timestamp"],
    errors="raise",
)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"],
    errors="raise",
)

if feature_data.duplicated(["road_id", "timestamp"]).any():
    sys.exit(
        "Feature dataset contains duplicate road/timestamp keys."
    )

lookup = feature_data.set_index(
    ["road_id", "timestamp"]
)["traffic_volume_was_missing"]

target_keys = pd.MultiIndex.from_arrays(
    [
        df["road_id"].to_numpy(),
        df["target_timestamp"].to_numpy(),
    ]
)

target_flags = lookup.reindex(target_keys).to_numpy()

unmatched_targets = int(pd.isna(target_flags).sum())

if unmatched_targets:
    sys.exit(
        "FAIL SAFE: "
        f"{unmatched_targets} validation targets could not be "
        "matched to their original imputation flags."
    )

target_flags = pd.to_numeric(
    pd.Series(target_flags),
    errors="coerce",
)

if target_flags.isna().any():
    sys.exit("Invalid future target-imputation flags.")

if not target_flags.isin([0, 1]).all():
    sys.exit("Future target-imputation flags must be 0 or 1.")

target_imputed = target_flags.eq(1).to_numpy()

# --------------------------------------------------
# CLASSIFY INPUT IMPUTATION
# --------------------------------------------------

for flag in INPUT_FLAGS:

    df[flag] = pd.to_numeric(
        df[flag],
        errors="coerce",
    )

    if df[flag].isna().any():
        sys.exit(f"Missing or invalid input flag: {flag}")

    if not df[flag].isin([0, 1]).all():
        sys.exit(f"Input flag must contain only 0 or 1: {flag}")

input_imputed = (
    df[INPUT_FLAGS]
    .eq(1)
    .any(axis=1)
    .to_numpy()
)

clean_input_target_observed = (
    (~input_imputed) & (~target_imputed)
)

input_imputed_target_observed = (
    input_imputed & (~target_imputed)
)

# --------------------------------------------------
# RUN FROZEN MODEL INFERENCE
# --------------------------------------------------

predictions = np.asarray(
    obj.predict(df[columns]),
    dtype=float,
).reshape(-1)

if len(predictions) != len(df):
    sys.exit("Prediction count does not match validation rows.")

if not np.isfinite(predictions).all():
    sys.exit("Invalid model predictions detected.")

actual_volume = pd.to_numeric(
    df[volume_target],
    errors="coerce",
).to_numpy(dtype=float)

capacity = pd.to_numeric(
    df["road_capacity"],
    errors="coerce",
).to_numpy(dtype=float) / 2

if not np.isfinite(capacity).all() or (capacity <= 0).any():
    sys.exit("Invalid road capacity detected.")

# --------------------------------------------------
# PRD CONGESTION CLASSIFICATION
# --------------------------------------------------

# Same formula and thresholds as FlowCast feature engineering.

predicted_ratio = predictions / capacity

predicted_classes = np.select(
    [
        predicted_ratio < 0.50,
        predicted_ratio < 0.80,
        predicted_ratio < 1.00,
    ],
    [0, 1, 2],
    default=3,
).astype(int)

true_labels = (
    df[congestion_target]
    .astype(str)
    .str.strip()
)

true_classes = (
    true_labels
    .map(CLASS_MAP)
    .to_numpy(dtype=float)
)

if not np.isfinite(true_classes).all():
    unknown = sorted(
        set(true_labels[~np.isfinite(true_classes)])
    )
    sys.exit(f"Unknown congestion labels detected: {unknown}")

true_classes = true_classes.astype(int)

# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

groups = {
    "all_validation_rows": np.ones(len(df), dtype=bool),

    "clean_input_target_observed":
        clean_input_target_observed,

    "input_imputed_target_observed":
        input_imputed_target_observed,

    "target_volume_imputed":
        target_imputed,
}

results = []

for name, mask in groups.items():

    row_count = int(mask.sum())

    valid_volume = (
        mask
        & np.isfinite(actual_volume)
        & (actual_volume > 0)
    )

    valid_classes = mask & np.isfinite(true_classes)

    mape = None
    macro_f1 = None

    if valid_volume.any():

        mape = float(
            np.mean(
                np.abs(
                    actual_volume[valid_volume]
                    - predictions[valid_volume]
                )
                / actual_volume[valid_volume]
            ) * 100
        )

    if valid_classes.any():

        macro_f1 = float(
            f1_score(
                true_classes[valid_classes].astype(int),
                predicted_classes[valid_classes],
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        )

    results.append({
        "group": name,
        "rows": row_count,
        "volume_mape_percent": mape,
        "macro_f1_volume_model_plus_prd_rule": macro_f1,
        "mape_rows": int(valid_volume.sum()),
        "classification_rows": int(valid_classes.sum()),
    })

# --------------------------------------------------
# SAVE AUDIT RESULTS
# --------------------------------------------------

out.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)

result_df.to_csv(
    out / "imputation_effect.csv",
    index=False,
)

summary = {
    "validation_file": str(validation_path),
    "model_file": str(model_path),
    "horizon_minutes": horizon,
    "validation_rows": int(len(df)),

    "input_imputed_rows_any_measurement":
        int(input_imputed.sum()),

    "clean_input_target_observed_rows":
        int(clean_input_target_observed.sum()),

    "input_imputed_target_observed_rows":
        int(input_imputed_target_observed.sum()),

    "target_volume_imputed_rows":
        int(target_imputed.sum()),

    "unmatched_target_rows": unmatched_targets,

    "trained_or_modified_anything": False,
    "test_data_used": False,
    "source_datasets_modified": False,

    "input_imputation_definition":
        "Any of the three measurement missing flags is 1.",

    "target_imputation_definition":
        "Future traffic_volume missing flag is 1.",

    "congestion_formula":
        "Predicted traffic volume / (road_capacity / 2)",

    "congestion_thresholds": {
        "Free-flow": "< 0.50",
        "Moderate": "0.50 to < 0.80",
        "Heavy": "0.80 to < 1.00",
        "Severe": ">= 1.00",
    },

    "comparison_note":
        "The clean-input and input-imputed groups both contain "
        "only observed future targets. Group differences are "
        "associations, not proof of causation.",

    "results": results,
}

(out / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\nFLOWCAST INPUT IMPUTATION EFFECT AUDIT")
print("=" * 75)
print(result_df.round(5).to_string(index=False))

print("\nInput-imputed rows:", int(input_imputed.sum()))
print("Target-imputed rows:", int(target_imputed.sum()))
print("Unmatched target rows:", unmatched_targets)

print("\nTest data used: False")
print("Model retrained: False")
print("Source datasets modified: False")

print("\nSaved results to:", out.resolve())
