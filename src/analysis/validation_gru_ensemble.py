
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

VALIDATION_FILE = (
    ROOT / "data/model_ready/30min/validation.csv"
)

CLASSICAL_FILE = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

TUNING_DIR = ROOT / "outputs/sequence_tuning"

GRU_FILE = TUNING_DIR / "best_tuned_sequence_model.keras"
PREPROCESSOR_FILE = TUNING_DIR / "tuning_preprocessor.joblib"
TARGET_SCALER_FILE = TUNING_DIR / "best_target_scaler.joblib"

OUTPUT_DIR = TUNING_DIR / "ensemble_validation"

OUTPUT_CSV = OUTPUT_DIR / "validation_ensemble_results.csv"
OUTPUT_JSON = OUTPUT_DIR / "validation_ensemble_report.json"

TARGET = "target_traffic_volume_30min"
SEQ_LEN = 12
INTERVAL_MINUTES = 30


# --------------------------------------------------
# VERIFY FILES
# --------------------------------------------------

required_files = [
    VALIDATION_FILE,
    CLASSICAL_FILE,
    GRU_FILE,
    PREPROCESSOR_FILE,
    TARGET_SCALER_FILE,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# --------------------------------------------------
# LOAD VALIDATION DATA AND FROZEN MODELS
# --------------------------------------------------

print("Loading validation data...")

validation = pd.read_csv(
    VALIDATION_FILE,
    parse_dates=["timestamp"],
)

validation = validation.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

required_columns = [
    "road_id",
    "timestamp",
    TARGET,
]

missing = [
    column for column in required_columns
    if column not in validation.columns
]

if missing:
    raise ValueError(
        f"Missing validation columns: {missing}"
    )

if validation[TARGET].isna().any():
    raise ValueError(
        "Validation target contains missing values."
    )

if not np.isfinite(
    validation[TARGET].to_numpy(dtype=np.float64)
).all():
    raise ValueError(
        "Validation target contains infinite values."
    )

print("Loading frozen models and preprocessing objects...")

classical_model = joblib.load(CLASSICAL_FILE)
preprocessor = joblib.load(PREPROCESSOR_FILE)
target_scaler = joblib.load(TARGET_SCALER_FILE)

gru_model = tf.keras.models.load_model(
    GRU_FILE,
    compile=False,
)

feature_columns = list(
    classical_model.feature_names_in_
)

missing_features = [
    column for column in feature_columns
    if column not in validation.columns
]

if missing_features:
    raise ValueError(
        f"Missing features: {missing_features}"
    )


# --------------------------------------------------
# TRANSFORM VALIDATION FEATURES
# --------------------------------------------------

print("Transforming validation features...")

X = preprocessor.transform(
    validation[feature_columns]
)

if hasattr(X, "toarray"):
    X = X.toarray()

X = np.asarray(
    X,
    dtype=np.float32,
)

y_all = validation[TARGET].to_numpy(
    dtype=np.float32
)


# --------------------------------------------------
# BUILD GAP-SAFE VALIDATION SEQUENCES
# --------------------------------------------------

print("Building validation sequences...")

road_values = validation["road_id"].to_numpy()
timestamps = validation["timestamp"].to_numpy()

sequence_list = []
target_list = []
endpoint_indices = []

for road in pd.unique(road_values):

    road_indices = np.flatnonzero(
        road_values == road
    )

    road_timestamps = pd.to_datetime(
        timestamps[road_indices]
    )

    gaps = (
        pd.Series(road_timestamps)
        .diff()
        .dt.total_seconds()
        .div(60)
        .to_numpy()
    )

    boundaries = np.where(
        gaps != INTERVAL_MINUTES
    )[0]

    blocks = np.split(
        np.arange(len(road_indices)),
        boundaries,
    )

    for block in blocks:

        if len(block) < SEQ_LEN:
            continue

        original_indices = road_indices[block]

        block_X = X[original_indices]
        block_y = y_all[original_indices]

        windows = (
            np.lib.stride_tricks.sliding_window_view(
                block_X,
                window_shape=SEQ_LEN,
                axis=0,
            )
        )

        windows = windows.transpose(0, 2, 1)

        sequence_list.append(windows)

        target_list.append(
            block_y[SEQ_LEN - 1:]
        )

        endpoint_indices.extend(
            original_indices[SEQ_LEN - 1:]
        )

if not sequence_list:
    raise RuntimeError(
        "No validation sequences were generated."
    )

X_validation_sequences = np.concatenate(
    sequence_list,
    axis=0,
)

y_validation = np.concatenate(
    target_list,
    axis=0,
)

endpoint_indices = np.asarray(
    endpoint_indices,
    dtype=int,
)

if not (
    len(X_validation_sequences)
    == len(y_validation)
    == len(endpoint_indices)
):
    raise RuntimeError(
        "Validation sequence alignment failed."
    )

print(
    f"Aligned validation observations: {len(y_validation)}"
)


# --------------------------------------------------
# CLASSICAL PREDICTIONS
# --------------------------------------------------

print("Generating classical predictions...")

classical_X = validation.iloc[
    endpoint_indices
][feature_columns]

classical_predictions = classical_model.predict(
    classical_X
)


# --------------------------------------------------
# TUNED GRU PREDICTIONS
# --------------------------------------------------

print("Generating tuned GRU predictions...")

gru_scaled_predictions = gru_model.predict(
    X_validation_sequences,
    verbose=0,
)

gru_scaled_predictions = np.asarray(
    gru_scaled_predictions
).reshape(-1, 1)

gru_predictions = target_scaler.inverse_transform(
    gru_scaled_predictions
).reshape(-1)


# --------------------------------------------------
# VERIFY ALIGNMENT
# --------------------------------------------------

if not (
    len(classical_predictions)
    == len(gru_predictions)
    == len(y_validation)
):
    raise RuntimeError(
        "Prediction alignment failed."
    )

if not (
    np.isfinite(classical_predictions).all()
    and np.isfinite(gru_predictions).all()
):
    raise ValueError(
        "Predictions contain non-finite values."
    )


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    return {
        "RMSE": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
    }


# --------------------------------------------------
# TEST ENSEMBLE WEIGHTS ON VALIDATION ONLY
# --------------------------------------------------

print("\nTesting ensemble weights...")

results = []

for gru_weight in np.round(
    np.arange(0.0, 1.0001, 0.025),
    3,
):

    classical_weight = 1.0 - gru_weight

    ensemble_predictions = (
        classical_weight * classical_predictions
        + gru_weight * gru_predictions
    )

    metrics = calculate_metrics(
        y_validation,
        ensemble_predictions,
    )

    results.append({
        "classical_weight": float(classical_weight),
        "gru_weight": float(gru_weight),
        "RMSE": metrics["RMSE"],
        "MAE": metrics["MAE"],
        "observations": int(len(y_validation)),
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(drop=True)


# --------------------------------------------------
# BASELINE COMPARISON
# --------------------------------------------------

classical_metrics = calculate_metrics(
    y_validation,
    classical_predictions,
)

gru_metrics = calculate_metrics(
    y_validation,
    gru_predictions,
)

best_result = results_df.iloc[0]

best_classical_weight = float(
    best_result["classical_weight"]
)

best_gru_weight = float(
    best_result["gru_weight"]
)

best_ensemble_predictions = (
    best_classical_weight * classical_predictions
    + best_gru_weight * gru_predictions
)

best_ensemble_metrics = calculate_metrics(
    y_validation,
    best_ensemble_predictions,
)

improvement = (
    classical_metrics["RMSE"]
    - best_ensemble_metrics["RMSE"]
)

improvement_percentage = (
    improvement / classical_metrics["RMSE"]
) * 100


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

results_df.to_csv(
    OUTPUT_CSV,
    index=False,
)

report = {
    "experiment": "Validation-only GRU classical ensemble",
    "data_used": "Validation only",
    "test_data_accessed": False,
    "models_retrained": False,
    "models_tuned_on_test": False,
    "sequence_length": SEQ_LEN,
    "observations": int(len(y_validation)),
    "classical": classical_metrics,
    "tuned_GRU": gru_metrics,
    "best_ensemble": {
        "classical_weight": best_classical_weight,
        "gru_weight": best_gru_weight,
        "RMSE": best_ensemble_metrics["RMSE"],
        "MAE": best_ensemble_metrics["MAE"],
    },
    "RMSE_improvement_over_classical": float(
        improvement
    ),
    "RMSE_improvement_percentage": float(
        improvement_percentage
    ),
    "ensemble_beats_classical": bool(
        best_ensemble_metrics["RMSE"]
        < classical_metrics["RMSE"]
    ),
    "top_10_ensemble_weights": (
        results_df.head(10).to_dict(orient="records")
    ),
}

with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        report,
        file,
        indent=4,
    )


# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\n" + "=" * 65)
print("VALIDATION-ONLY ENSEMBLE RESULTS")
print("=" * 65)

print("\nIndividual models:")

print(
    f"Classical RMSE: {classical_metrics['RMSE']:.6f}"
)

print(
    f"GRU RMSE:       {gru_metrics['RMSE']:.6f}"
)

print("\nBest ensemble:")

print(
    f"Classical weight: {best_classical_weight:.3f}"
)

print(
    f"GRU weight:       {best_gru_weight:.3f}"
)

print(
    f"Ensemble RMSE:    {best_ensemble_metrics['RMSE']:.6f}"
)

print(
    f"Ensemble MAE:     {best_ensemble_metrics['MAE']:.6f}"
)

print(
    f"RMSE improvement: {improvement:.6f}"
)

print(
    f"Improvement:      {improvement_percentage:.4f}%"
)

if improvement > 0:
    print("\nRESULT: Ensemble beats classical on validation.")
else:
    print("\nRESULT: No ensemble improvement over classical.")

print("\nTop 10 configurations:")

print(
    results_df.head(10).to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nNo models were retrained.")
print("No test data was accessed.")
