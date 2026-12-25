
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# CONFIGURATION — FROZEN BEFORE TEST EVALUATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = ROOT / "data/model_ready/30min/test.csv"

CLASSICAL_FILE = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

TUNING_DIR = ROOT / "outputs/sequence_tuning"

GRU_FILE = TUNING_DIR / "best_tuned_sequence_model.keras"
PREPROCESSOR_FILE = TUNING_DIR / "tuning_preprocessor.joblib"
TARGET_SCALER_FILE = TUNING_DIR / "best_target_scaler.joblib"

OUTPUT_DIR = ROOT / "outputs/final_test_evaluation"

OUTPUT_CSV = OUTPUT_DIR / "final_test_ensemble_comparison.csv"
OUTPUT_JSON = OUTPUT_DIR / "final_test_ensemble_report.json"

TARGET = "target_traffic_volume_30min"

SEQ_LEN = 12
INTERVAL_MINUTES = 30

# Selected using validation data only.
CLASSICAL_WEIGHT = 0.475
GRU_WEIGHT = 0.525


# --------------------------------------------------
# VERIFY REQUIRED FILES
# --------------------------------------------------

required_files = [
    TEST_FILE,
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

if not np.isclose(
    CLASSICAL_WEIGHT + GRU_WEIGHT,
    1.0,
):
    raise ValueError("Ensemble weights must sum to 1.")


# --------------------------------------------------
# LOAD TEST DATA AND FROZEN MODELS
# --------------------------------------------------

print("Loading final test data...")

test = pd.read_csv(
    TEST_FILE,
    parse_dates=["timestamp"],
)

test = test.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

required_columns = [
    "road_id",
    "timestamp",
    TARGET,
]

missing = [
    column for column in required_columns
    if column not in test.columns
]

if missing:
    raise ValueError(
        f"Missing test columns: {missing}"
    )

if test[TARGET].isna().any():
    raise ValueError("Test target contains missing values.")

y_all = test[TARGET].to_numpy(dtype=np.float32)

if not np.isfinite(y_all).all():
    raise ValueError("Test target contains non-finite values.")

print("Loading frozen models...")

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
    if column not in test.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )


# --------------------------------------------------
# TRANSFORM TEST FEATURES
# --------------------------------------------------

print("Transforming test features...")

X = preprocessor.transform(
    test[feature_columns]
)

if hasattr(X, "toarray"):
    X = X.toarray()

X = np.asarray(X, dtype=np.float32)


# --------------------------------------------------
# BUILD GAP-SAFE TEST SEQUENCES
# --------------------------------------------------

print("Building gap-safe test sequences...")

road_values = test["road_id"].to_numpy()
timestamps = test["timestamp"].to_numpy()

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
    raise RuntimeError("No test sequences were generated.")

X_test_sequences = np.concatenate(
    sequence_list,
    axis=0,
)

y_test = np.concatenate(
    target_list,
    axis=0,
)

endpoint_indices = np.asarray(
    endpoint_indices,
    dtype=int,
)

if not (
    len(X_test_sequences)
    == len(y_test)
    == len(endpoint_indices)
):
    raise RuntimeError("Test sequence alignment failed.")

print(
    f"Aligned test observations: {len(y_test)}"
)


# --------------------------------------------------
# CLASSICAL PREDICTIONS
# --------------------------------------------------

print("Generating classical predictions...")

classical_X = test.iloc[
    endpoint_indices
][feature_columns]

classical_predictions = np.asarray(
    classical_model.predict(classical_X)
).reshape(-1)


# --------------------------------------------------
# TUNED GRU PREDICTIONS
# --------------------------------------------------

print("Generating tuned GRU predictions...")

gru_scaled_predictions = gru_model.predict(
    X_test_sequences,
    verbose=0,
)

gru_scaled_predictions = np.asarray(
    gru_scaled_predictions
).reshape(-1, 1)

gru_predictions = target_scaler.inverse_transform(
    gru_scaled_predictions
).reshape(-1)


# --------------------------------------------------
# FROZEN ENSEMBLE PREDICTIONS
# --------------------------------------------------

print("Generating frozen ensemble predictions...")

ensemble_predictions = (
    CLASSICAL_WEIGHT * classical_predictions
    + GRU_WEIGHT * gru_predictions
)


# --------------------------------------------------
# VALIDATE PREDICTIONS
# --------------------------------------------------

predictions = {
    "Classical": classical_predictions,
    "Tuned GRU": gru_predictions,
    "Frozen Ensemble": ensemble_predictions,
}

for name, predicted in predictions.items():

    if len(predicted) != len(y_test):
        raise RuntimeError(
            f"{name} prediction alignment failed."
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            f"{name} contains non-finite predictions."
        )


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(name, actual, predicted):

    return {
        "model": name,
        "test_observations": int(len(actual)),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
    }


results = [
    calculate_metrics(
        name,
        y_test,
        predicted,
    )
    for name, predicted in predictions.items()
]

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "RMSE"
).reset_index(drop=True)


# --------------------------------------------------
# IMPROVEMENT CALCULATIONS
# --------------------------------------------------

metrics_by_model = {
    row["model"]: row
    for row in results
}

classical_rmse = metrics_by_model["Classical"]["RMSE"]
gru_rmse = metrics_by_model["Tuned GRU"]["RMSE"]
ensemble_rmse = metrics_by_model["Frozen Ensemble"]["RMSE"]

improvement = classical_rmse - ensemble_rmse

improvement_percentage = (
    improvement / classical_rmse
) * 100

ensemble_beats_classical = (
    ensemble_rmse < classical_rmse
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

comparison.to_csv(
    OUTPUT_CSV,
    index=False,
)

report = {
    "stage": "6E",
    "evaluation": "Final aligned test comparison",
    "target": TARGET,
    "sequence_length": SEQ_LEN,
    "test_observations": int(len(y_test)),
    "ensemble_weights": {
        "classical": CLASSICAL_WEIGHT,
        "gru": GRU_WEIGHT,
        "selection_data": "Validation only",
    },
    "models": results,
    "classical_RMSE": classical_rmse,
    "gru_RMSE": gru_rmse,
    "ensemble_RMSE": ensemble_rmse,
    "ensemble_RMSE_improvement": float(improvement),
    "ensemble_RMSE_improvement_percentage": float(
        improvement_percentage
    ),
    "ensemble_beats_classical": bool(
        ensemble_beats_classical
    ),
    "best_model_by_test_RMSE": str(
        comparison.iloc[0]["model"]
    ),
    "models_retrained": False,
    "weights_changed_using_test": False,
    "test_data_used_for_final_evaluation": True,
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
print("STAGE 6E — FINAL TEST ENSEMBLE COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nFrozen ensemble weights:")
print(f"Classical: {CLASSICAL_WEIGHT:.3f}")
print(f"GRU:       {GRU_WEIGHT:.3f}")

print("\nEnsemble RMSE improvement:")
print(f"{improvement:.6f}")

print(
    f"Improvement percentage: {improvement_percentage:.4f}%"
)

if ensemble_beats_classical:
    print("\nRESULT: ENSEMBLE BEATS CLASSICAL ON TEST.")
else:
    print("\nRESULT: ENSEMBLE DOES NOT BEAT CLASSICAL ON TEST.")

print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nNo models were retrained.")
print("Ensemble weights were not changed using test data.")
print("Final test evaluation completed.")
