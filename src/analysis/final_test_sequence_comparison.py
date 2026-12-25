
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

TEST_FILE = ROOT / "data/model_ready/30min/test.csv"

CLASSICAL_FILE = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

TUNING_DIR = ROOT / "outputs/sequence_tuning"

GRU_FILE = (
    TUNING_DIR / "best_tuned_sequence_model.keras"
)

PREPROCESSOR_FILE = (
    TUNING_DIR / "tuning_preprocessor.joblib"
)

TARGET_SCALER_FILE = (
    TUNING_DIR / "best_target_scaler.joblib"
)

OUTPUT_DIR = ROOT / "outputs/final_test_evaluation"

OUTPUT_CSV = (
    OUTPUT_DIR / "tuned_gru_vs_classical_final_test.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIR / "tuned_gru_vs_classical_final_test.json"
)

TARGET = "target_traffic_volume_30min"

SEQ_LEN = 12
INTERVAL_MINUTES = 30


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

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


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
        f"Missing required test columns: {missing}"
    )

if test[TARGET].isna().any():
    raise ValueError(
        "Test target contains missing values."
    )

if not np.isfinite(
    test[TARGET].to_numpy(dtype=np.float64)
).all():
    raise ValueError(
        "Test target contains infinite values."
    )

print("Loading frozen classical model...")

classical_model = joblib.load(CLASSICAL_FILE)

print("Loading tuned GRU preprocessing objects...")

preprocessor = joblib.load(PREPROCESSOR_FILE)

target_scaler = joblib.load(TARGET_SCALER_FILE)

print("Loading frozen tuned GRU...")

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

X = np.asarray(
    X,
    dtype=np.float32,
)

y_all = test[TARGET].to_numpy(
    dtype=np.float32
)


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
    raise RuntimeError(
        "No test sequences were generated."
    )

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
    raise RuntimeError(
        "Test sequence alignment failed."
    )

print(
    f"Aligned final test observations: {len(y_test)}"
)


# --------------------------------------------------
# CLASSICAL PREDICTIONS
# SAME TEST ENDPOINTS
# --------------------------------------------------

print("Evaluating classical model...")

classical_X = test.iloc[
    endpoint_indices
][feature_columns]

classical_predictions = classical_model.predict(
    classical_X
)


# --------------------------------------------------
# TUNED GRU PREDICTIONS
# --------------------------------------------------

print("Evaluating tuned GRU...")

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
# ALIGNMENT AND PREDICTION VALIDATION
# --------------------------------------------------

if not (
    len(classical_predictions)
    == len(gru_predictions)
    == len(y_test)
):
    raise RuntimeError(
        "Prediction alignment failed."
    )

if not (
    np.isfinite(classical_predictions).all()
    and np.isfinite(gru_predictions).all()
):
    raise ValueError(
        "Predictions contain missing or infinite values."
    )


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(name, actual, predicted):

    rmse = float(
        np.sqrt(
            mean_squared_error(actual, predicted)
        )
    )

    mae = float(
        mean_absolute_error(actual, predicted)
    )

    return {
        "model": name,
        "test_observations": int(len(actual)),
        "RMSE": rmse,
        "MAE": mae,
    }


results = [
    calculate_metrics(
        "Classical",
        y_test,
        classical_predictions,
    ),
    calculate_metrics(
        "Tuned GRU (128 units, 12 steps)",
        y_test,
        gru_predictions,
    ),
]

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "RMSE"
).reset_index(drop=True)


# --------------------------------------------------
# IMPROVEMENT CALCULATION
# --------------------------------------------------

classical_rmse = float(
    comparison.loc[
        comparison["model"] == "Classical",
        "RMSE",
    ].iloc[0]
)

gru_rmse = float(
    comparison.loc[
        comparison["model"] == "Tuned GRU (128 units, 12 steps)",
        "RMSE",
    ].iloc[0]
)

rmse_improvement = classical_rmse - gru_rmse

improvement_percentage = (
    rmse_improvement / classical_rmse
) * 100


# --------------------------------------------------
# SAVE FINAL RESULTS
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
    "tuned_model": "GRU",
    "tuned_model_units": 128,
    "test_observations": int(len(y_test)),
    "classical_RMSE": classical_rmse,
    "tuned_GRU_RMSE": gru_rmse,
    "RMSE_improvement": float(rmse_improvement),
    "RMSE_improvement_percentage": float(
        improvement_percentage
    ),
    "deep_learning_beats_classical": bool(
        gru_rmse < classical_rmse
    ),
    "models_retrained": False,
    "models_tuned_on_test": False,
    "test_data_used_for_final_evaluation": True,
    "best_model_by_test_RMSE": str(
        comparison.iloc[0]["model"]
    ),
    "models": results,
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
print("STAGE 6E — FINAL ALIGNED TEST COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nRMSE improvement:", round(rmse_improvement, 6))
print(
    "RMSE improvement percentage:",
    round(improvement_percentage, 4),
    "%",
)

if gru_rmse < classical_rmse:
    print("\nRESULT: Tuned GRU beats the classical model.")
else:
    print("\nRESULT: Tuned GRU does NOT beat the classical model.")

print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nNo models were retrained.")
print("No test-based tuning was performed.")
print("Final test evaluation completed.")
