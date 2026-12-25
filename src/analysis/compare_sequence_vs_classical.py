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

VALIDATION_FILE = ROOT / "data/model_ready/30min/validation.csv"

CLASSICAL_MODEL_FILE = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

SEQUENCE_DIR = ROOT / "outputs/sequence_models"

PREPROCESSOR_FILE = SEQUENCE_DIR / "sequence_preprocessor.joblib"
LSTM_FILE = SEQUENCE_DIR / "lstm_30min.keras"
GRU_FILE = SEQUENCE_DIR / "gru_30min.keras"

OUTPUT_CSV = SEQUENCE_DIR / "aligned_validation_comparison.csv"
OUTPUT_JSON = SEQUENCE_DIR / "aligned_validation_comparison.json"

TARGET = "target_traffic_volume_30min"
SEQ_LEN = 12
EXPECTED_INTERVAL_MINUTES = 30


# --------------------------------------------------
# LOAD VALIDATION DATA AND MODELS
# --------------------------------------------------

print("Loading validation data...")

val = pd.read_csv(VALIDATION_FILE, parse_dates=["timestamp"])
val = val.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

classical_model = joblib.load(CLASSICAL_MODEL_FILE)
preprocessor = joblib.load(PREPROCESSOR_FILE)

feature_columns = list(classical_model.feature_names_in_)

required_columns = feature_columns + [
    "road_id",
    "timestamp",
    TARGET,
]

missing = [column for column in required_columns if column not in val.columns]

if missing:
    raise ValueError(f"Missing validation columns: {missing}")

print("Loading sequence models...")

lstm_model = tf.keras.models.load_model(
    LSTM_FILE,
    compile=False,
)

gru_model = tf.keras.models.load_model(
    GRU_FILE,
    compile=False,
)


# --------------------------------------------------
# PREPROCESS VALIDATION FEATURES
# --------------------------------------------------

print("Transforming validation features...")

X = preprocessor.transform(val[feature_columns])

if hasattr(X, "toarray"):
    X = X.toarray()

X = np.asarray(X, dtype=np.float32)

y_all = val[TARGET].to_numpy(dtype=np.float32)


# --------------------------------------------------
# REBUILD GAP-SAFE VALIDATION SEQUENCES
# --------------------------------------------------

print("Rebuilding validation sequences...")

road_values = val["road_id"].to_numpy()
timestamps = val["timestamp"].to_numpy()

sequence_list = []
target_list = []
endpoint_indices = []

for road in pd.unique(road_values):

    road_indices = np.flatnonzero(road_values == road)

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
        gaps != EXPECTED_INTERVAL_MINUTES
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

        windows = np.lib.stride_tricks.sliding_window_view(
            block_X,
            window_shape=SEQ_LEN,
            axis=0,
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
    raise RuntimeError("No validation sequences were generated.")

X_val_sequences = np.concatenate(sequence_list, axis=0)
y_val_sequences = np.concatenate(target_list, axis=0)

endpoint_indices = np.asarray(endpoint_indices, dtype=int)

if len(X_val_sequences) != len(y_val_sequences):
    raise RuntimeError("Sequence and target counts do not match.")

if len(endpoint_indices) != len(y_val_sequences):
    raise RuntimeError("Endpoint and target counts do not match.")

print(f"Aligned validation observations: {len(y_val_sequences)}")


# --------------------------------------------------
# CLASSICAL MODEL ON THE SAME ENDPOINTS
# --------------------------------------------------

print("Evaluating classical model...")

classical_X = val.iloc[endpoint_indices][feature_columns]

classical_predictions = classical_model.predict(classical_X)


# --------------------------------------------------
# LSTM AND GRU PREDICTIONS
# --------------------------------------------------

print("Evaluating LSTM...")

lstm_predictions = lstm_model.predict(
    X_val_sequences,
    verbose=0,
).reshape(-1)

print("Evaluating GRU...")

gru_predictions = gru_model.predict(
    X_val_sequences,
    verbose=0,
).reshape(-1)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(name, actual, predicted):

    rmse = float(
        np.sqrt(mean_squared_error(actual, predicted))
    )

    mae = float(
        mean_absolute_error(actual, predicted)
    )

    return {
        "model": name,
        "validation_observations": int(len(actual)),
        "RMSE": rmse,
        "MAE": mae,
    }


results = [
    calculate_metrics(
        "Classical",
        y_val_sequences,
        classical_predictions,
    ),
    calculate_metrics(
        "LSTM",
        y_val_sequences,
        lstm_predictions,
    ),
    calculate_metrics(
        "GRU",
        y_val_sequences,
        gru_predictions,
    ),
]

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "RMSE"
).reset_index(drop=True)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True,
)

comparison.to_csv(
    OUTPUT_CSV,
    index=False,
)

report = {
    "stage": "6E",
    "evaluation": "Aligned validation comparison",
    "target": TARGET,
    "sequence_length": SEQ_LEN,
    "validation_observations": int(len(y_val_sequences)),
    "test_data_accessed": False,
    "models": results,
    "best_model_by_rmse": str(comparison.iloc[0]["model"]),
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)


# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\n" + "=" * 55)
print("STAGE 6E — ALIGNED VALIDATION COMPARISON")
print("=" * 55)

print(comparison.to_string(index=False))

print("\nBest model:", comparison.iloc[0]["model"])
print("Results saved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nNo training performed.")
print("Test data was not accessed.")