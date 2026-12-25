
import gc
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from numpy.lib.stride_tricks import sliding_window_view


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/model_ready/30min/train.csv"
VAL_FILE = ROOT / "data/model_ready/30min/validation.csv"

BENCHMARK_FILE = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

OUTPUT_DIR = ROOT / "outputs/sequence_tuning"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_traffic_volume_30min"
INTERVAL_MINUTES = 30

SEQUENCE_LENGTHS = [12, 24]
HIDDEN_UNITS = [64, 128]
MODEL_TYPES = ["LSTM", "GRU"]

EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 0.001
DROPOUT = 0.2
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# =========================================================
# PREPROCESSING
# =========================================================

def build_preprocessor(feature_columns):

    numeric_columns = [
        "latitude", "longitude", "traffic_volume",
        "avg_speed", "occupancy", "travel_time",
        "accident_count", "signal_timing", "road_capacity",
        "traffic_volume_was_missing", "avg_speed_was_missing",
        "occupancy_was_missing", "temperature", "rainfall",
        "visibility", "public_holiday", "event_flag",
        "roadwork_flag", "vehicle_share_2W",
        "vehicle_share_Car", "vehicle_share_LCV",
        "vehicle_share_HCV", "hour", "minute",
        "day_of_week", "day_of_month", "day_of_year",
        "month", "is_weekend", "hour_sin", "hour_cos",
        "day_of_week_sin", "day_of_week_cos",
        "month_sin", "month_cos", "volume_capacity_ratio",
    ]

    categorical_columns = [
        "road_id",
        "weather_station_id",
        "weather_condition",
        "congestion_level_derived",
    ]

    unknown = [
        c for c in feature_columns
        if c not in numeric_columns + categorical_columns
    ]

    if unknown:
        raise ValueError(f"Unclassified features: {unknown}")

    numeric_columns = [
        c for c in feature_columns if c in numeric_columns
    ]

    categorical_columns = [
        c for c in feature_columns if c in categorical_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def to_dense_float32(values):

    if hasattr(values, "toarray"):
        values = values.toarray()

    return np.asarray(values, dtype=np.float32)


# =========================================================
# GAP-SAFE SEQUENCE GENERATION
# =========================================================

def make_sequences(df, features, sequence_length):

    X_sequences = []
    y_sequences = []
    endpoint_indices = []

    roads = df["road_id"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    targets = df[TARGET].to_numpy(dtype=np.float32)

    for road in pd.unique(roads):

        road_indices = np.flatnonzero(roads == road)

        road_times = timestamps[road_indices]
        road_features = features[road_indices]
        road_targets = targets[road_indices]

        time_minutes = (
            road_times.astype("datetime64[m]").astype(np.int64)
        )

        gaps = np.diff(time_minutes)

        boundaries = np.where(
            gaps != INTERVAL_MINUTES
        )[0] + 1

        blocks = np.split(
            np.arange(len(road_indices)),
            boundaries,
        )

        for block in blocks:

            if len(block) < sequence_length:
                continue

            block_X = road_features[block]
            block_y = road_targets[block]

            windows = sliding_window_view(
                block_X,
                window_shape=sequence_length,
                axis=0,
            ).transpose(0, 2, 1)

            X_sequences.append(
                windows.astype(np.float32)
            )

            y_sequences.append(
                block_y[sequence_length - 1:]
            )

            endpoint_indices.extend(
                road_indices[block[sequence_length - 1:]]
            )

    if not X_sequences:
        raise RuntimeError("No sequences generated.")

    return (
        np.concatenate(X_sequences),
        np.concatenate(y_sequences),
        np.asarray(endpoint_indices, dtype=int),
    )


# =========================================================
# MODEL
# =========================================================

def build_model(model_type, input_shape, units):

    regularizer = tf.keras.regularizers.l2(0.0001)

    inputs = tf.keras.Input(shape=input_shape)

    if model_type == "LSTM":
        x = tf.keras.layers.LSTM(
            units,
            kernel_regularizer=regularizer,
        )(inputs)

    else:
        x = tf.keras.layers.GRU(
            units,
            kernel_regularizer=regularizer,
        )(inputs)

    x = tf.keras.layers.Dropout(DROPOUT)(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        kernel_regularizer=regularizer,
    )(x)

    outputs = tf.keras.layers.Dense(1)(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="mse",
    )

    return model


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(actual, predicted):

    return {
        "RMSE": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
    }


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 65)
    print("FLOWCAST - DEEP LEARNING HYPERPARAMETER TUNING")
    print("=" * 65)

    print("\nLoading training and validation data...")

    train = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["timestamp"],
    )

    val = pd.read_csv(
        VAL_FILE,
        parse_dates=["timestamp"],
    )

    train = train.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    val = val.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    if train[TARGET].isna().any() or val[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    benchmark = joblib.load(BENCHMARK_FILE)
    feature_columns = list(benchmark.feature_names_in_)

    print("Benchmark features:", len(feature_columns))

    for name, df in [("TRAIN", train), ("VALIDATION", val)]:

        missing = [
            c for c in feature_columns
            if c not in df.columns
        ]

        if missing:
            raise ValueError(f"{name} missing features: {missing}")

    print("\nFitting preprocessing on training data only...")

    preprocessor = build_preprocessor(feature_columns)

    X_train_rows = to_dense_float32(
        preprocessor.fit_transform(train[feature_columns])
    )

    X_val_rows = to_dense_float32(
        preprocessor.transform(val[feature_columns])
    )

    results = []
    best_rmse = float("inf")

    best_model_path = OUTPUT_DIR / "best_tuned_sequence_model.keras"
    best_scaler_path = OUTPUT_DIR / "best_target_scaler.joblib"
    preprocessor_path = OUTPUT_DIR / "tuning_preprocessor.joblib"

    joblib.dump(preprocessor, preprocessor_path)

    # Each sequence length is processed separately to control memory.
    for sequence_length in SEQUENCE_LENGTHS:

        print("\n" + "=" * 65)
        print(f"SEQUENCE LENGTH: {sequence_length}")
        print("=" * 65)

        X_train, y_train, _ = make_sequences(
            train,
            X_train_rows,
            sequence_length,
        )

        X_val, y_val, endpoints = make_sequences(
            val,
            X_val_rows,
            sequence_length,
        )

        print("Training sequences:", len(X_train))
        print("Validation sequences:", len(X_val))

        # Classical predictions use exactly the same validation endpoints.
        classical_predictions = benchmark.predict(
            val.iloc[endpoints][feature_columns]
        )

        classical_metrics = calculate_metrics(
            y_val,
            classical_predictions,
        )

        print(
            "Aligned classical RMSE:",
            round(classical_metrics["RMSE"], 4),
        )

        # Fit target scaler using training sequence targets only.
        target_scaler = StandardScaler()

        y_train_scaled = target_scaler.fit_transform(
            y_train.reshape(-1, 1)
        ).astype(np.float32)

        y_val_scaled = target_scaler.transform(
            y_val.reshape(-1, 1)
        ).astype(np.float32)

        for model_type in MODEL_TYPES:

            for units in HIDDEN_UNITS:

                config_name = (
                    f"{model_type}_seq{sequence_length}_units{units}"
                )

                print("\n" + "-" * 55)
                print("Training:", config_name)
                print("-" * 55)

                tf.keras.backend.clear_session()
                tf.random.set_seed(RANDOM_SEED)

                model = build_model(
                    model_type,
                    (sequence_length, X_train.shape[2]),
                    units,
                )

                callbacks = [
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=5,
                        restore_best_weights=True,
                        verbose=1,
                    ),
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss",
                        factor=0.5,
                        patience=2,
                        min_lr=0.00001,
                        verbose=1,
                    ),
                ]

                history = model.fit(
                    X_train,
                    y_train_scaled,
                    validation_data=(
                        X_val,
                        y_val_scaled,
                    ),
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=callbacks,
                    shuffle=False,
                    verbose=1,
                )

                scaled_predictions = model.predict(
                    X_val,
                    batch_size=BATCH_SIZE,
                    verbose=0,
                ).reshape(-1, 1)

                predictions = target_scaler.inverse_transform(
                    scaled_predictions
                ).reshape(-1)

                metrics = calculate_metrics(
                    y_val,
                    predictions,
                )

                beats_classical = (
                    metrics["RMSE"] < classical_metrics["RMSE"]
                )

                result = {
                    "configuration": config_name,
                    "model": model_type,
                    "sequence_length": sequence_length,
                    "hidden_units": units,
                    "learning_rate": LEARNING_RATE,
                    "dropout": DROPOUT,
                    "target_scaled": True,
                    "epochs_trained": len(history.history["loss"]),
                    "validation_observations": len(y_val),
                    "classical_validation_RMSE": classical_metrics["RMSE"],
                    "validation_RMSE": metrics["RMSE"],
                    "validation_MAE": metrics["MAE"],
                    "beats_classical": beats_classical,
                }

                results.append(result)

                print("\nRESULT:", config_name)
                print("Classical RMSE:", round(classical_metrics["RMSE"], 4))
                print("Deep learning RMSE:", round(metrics["RMSE"], 4))
                print("Beats classical:", beats_classical)

                if metrics["RMSE"] < best_rmse:

                    best_rmse = metrics["RMSE"]

                    model.save(best_model_path)

                    joblib.dump(
                        target_scaler,
                        best_scaler_path,
                    )

                    best_config = result.copy()

                    with open(
                        OUTPUT_DIR / "best_model_config.json",
                        "w",
                        encoding="utf-8",
                    ) as f:
                        json.dump(best_config, f, indent=4)

                    print("New best model saved.")

                del model
                gc.collect()

        del X_train, X_val, y_train, y_val
        del y_train_scaled, y_val_scaled
        gc.collect()

    # Save all experiment results.
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_RMSE"
    ).reset_index(drop=True)

    results_df.to_csv(
        OUTPUT_DIR / "tuning_results.csv",
        index=False,
    )

    report = {
        "stage": "6E",
        "experiment": "Deep learning hyperparameter tuning",
        "validation_only": True,
        "test_data_accessed": False,
        "configurations_tested": len(results),
        "best_configuration": results_df.iloc[0].to_dict(),
        "best_model_path": str(best_model_path),
        "preprocessor_path": str(preprocessor_path),
        "target_scaler_path": str(best_scaler_path),
    }

    with open(
        OUTPUT_DIR / "tuning_report.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 65)
    print("TUNING COMPLETE")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nBest configuration:")
    print(results_df.iloc[0].to_string())

    print("\nArtifacts saved in:")
    print(OUTPUT_DIR)

    print("\nTest data was never loaded or accessed.")


if __name__ == "__main__":
    main()
