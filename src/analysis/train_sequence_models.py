
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from numpy.lib.stride_tricks import sliding_window_view
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VAL_PATH = ROOT / "data/model_ready/30min/validation.csv"

BENCHMARK_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

OUTPUT_DIR = ROOT / "outputs/sequence_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_traffic_volume_30min"
SEQ_LEN = 12
INTERVAL_MINUTES = 30

EPOCHS = 30
BATCH_SIZE = 256
RANDOM_SEED = 42

CLASSICAL_VALIDATION_RMSE = 54.7443

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ---------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------

def load_data():
    print("\nLoading training and validation data...")

    train = pd.read_csv(TRAIN_PATH, parse_dates=["timestamp"])
    val = pd.read_csv(VAL_PATH, parse_dates=["timestamp"])

    train = train.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    val = val.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    for name, df in [("TRAIN", train), ("VALIDATION", val)]:
        if TARGET not in df.columns:
            raise ValueError(f"{name}: missing target {TARGET}")

        if df[TARGET].isna().any():
            raise ValueError(f"{name}: target contains missing values")

        if "target_timestamp" in df.columns:
            target_time = pd.to_datetime(df["target_timestamp"])
            expected_time = (
                df["timestamp"] + pd.Timedelta(minutes=30)
            )

            if not target_time.equals(expected_time):
                raise ValueError(
                    f"{name}: target timestamp alignment failed"
                )

        print(
            f"{name}: {len(df):,} rows | "
            f"{df['road_id'].nunique()} roads | "
            f"{df['timestamp'].min()} to {df['timestamp'].max()}"
        )

    return train, val


# ---------------------------------------------------------
# FEATURE PREPROCESSING
# ---------------------------------------------------------

def build_preprocessor(feature_columns):
    numeric_columns = [
        "latitude",
        "longitude",
        "traffic_volume",
        "avg_speed",
        "occupancy",
        "travel_time",
        "accident_count",
        "signal_timing",
        "road_capacity",
        "traffic_volume_was_missing",
        "avg_speed_was_missing",
        "occupancy_was_missing",
        "temperature",
        "rainfall",
        "visibility",
        "public_holiday",
        "event_flag",
        "roadwork_flag",
        "vehicle_share_2W",
        "vehicle_share_Car",
        "vehicle_share_LCV",
        "vehicle_share_HCV",
        "hour",
        "minute",
        "day_of_week",
        "day_of_month",
        "day_of_year",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
        "volume_capacity_ratio",
    ]

    categorical_columns = [
        "road_id",
        "weather_station_id",
        "weather_condition",
        "congestion_level_derived",
    ]

    missing = [
        c for c in feature_columns
        if c not in numeric_columns + categorical_columns
    ]

    if missing:
        raise ValueError(
            f"Unclassified benchmark features: {missing}"
        )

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


# ---------------------------------------------------------
# GAP-SAFE SEQUENCE GENERATION
# ---------------------------------------------------------

def make_sequences(df, transformed_features, sequence_length):
    X_sequences = []
    y_sequences = []

    road_values = df["road_id"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    targets = df[TARGET].to_numpy(dtype=np.float32)

    for road in pd.unique(road_values):
        road_indices = np.flatnonzero(road_values == road)

        road_times = timestamps[road_indices]
        road_X = transformed_features[road_indices]
        road_y = targets[road_indices]

        time_minutes = (
            road_times.astype("datetime64[m]").astype(np.int64)
        )

        gaps = np.diff(time_minutes)

        # Break sequences wherever the interval is not exactly 30 minutes.
        boundaries = np.where(gaps != INTERVAL_MINUTES)[0] + 1

        blocks = np.split(
            np.arange(len(road_indices)),
            boundaries,
        )

        for block in blocks:
            if len(block) < sequence_length:
                continue

            block_X = road_X[block]
            block_y = road_y[block]

            windows = sliding_window_view(
                block_X,
                window_shape=sequence_length,
                axis=0,
            ).transpose(0, 2, 1)

            labels = block_y[sequence_length - 1:]

            X_sequences.append(windows.astype(np.float32))
            y_sequences.append(labels.astype(np.float32))

    if not X_sequences:
        raise ValueError("No valid sequences were generated.")

    X = np.concatenate(X_sequences, axis=0)
    y = np.concatenate(y_sequences, axis=0)

    return X, y


# ---------------------------------------------------------
# MODEL BUILDING
# ---------------------------------------------------------

def build_model(model_type, input_shape):
    regularizer = tf.keras.regularizers.l2(0.0001)

    inputs = tf.keras.Input(shape=input_shape)

    if model_type == "LSTM":
        x = tf.keras.layers.LSTM(
            64,
            kernel_regularizer=regularizer,
        )(inputs)

    elif model_type == "GRU":
        x = tf.keras.layers.GRU(
            64,
            kernel_regularizer=regularizer,
        )(inputs)

    else:
        raise ValueError("Unknown model type")

    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        kernel_regularizer=regularizer,
    )(x)

    outputs = tf.keras.layers.Dense(1)(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ],
    )

    return model


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def train_model(model_type, X_train, y_train, X_val, y_val):
    print(f"\n{'=' * 60}")
    print(f"TRAINING {model_type}")
    print("=" * 60)

    model = build_model(
        model_type,
        (X_train.shape[1], X_train.shape[2]),
    )

    model.summary()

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
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
        shuffle=False,
    )

    predictions = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0,
    ).flatten()

    rmse = float(np.sqrt(mean_squared_error(y_val, predictions)))
    mae = float(mean_absolute_error(y_val, predictions))

    model_path = OUTPUT_DIR / f"{model_type.lower()}_30min.keras"
    model.save(model_path)

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(
        OUTPUT_DIR / f"{model_type.lower()}_training_history.csv",
        index=False,
    )

    plt.figure(figsize=(9, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title(f"{model_type} Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"{model_type.lower()}_loss_curve.png",
        dpi=150,
    )
    plt.close()

    print(f"\n{model_type} VALIDATION RESULTS")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")

    return {
        "model": model_type,
        "validation_rmse": rmse,
        "validation_mae": mae,
        "epochs_trained": len(history.history["loss"]),
        "model_path": str(model_path.relative_to(ROOT)),
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("FLOWCAST — STAGE 6E SEQUENCE MODELLING")
    print("=" * 65)

    train, val = load_data()

    # Get the exact 40 feature columns from the frozen benchmark.
    benchmark = joblib.load(BENCHMARK_PATH)
    feature_columns = list(benchmark.feature_names_in_)

    print("\nBenchmark feature count:", len(feature_columns))

    # Verify that all features exist.
    for name, df in [("TRAIN", train), ("VALIDATION", val)]:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"{name} missing features: {missing}")

    # Fit preprocessing only on training data.
    print("\nFitting preprocessing on training data only...")

    preprocessor = build_preprocessor(feature_columns)

    X_train_rows = preprocessor.fit_transform(
        train[feature_columns]
    ).astype(np.float32)

    X_val_rows = preprocessor.transform(
        val[feature_columns]
    ).astype(np.float32)

    joblib.dump(
        preprocessor,
        OUTPUT_DIR / "sequence_preprocessor.joblib",
    )

    print("Transformed feature count:", X_train_rows.shape[1])

    # Build independent, gap-safe sequences for each split.
    print("\nBuilding gap-safe training sequences...")

    X_train, y_train = make_sequences(
        train, X_train_rows, SEQ_LEN
    )

    print("\nBuilding gap-safe validation sequences...")

    X_val, y_val = make_sequences(
        val, X_val_rows, SEQ_LEN
    )

    print("\nSEQUENCE DATA SUMMARY")
    print("Sequence length:", SEQ_LEN)
    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))
    print("Input shape:", X_train.shape)
    print("Training target shape:", y_train.shape)

    # Save sequence configuration.
    sequence_info = {
        "sequence_length": SEQ_LEN,
        "interval_minutes": INTERVAL_MINUTES,
        "prediction_horizon": "30 minutes",
        "feature_columns": feature_columns,
        "transformed_feature_count": int(X_train.shape[2]),
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_val)),
        "test_data_loaded": False,
        "preprocessor_fit_on": "training split only",
        "sequence_gap_handling": (
            "Sequences break whenever adjacent timestamps "
            "are not exactly 30 minutes apart."
        ),
    }

    with open(
        OUTPUT_DIR / "sequence_configuration.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(sequence_info, f, indent=4)

    # Train both sequence architectures.
    results = []

    for model_type in ["LSTM", "GRU"]:
        result = train_model(
            model_type,
            X_train,
            y_train,
            X_val,
            y_val,
        )
        results.append(result)

    results_df = pd.DataFrame(results)
    results_df["classical_validation_rmse"] = (
        CLASSICAL_VALIDATION_RMSE
    )
    results_df["beats_classical_validation"] = (
        results_df["validation_rmse"]
        < CLASSICAL_VALIDATION_RMSE
    )

    results_df.to_csv(
        OUTPUT_DIR / "sequence_model_comparison.csv",
        index=False,
    )

    best = results_df.loc[
        results_df["validation_rmse"].idxmin()
    ]

    report = {
        "stage": "6E",
        "status": "validation_comparison_completed",
        "sequence_length": SEQ_LEN,
        "prediction_horizon": "30 minutes",
        "classical_validation_rmse": CLASSICAL_VALIDATION_RMSE,
        "lstm_validation_rmse": float(
            results_df.loc[
                results_df["model"] == "LSTM",
                "validation_rmse",
            ].iloc[0]
        ),
        "gru_validation_rmse": float(
            results_df.loc[
                results_df["model"] == "GRU",
                "validation_rmse",
            ].iloc[0]
        ),
        "best_sequence_model": str(best["model"]),
        "best_sequence_validation_rmse": float(
            best["validation_rmse"]
        ),
        "beats_classical_on_validation": bool(
            best["beats_classical_validation"]
        ),
        "test_data_loaded": False,
        "test_data_used": False,
    }

    with open(
        OUTPUT_DIR / "sequence_model_report.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 65)
    print("STAGE 6E — VALIDATION COMPARISON")
    print("=" * 65)
    print(results_df.to_string(index=False))

    print("\nBest sequence model:", best["model"])
    print("Best validation RMSE:", round(best["validation_rmse"], 4))
    print("Classical validation RMSE:", CLASSICAL_VALIDATION_RMSE)

    if best["beats_classical_validation"]:
        print("Result: Sequence model beats the classical model on validation.")
    else:
        print("Result: Sequence model does not beat the classical model on validation.")

    print("\nArtifacts saved in:", OUTPUT_DIR)
    print("Test data was not loaded or accessed.")


if __name__ == "__main__":
    main()
