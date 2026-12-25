import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from numpy.lib.stride_tricks import sliding_window_view
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VAL_PATH = ROOT / "data/model_ready/30min/validation.csv"

BENCHMARK_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_traffic_volume_30min.joblib"
)

AUGMENTATION_PATH = (
    ROOT / "data/processed/augmentation/"
    "probe_historical_profile_features.csv"
)

OUTPUT_DIR = ROOT / "outputs/experiments/probe_augmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_traffic_volume_30min"

SEQ_LEN = 12
INTERVAL_MINUTES = 30

EPOCHS = 30
BATCH_SIZE = 256
RANDOM_SEED = 42

EXTERNAL_FEATURES = [
    "probe_hist_mean",
    "probe_hist_std",
    "probe_hist_peak_hour",
    "probe_hist_night_mean",
    "probe_hist_morning_peak_mean",
    "probe_hist_evening_peak_mean",
    "probe_hist_day_mean",
]

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# =========================================================
# DATA LOADING
# =========================================================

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

    augmentation = pd.read_csv(AUGMENTATION_PATH)

    # Conservative spatial matching:
    # only roads within 150m are considered acceptable.
    augmentation = augmentation[
        augmentation["probe_match_distance_m"] <= 150
    ].copy()

    augmentation = augmentation[
        ["road_id"] + EXTERNAL_FEATURES
    ]

    print(
        f"Accepted external road profiles: "
        f"{augmentation['road_id'].nunique()}"
    )

    train = train.merge(
        augmentation,
        on="road_id",
        how="left",
        validate="many_to_one",
    )

    val = val.merge(
        augmentation,
        on="road_id",
        how="left",
        validate="many_to_one",
    )

    print("\nData summary")

    for name, df in [("TRAIN", train), ("VALIDATION", val)]:

        print(
            f"{name}: {len(df):,} rows | "
            f"{df['road_id'].nunique()} roads | "
            f"{df['timestamp'].min()} to "
            f"{df['timestamp'].max()}"
        )

        if df[TARGET].isna().any():
            raise ValueError(
                f"{name}: target contains missing values"
            )

    return train, val


# =========================================================
# PREPROCESSING
# =========================================================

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

    numeric_columns += EXTERNAL_FEATURES

    categorical_columns = [
        "road_id",
        "weather_station_id",
        "weather_condition",
        "congestion_level_derived",
    ]

    numeric_columns = [
        c for c in feature_columns
        if c in numeric_columns
    ]

    categorical_columns = [
        c for c in feature_columns
        if c in categorical_columns
    ]

    classified = numeric_columns + categorical_columns

    missing = [
        c for c in feature_columns
        if c not in classified
    ]

    if missing:
        raise ValueError(
            f"Unclassified features: {missing}"
        )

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


# =========================================================
# GAP-SAFE SEQUENCES
# =========================================================

def make_sequences(df, transformed_features, sequence_length):

    X_sequences = []
    y_sequences = []

    road_values = df["road_id"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    targets = df[TARGET].to_numpy(dtype=np.float32)

    for road in pd.unique(road_values):

        road_indices = np.flatnonzero(
            road_values == road
        )

        road_times = timestamps[road_indices]
        road_X = transformed_features[road_indices]
        road_y = targets[road_indices]

        time_minutes = (
            road_times.astype("datetime64[m]")
            .astype(np.int64)
        )

        gaps = np.diff(time_minutes)

        boundaries = (
            np.where(gaps != INTERVAL_MINUTES)[0] + 1
        )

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

            X_sequences.append(
                windows.astype(np.float32)
            )

            y_sequences.append(
                labels.astype(np.float32)
            )

    if not X_sequences:
        raise ValueError(
            "No valid sequences generated."
        )

    return (
        np.concatenate(X_sequences, axis=0),
        np.concatenate(y_sequences, axis=0),
    )


# =========================================================
# GRU MODEL
# =========================================================

def build_gru(input_shape):

    regularizer = tf.keras.regularizers.l2(0.0001)

    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.GRU(
        64,
        kernel_regularizer=regularizer,
    )(inputs)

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
            tf.keras.metrics.RootMeanSquaredError(
                name="rmse"
            )
        ],
    )

    return model


# =========================================================
# EXPERIMENT RUNNER
# =========================================================

def run_experiment(name, train, val, feature_columns):

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {name}")
    print("=" * 70)

    preprocessor = build_preprocessor(feature_columns)

    # Fit exclusively on training data.
    X_train_rows = preprocessor.fit_transform(
        train[feature_columns]
    ).astype(np.float32)

    X_val_rows = preprocessor.transform(
        val[feature_columns]
    ).astype(np.float32)

    X_train, y_train = make_sequences(
        train,
        X_train_rows,
        SEQ_LEN,
    )

    X_val, y_val = make_sequences(
        val,
        X_val_rows,
        SEQ_LEN,
    )

    print("\nSequence summary")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    tf.keras.backend.clear_session()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    model = build_gru(
        (X_train.shape[1], X_train.shape[2])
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

    rmse = float(
        np.sqrt(mean_squared_error(y_val, predictions))
    )

    mae = float(
        mean_absolute_error(y_val, predictions)
    )

    result = {
        "experiment": name,
        "feature_count": len(feature_columns),
        "transformed_feature_count": X_train.shape[2],
        "training_sequences": len(X_train),
        "validation_sequences": len(X_val),
        "validation_rmse": rmse,
        "validation_mae": mae,
        "epochs_trained": len(history.history["loss"]),
    }

    experiment_dir = OUTPUT_DIR / name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    model.save(
        experiment_dir / "gru_model.keras"
    )

    joblib.dump(
        preprocessor,
        experiment_dir / "preprocessor.joblib",
    )

    pd.DataFrame(history.history).to_csv(
        experiment_dir / "training_history.csv",
        index=False,
    )

    pd.DataFrame({
        "actual": y_val,
        "prediction": predictions,
        "error": predictions - y_val,
    }).to_csv(
        experiment_dir / "validation_predictions.csv",
        index=False,
    )

    with open(
        experiment_dir / "result.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(result, f, indent=4)

    print("\nRESULT")
    print("RMSE:", round(rmse, 4))
    print("MAE:", round(mae, 4))

    return result


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("FLOWCAST — EXTERNAL PROBE AUGMENTATION EXPERIMENT")
    print("=" * 70)

    print("\nTest data will NOT be loaded.")
    print("Frozen artifacts will NOT be modified.")

    train, val = load_data()

    benchmark = joblib.load(
        BENCHMARK_PATH
    )

    baseline_features = list(
        benchmark.feature_names_in_
    )

    augmented_features = (
        baseline_features + EXTERNAL_FEATURES
    )

    # =====================================================
    # EXPERIMENT 1 — BASELINE
    # =====================================================

    baseline_result = run_experiment(
        "baseline_40_features",
        train,
        val,
        baseline_features,
    )

    # =====================================================
    # EXPERIMENT 2 — AUGMENTED
    # =====================================================

    augmented_result = run_experiment(
        "probe_augmented_47_features",
        train,
        val,
        augmented_features,
    )

    # =====================================================
    # COMPARISON
    # =====================================================

    results = pd.DataFrame([
        baseline_result,
        augmented_result,
    ])

    results["rmse_change"] = (
        results["validation_rmse"]
        - baseline_result["validation_rmse"]
    )

    results["rmse_improvement_pct"] = (
        (
            baseline_result["validation_rmse"]
            - results["validation_rmse"]
        )
        / baseline_result["validation_rmse"]
        * 100
    )

    results["mae_improvement_pct"] = (
        (
            baseline_result["validation_mae"]
            - results["validation_mae"]
        )
        / baseline_result["validation_mae"]
        * 100
    )

    results.to_csv(
        OUTPUT_DIR / "experiment_comparison.csv",
        index=False,
    )

    report = {
        "experiment": "external_probe_profile_augmentation",
        "test_data_used": False,
        "frozen_artifacts_modified": False,
        "baseline": baseline_result,
        "augmented": augmented_result,
        "rmse_improvement_percent": float(
            results.iloc[1]["rmse_improvement_pct"]
        ),
        "mae_improvement_percent": float(
            results.iloc[1]["mae_improvement_pct"]
        ),
    }

    with open(
        OUTPUT_DIR / "experiment_report.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(report, f, indent=4)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    print(
        results[
            [
                "experiment",
                "validation_rmse",
                "validation_mae",
                "rmse_improvement_pct",
                "mae_improvement_pct",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved in:")
    print(OUTPUT_DIR)

    print("\nTest data was never accessed.")


if __name__ == "__main__":
    main()