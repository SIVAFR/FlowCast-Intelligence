
from pathlib import Path
import json
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from numpy.lib.stride_tricks import sliding_window_view
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/model_ready/30min/train.csv"

BASELINE_FILE = (
    ROOT / "outputs/hybrid_v2_oof_baseline_01/"
    "hybrid_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs/congestion_gru_classifier_oof_01"

TARGET = "target_congestion_level_derived_30min"

LABEL_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

SEQ_LEN = 12
INTERVAL_MINUTES = 30

EPOCHS = 30
BATCH_SIZE = 256
SEED = 42

GRU_WEIGHTS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

NUMERIC_COLUMNS = [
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

CATEGORICAL_COLUMNS = [
    "road_id",
    "weather_station_id",
    "weather_condition",
    "congestion_level_derived",
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(feature_columns):

    numeric = [
        c for c in feature_columns
        if c in NUMERIC_COLUMNS
    ]

    categorical = [
        c for c in feature_columns
        if c in CATEGORICAL_COLUMNS
    ]

    missing = [
        c for c in feature_columns
        if c not in numeric + categorical
    ]

    if missing:
        raise ValueError(f"Unclassified features: {missing}")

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
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])


# ============================================================
# DIRECT FOUR-CLASS GRU
# ============================================================

def build_model(input_shape):

    regularizer = tf.keras.regularizers.l2(0.0001)

    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.GRU(
        64,
        kernel_regularizer=regularizer,
    )(inputs)

    x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        kernel_regularizer=regularizer,
    )(x)

    x = tf.keras.layers.Dropout(0.15)(x)

    outputs = tf.keras.layers.Dense(
        4,
        activation="softmax",
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# CHRONOLOGICAL CLASS WEIGHTS
# ============================================================

def make_class_weights(y):

    counts = np.bincount(
        y.astype(int),
        minlength=4,
    ).astype(float)

    if np.any(counts == 0):
        raise ValueError(
            f"A class is absent from fitting partition: {counts}"
        )

    # Square-root inverse frequency:
    # balances minority classes without extreme weighting.
    weights = np.sqrt(
        len(y) / (4.0 * counts)
    )

    weights /= weights.mean()

    return {
        int(i): float(weights[i])
        for i in range(4)
    }


# ============================================================
# GAP-SAFE SEQUENCE GENERATION
# ============================================================

def make_selected_sequences(
    df,
    transformed,
    requested_indices,
):

    requested = set(
        int(i) for i in requested_indices
    )

    sequences = []
    endpoints = []

    roads = df["road_id"].to_numpy()
    timestamps = df["timestamp"].to_numpy()

    for road in pd.unique(roads):

        road_indices = np.flatnonzero(
            roads == road
        )

        road_times = timestamps[road_indices]

        time_minutes = (
            road_times.astype("datetime64[m]")
            .astype(np.int64)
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

            if len(block) < SEQ_LEN:
                continue

            global_indices = road_indices[block]

            windows = sliding_window_view(
                transformed[global_indices],
                window_shape=SEQ_LEN,
                axis=0,
            ).transpose(0, 2, 1)

            block_endpoints = global_indices[
                SEQ_LEN - 1:
            ]

            selected_positions = [
                pos
                for pos, index in enumerate(block_endpoints)
                if int(index) in requested
            ]

            if not selected_positions:
                continue

            sequences.append(
                windows[selected_positions].astype(
                    np.float32
                )
            )

            endpoints.extend(
                block_endpoints[
                    selected_positions
                ].tolist()
            )

    if not sequences:
        raise RuntimeError("No valid sequences generated.")

    X = np.concatenate(sequences, axis=0)

    endpoints = np.asarray(
        endpoints,
        dtype=int,
    )

    order = np.argsort(endpoints)

    return X[order], endpoints[order]


# ============================================================
# METRICS
# ============================================================

def macro_f1(y_true, probabilities):

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    return float(
        f1_score(
            y_true,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0,
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FLOWCAST - DIRECT CONGESTION GRU CLASSIFIER OOF")
    print("=" * 75)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not BASELINE_FILE.exists():
        raise FileNotFoundError(BASELINE_FILE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    # --------------------------------------------------------
    # LOAD TRAINING DATA
    # --------------------------------------------------------

    df = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["timestamp"],
    )

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"]
    )

    df["source_row_index"] = np.arange(
        len(df)
    )

    labels = df[TARGET].map(LABEL_MAP)

    if labels.isna().any():
        raise ValueError("Unknown congestion labels.")

    df["actual_class"] = labels.astype(int)

    baseline = pd.read_csv(BASELINE_FILE)

    baseline["timestamp"] = pd.to_datetime(
        baseline["timestamp"]
    )

    baseline["target_timestamp"] = pd.to_datetime(
        baseline["target_timestamp"]
    )

    required = [
        "source_row_index",
        "timestamp",
        "target_timestamp",
        "road_id",
        "fold",
        "actual",
        "hybrid_p0",
        "hybrid_p1",
        "hybrid_p2",
        "hybrid_p3",
    ]

    missing = [
        c for c in required
        if c not in baseline.columns
    ]

    if missing:
        raise ValueError(
            f"Baseline missing columns: {missing}"
        )

    # Verify original row identity before sorting.
    source_indices = baseline[
        "source_row_index"
    ].to_numpy(dtype=int)

    original_rows = df.iloc[
        source_indices
    ].reset_index(drop=True)

    if not np.array_equal(
        original_rows["timestamp"].to_numpy(),
        baseline["timestamp"].to_numpy(),
    ):
        raise RuntimeError("Timestamp alignment failed.")

    if not np.array_equal(
        original_rows["actual_class"].to_numpy(),
        baseline["actual"].to_numpy(dtype=int),
    ):
        raise RuntimeError("Label alignment failed.")

    # --------------------------------------------------------
    # SORT CHRONOLOGICALLY BY ROAD
    # --------------------------------------------------------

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
        raise RuntimeError("Could not map baseline rows.")

    baseline["df_position"] = baseline[
        "df_position"
    ].astype(int)

    feature_columns = [
        c for c in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
        if c in df.columns
    ]

    # Preserve the same 40-feature benchmark schema.
    expected_features = 40

    if len(feature_columns) != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"found {len(feature_columns)}."
        )

    # Keep feature order consistent with the existing model.
    from catboost import CatBoostClassifier

    frozen_model_path = (
        ROOT / "outputs/catboost_final_attempt/models/30min/"
        "selected_best_model.cbm"
    )

    frozen_model = CatBoostClassifier()
    frozen_model.load_model(str(frozen_model_path))

    feature_columns = list(
        frozen_model.feature_names_
    )

    del frozen_model

    missing_features = [
        c for c in feature_columns
        if c not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    print("Training rows:", len(df))
    print("Existing hybrid OOF rows:", len(baseline))
    print("Features:", len(feature_columns))
    print("Validation accessed: NO")
    print("Test accessed: NO")

    # --------------------------------------------------------
    # FOUR CHRONOLOGICAL FOLDS
    # --------------------------------------------------------

    all_predictions = []

    for fold in sorted(baseline["fold"].unique()):

        print("\n" + "=" * 70)
        print(f"FOLD {fold}")
        print("=" * 70)

        fold_baseline = baseline[
            baseline["fold"] == fold
        ].copy()

        fold_start = fold_baseline[
            "timestamp"
        ].min()

        # Strict target-time purge.
        eligible = (
            df["target_timestamp"] < fold_start
        )

        eligible_indices = np.flatnonzero(
            eligible.to_numpy()
        )

        if len(eligible_indices) == 0:
            raise RuntimeError("No eligible training rows.")

        eligible_times = np.sort(
            df.iloc[eligible_indices][
                "target_timestamp"
            ].unique()
        )

        n_times = len(eligible_times)

        fit_cut = int(n_times * 0.80)
        early_cut = int(n_times * 0.90)

        fit_times = set(
            eligible_times[:fit_cut]
        )

        early_times = set(
            eligible_times[fit_cut:early_cut]
        )

        fit_indices = np.flatnonzero(
            df["target_timestamp"].isin(
                fit_times
            ).to_numpy()
        )

        early_indices = np.flatnonzero(
            df["target_timestamp"].isin(
                early_times
            ).to_numpy()
        )

        oof_indices = fold_baseline[
            "df_position"
        ].to_numpy(dtype=int)

        latest_training_target = df.iloc[
            eligible_indices
        ]["target_timestamp"].max()

        if not latest_training_target < fold_start:
            raise RuntimeError("Chronological purge failed.")

        print("Fold start:", fold_start)
        print("Eligible rows:", len(eligible_indices))
        print("Fit endpoints:", len(fit_indices))
        print("Early-stop endpoints:", len(early_indices))
        print("OOF endpoints:", len(oof_indices))

        # ----------------------------------------------------
        # FIT PREPROCESSOR ONLY ON FIT PARTITION
        # ----------------------------------------------------

        preprocessor = build_preprocessor(
            feature_columns
        )

        preprocessor.fit(
            df.iloc[fit_indices][feature_columns]
        )

        transformed = preprocessor.transform(
            df[feature_columns]
        )

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(
            transformed,
            dtype=np.float32,
        )

        requested = np.concatenate([
            fit_indices,
            early_indices,
            oof_indices,
        ])

        X_all, endpoint_indices = make_selected_sequences(
            df,
            transformed,
            requested,
        )

        sequence_lookup = {
            int(index): position
            for position, index in enumerate(
                endpoint_indices
            )
        }

        def select(indices):

            valid = [
                int(i) for i in indices
                if int(i) in sequence_lookup
            ]

            positions = [
                sequence_lookup[i]
                for i in valid
            ]

            return (
                X_all[positions],
                np.asarray(valid, dtype=int),
            )

        X_fit, fit_valid = select(fit_indices)
        X_early, early_valid = select(early_indices)
        X_oof, oof_valid = select(oof_indices)

        y_all = df["actual_class"].to_numpy(
            dtype=np.int32
        )

        y_fit = y_all[fit_valid]
        y_early = y_all[early_valid]

        if min(
            len(X_fit),
            len(X_early),
            len(X_oof),
        ) == 0:
            raise RuntimeError(
                f"Fold {fold}: missing sequences."
            )

        print("Fit sequences:", X_fit.shape)
        print("Early-stop sequences:", X_early.shape)
        print("OOF sequences:", X_oof.shape)

        class_weights = make_class_weights(
            y_fit
        )

        print("Training class distribution:",
              np.bincount(y_fit, minlength=4))
        print("Class weights:", class_weights)

        # ----------------------------------------------------
        # TRAIN FOLD-SPECIFIC CLASSIFIER
        # ----------------------------------------------------

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(
            SEED + int(fold)
        )

        model = build_model(
            (SEQ_LEN, X_fit.shape[2])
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
            X_fit,
            y_fit,
            validation_data=(X_early, y_early),
            class_weight=class_weights,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=False,
            callbacks=callbacks,
            verbose=1,
        )

        # ----------------------------------------------------
        # GENERATE OOF PROBABILITIES
        # ----------------------------------------------------

        probabilities = model.predict(
            X_oof,
            batch_size=BATCH_SIZE,
            verbose=0,
        )

        if probabilities.shape[1] != 4:
            raise RuntimeError("Expected four output probabilities.")

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite GRU probabilities.")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5,
        ):
            raise RuntimeError("Probabilities do not sum to one.")

        fold_frame = df.iloc[
            oof_valid
        ][
            [
                "source_row_index",
                "timestamp",
                "target_timestamp",
                "road_id",
                "actual_class",
            ]
        ].copy()

        fold_frame["fold"] = int(fold)

        for class_index in range(4):
            fold_frame[f"gru_p{class_index}"] = (
                probabilities[:, class_index]
            )

        fold_frame["gru_prediction"] = (
            probabilities.argmax(axis=1)
        )

        all_predictions.append(fold_frame)

        # Save only new fold artifacts.
        model.save(
            OUTPUT_DIR / f"gru_classifier_fold_{fold}.keras"
        )

        joblib.dump(
            preprocessor,
            OUTPUT_DIR / f"preprocessor_fold_{fold}.joblib",
        )

        pd.DataFrame(
            history.history
        ).to_csv(
            OUTPUT_DIR / f"history_fold_{fold}.csv",
            index=False,
        )

        print(
            "GRU standalone fold Macro-F1:",
            round(
                macro_f1(
                    y_all[oof_valid],
                    probabilities,
                ),
                6,
            ),
        )

        print(
            f"Fold {fold} completed with "
            f"{len(fold_frame):,} OOF predictions."
        )

    # ========================================================
    # ALIGN WITH COMPLETE EXISTING HYBRID
    # ========================================================

    gru_oof = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    if gru_oof["source_row_index"].duplicated().any():
        raise RuntimeError("Duplicate GRU OOF keys.")

    merged = baseline.merge(
        gru_oof,
        on=[
            "source_row_index",
            "timestamp",
            "target_timestamp",
            "road_id",
            "fold",
        ],
        how="inner",
        validate="one_to_one",
        suffixes=("_baseline", "_gru"),
    )

    if len(merged) != len(gru_oof):
        raise RuntimeError("OOF merge mismatch.")

    actual = merged["actual"].to_numpy(
        dtype=int
    )

    if not np.array_equal(
        actual,
        merged["actual_class"].to_numpy(dtype=int),
    ):
        raise RuntimeError("Actual labels mismatch.")

    hybrid = merged[
        ["hybrid_p0", "hybrid_p1", "hybrid_p2", "hybrid_p3"]
    ].to_numpy(dtype=float)

    gru = merged[
        ["gru_p0", "gru_p1", "gru_p2", "gru_p3"]
    ].to_numpy(dtype=float)

    # ========================================================
    # EVALUATE ON IDENTICAL ROWS ONLY
    # ========================================================

    results = []

    for fold in sorted(
        merged["fold"].unique()
    ):

        mask = (
            merged["fold"].to_numpy() == fold
        )

        baseline_score = macro_f1(
            actual[mask],
            hybrid[mask],
        )

        gru_score = macro_f1(
            actual[mask],
            gru[mask],
        )

        results.append({
            "fold": int(fold),
            "gru_weight": 1.0,
            "hybrid_weight": 0.0,
            "macro_f1": gru_score,
            "delta_vs_hybrid": gru_score - baseline_score,
            "model": "gru_only",
        })

        results.append({
            "fold": int(fold),
            "gru_weight": 0.0,
            "hybrid_weight": 1.0,
            "macro_f1": baseline_score,
            "delta_vs_hybrid": 0.0,
            "model": "hybrid_only",
        })

        for weight in GRU_WEIGHTS:

            combined = (
                (1.0 - weight) * hybrid[mask]
                + weight * gru[mask]
            )

            score = macro_f1(
                actual[mask],
                combined,
            )

            results.append({
                "fold": int(fold),
                "gru_weight": weight,
                "hybrid_weight": 1.0 - weight,
                "macro_f1": score,
                "delta_vs_hybrid": score - baseline_score,
                "model": "hybrid_gru_blend",
            })

    # Pooled matched OOF.
    pooled_baseline = macro_f1(
        actual,
        hybrid,
    )

    for weight in GRU_WEIGHTS:

        combined = (
            (1.0 - weight) * hybrid
            + weight * gru
        )

        score = macro_f1(
            actual,
            combined,
        )

        results.append({
            "fold": "POOLED",
            "gru_weight": weight,
            "hybrid_weight": 1.0 - weight,
            "macro_f1": score,
            "delta_vs_hybrid": score - pooled_baseline,
            "model": "pooled_hybrid_gru_blend",
        })

    results_df = pd.DataFrame(results)

    # ========================================================
    # SAVE
    # ========================================================

    gru_oof.to_csv(
        OUTPUT_DIR / "gru_classifier_oof_predictions.csv",
        index=False,
    )

    merged.to_csv(
        OUTPUT_DIR / "aligned_hybrid_gru_predictions.csv",
        index=False,
    )

    results_df.to_csv(
        OUTPUT_DIR / "blend_metrics.csv",
        index=False,
    )

    summary = {
        "experiment": "direct_congestion_gru_classifier_oof_v1",
        "data_scope": "training_only",
        "validation_accessed": False,
        "test_accessed": False,
        "frozen_models_modified": False,
        "existing_artifacts_modified": False,
        "existing_hybrid_modified": False,
        "objective": "direct_four_class_congestion_classification",
        "sequence_length": SEQ_LEN,
        "folds": [
            int(x) for x in sorted(
                merged["fold"].unique()
            )
        ],
        "baseline_original_oof_rows": int(len(baseline)),
        "matched_oof_rows": int(len(merged)),
        "gru_oof_rows": int(len(gru_oof)),
        "matched_row_coverage": float(
            len(merged) / len(baseline)
        ),
        "matched_baseline_pooled_macro_f1": pooled_baseline,
        "fold_baseline_macro_f1": {},
        "note": (
            "Exploratory training-only chronological OOF. "
            "Every reported blend comparison uses identical matched rows. "
            "Pooled OOF is not an independent final estimate."
        ),
    }

    for fold in sorted(
        merged["fold"].unique()
    ):

        mask = (
            merged["fold"].to_numpy() == fold
        )

        summary["fold_baseline_macro_f1"][str(int(fold))] = (
            macro_f1(
                actual[mask],
                hybrid[mask],
            )
        )

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 75)
    print("DIRECT CONGESTION GRU OOF COMPLETE")
    print("=" * 75)

    print("Matched OOF rows:", len(merged))
    print("Original hybrid OOF rows:", len(baseline))
    print("Matched baseline Macro-F1:", round(pooled_baseline, 6))

    print("\nBlend results:")
    print(results_df.to_string(index=False))

    print("\nOutput:", OUTPUT_DIR)
    print("Validation accessed: NO")
    print("Test accessed: NO")
    print("Frozen models modified: NO")
    print("Existing artifacts modified: NO")


if __name__ == "__main__":
    main()
