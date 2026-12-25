
from pathlib import Path
import json
import sys
import random

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import f1_score

# Import the original experiment's exact preprocessing and model functions.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import congestion_gru_classifier_oof as base


ROOT = base.ROOT
TRAIN_FILE = base.TRAIN_FILE
BASELINE_FILE = base.BASELINE_FILE

ORIGINAL_DIR = ROOT / "outputs/congestion_gru_classifier_oof_01"
SAVED_FOLD1_MODEL = ORIGINAL_DIR / "gru_classifier_fold_1.keras"

OUTPUT_DIR = ROOT / "outputs/congestion_gru_classifier_oof_recovery_01"


def macro_f1(y, probabilities):
    return float(f1_score(
        y,
        probabilities.argmax(axis=1),
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    ))


def prepare_data():
    df = pd.read_csv(TRAIN_FILE, parse_dates=["timestamp"])
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])
    df["source_row_index"] = np.arange(len(df))

    labels = df[base.TARGET].map(base.LABEL_MAP)
    if labels.isna().any():
        raise ValueError("Unknown congestion labels.")
    df["actual_class"] = labels.astype(int)

    baseline = pd.read_csv(BASELINE_FILE)
    baseline["timestamp"] = pd.to_datetime(baseline["timestamp"])
    baseline["target_timestamp"] = pd.to_datetime(
        baseline["target_timestamp"]
    )

    required = [
        "source_row_index", "timestamp", "target_timestamp",
        "road_id", "fold", "actual",
        "hybrid_p0", "hybrid_p1", "hybrid_p2", "hybrid_p3",
    ]
    missing = [c for c in required if c not in baseline.columns]
    if missing:
        raise ValueError(f"Baseline missing columns: {missing}")

    original = df.iloc[
        baseline["source_row_index"].to_numpy(dtype=int)
    ].reset_index(drop=True)

    if not np.array_equal(
        original["timestamp"].to_numpy(),
        baseline["timestamp"].to_numpy(),
    ):
        raise RuntimeError("Baseline timestamp alignment failed.")

    if not np.array_equal(
        original["actual_class"].to_numpy(),
        baseline["actual"].to_numpy(dtype=int),
    ):
        raise RuntimeError("Baseline label alignment failed.")

    df = df.sort_values(
        ["road_id", "timestamp"], kind="stable"
    ).reset_index(drop=True)

    row_lookup = {
        int(source): int(position)
        for position, source in enumerate(
            df["source_row_index"].to_numpy()
        )
    }

    baseline["df_position"] = baseline["source_row_index"].map(row_lookup)
    if baseline["df_position"].isna().any():
        raise RuntimeError("Could not map baseline rows.")

    baseline["df_position"] = baseline["df_position"].astype(int)

    from catboost import CatBoostClassifier

    frozen_path = (
        ROOT / "outputs/catboost_final_attempt/models/30min/"
        "selected_best_model.cbm"
    )
    frozen = CatBoostClassifier()
    frozen.load_model(str(frozen_path))
    feature_columns = list(frozen.feature_names_)
    del frozen

    missing_features = [c for c in feature_columns if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    return df, baseline, feature_columns


def fold_partitions(df, fold_baseline):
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
    oof_indices = fold_baseline["df_position"].to_numpy(dtype=int)

    if not (
        df.iloc[eligible_indices]["target_timestamp"].max() < fold_start
    ):
        raise RuntimeError("Chronological target-time purge failed.")

    return fit_indices, early_indices, oof_indices


def make_fold_sequences(df, feature_columns, fit_indices,
                        early_indices, oof_indices):

    preprocessor = base.build_preprocessor(feature_columns)

    # Fit preprocessing only on this fold's fitting partition.
    preprocessor.fit(df.iloc[fit_indices][feature_columns])

    transformed = preprocessor.transform(df[feature_columns])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=np.float32)

    requested = np.concatenate([
        fit_indices, early_indices, oof_indices
    ])

    X_all, endpoints = base.make_selected_sequences(
        df, transformed, requested
    )

    lookup = {
        int(index): position
        for position, index in enumerate(endpoints)
    }

    def select(indices):
        valid = np.asarray(
            [int(i) for i in indices if int(i) in lookup],
            dtype=int,
        )
        positions = [lookup[int(i)] for i in valid]
        return X_all[positions], valid

    X_fit, fit_valid = select(fit_indices)
    X_early, early_valid = select(early_indices)
    X_oof, oof_valid = select(oof_indices)

    if min(len(X_fit), len(X_early), len(X_oof)) == 0:
        raise RuntimeError("A fold has no valid sequences.")

    y = df["actual_class"].to_numpy(dtype=np.int32)

    return (
        preprocessor,
        X_fit, y[fit_valid],
        X_early, y[early_valid],
        X_oof, oof_valid, y,
    )


def main():
    print("=" * 72)
    print("FLOWCAST - CONGESTION GRU OOF RECOVERY")
    print("=" * 72)

    if not SAVED_FOLD1_MODEL.exists():
        raise FileNotFoundError(
            f"Saved Fold 1 model not found: {SAVED_FOLD1_MODEL}"
        )

    # Never overwrite a previous recovery attempt.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Recovery output already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    random.seed(base.SEED)
    np.random.seed(base.SEED)
    tf.keras.utils.set_random_seed(base.SEED)

    df, baseline, feature_columns = prepare_data()

    print("Training rows:", len(df))
    print("Baseline OOF rows:", len(baseline))
    print("Features:", len(feature_columns))
    print("Validation accessed: NO")
    print("Test accessed: NO")

    predictions = []

    for fold in sorted(baseline["fold"].unique()):
        print("\n" + "=" * 65)
        print(f"RECOVERY FOLD {fold}")
        print("=" * 65)

        fold_baseline = baseline[baseline["fold"] == fold].copy()

        fit_indices, early_indices, oof_indices = fold_partitions(
            df, fold_baseline
        )

        (
            preprocessor,
            X_fit, y_fit,
            X_early, y_early,
            X_oof, oof_valid, y_all,
        ) = make_fold_sequences(
            df, feature_columns,
            fit_indices, early_indices, oof_indices,
        )

        print("Fit sequences:", X_fit.shape)
        print("Early-stop sequences:", X_early.shape)
        print("OOF sequences:", X_oof.shape)

        if fold == 1:
            print("Reusing saved Fold 1 model. No retraining.")

            model = tf.keras.models.load_model(
                SAVED_FOLD1_MODEL,
                compile=False,
            )

            if tuple(model.input_shape[1:]) != tuple(X_oof.shape[1:]):
                raise RuntimeError(
                    "Recovered preprocessing does not match saved "
                    "Fold 1 model input shape."
                )

        else:
            print(f"Training Fold {fold}.")

            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(base.SEED + int(fold))

            model = base.build_model(
                (base.SEQ_LEN, X_fit.shape[2])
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

            model.fit(
                X_fit,
                y_fit,
                validation_data=(X_early, y_early),
                class_weight=base.make_class_weights(y_fit),
                epochs=base.EPOCHS,
                batch_size=base.BATCH_SIZE,
                shuffle=False,
                callbacks=callbacks,
                verbose=1,
            )

        probabilities = model.predict(
            X_oof,
            batch_size=base.BATCH_SIZE,
            verbose=0,
        )

        if probabilities.shape[1] != 4:
            raise RuntimeError("Expected four class probabilities.")
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite predictions.")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise RuntimeError("Probability rows do not sum to one.")

        frame = df.iloc[oof_valid][[
            "source_row_index", "timestamp",
            "target_timestamp", "road_id", "actual_class",
        ]].copy()

        frame["fold"] = int(fold)

        for class_index in range(4):
            frame[f"gru_p{class_index}"] = probabilities[:, class_index]

        frame["gru_prediction"] = probabilities.argmax(axis=1)
        predictions.append(frame)

        # Save recovery artifacts after every completed fold.
        model.save(OUTPUT_DIR / f"gru_classifier_fold_{fold}.keras")
        joblib.dump(
            preprocessor,
            OUTPUT_DIR / f"preprocessor_fold_{fold}.joblib",
        )
        frame.to_csv(
            OUTPUT_DIR / f"predictions_fold_{fold}.csv",
            index=False,
        )

        print(
            f"Fold {fold} standalone Macro-F1:",
            round(macro_f1(y_all[oof_valid], probabilities), 6),
        )
        print(f"Fold {fold} recovery checkpoint saved.")

        del model, preprocessor, probabilities

    gru_oof = pd.concat(predictions, ignore_index=True)

    if gru_oof["source_row_index"].duplicated().any():
        raise RuntimeError("Duplicate GRU OOF row keys.")

    merged = baseline.merge(
        gru_oof,
        on=[
            "source_row_index", "timestamp",
            "target_timestamp", "road_id", "fold",
        ],
        how="inner",
        validate="one_to_one",
        suffixes=("_baseline", "_gru"),
    )

    if len(merged) != len(gru_oof):
        raise RuntimeError("OOF alignment mismatch.")

    actual = merged["actual"].to_numpy(dtype=int)
    if not np.array_equal(
        actual, merged["actual_class"].to_numpy(dtype=int)
    ):
        raise RuntimeError("Actual labels mismatch after alignment.")

    hybrid = merged[
        ["hybrid_p0", "hybrid_p1", "hybrid_p2", "hybrid_p3"]
    ].to_numpy(dtype=float)

    gru = merged[
        ["gru_p0", "gru_p1", "gru_p2", "gru_p3"]
    ].to_numpy(dtype=float)

    results = []

    for fold in sorted(merged["fold"].unique()):
        mask = merged["fold"].to_numpy() == fold
        baseline_score = macro_f1(actual[mask], hybrid[mask])

        results.append({
            "fold": int(fold),
            "model": "hybrid_only",
            "gru_weight": 0.0,
            "macro_f1": baseline_score,
            "delta_vs_hybrid": 0.0,
        })

        results.append({
            "fold": int(fold),
            "model": "gru_only",
            "gru_weight": 1.0,
            "macro_f1": macro_f1(actual[mask], gru[mask]),
            "delta_vs_hybrid": (
                macro_f1(actual[mask], gru[mask]) - baseline_score
            ),
        })

        for weight in base.GRU_WEIGHTS:
            combined = (1.0 - weight) * hybrid[mask] + weight * gru[mask]
            score = macro_f1(actual[mask], combined)

            results.append({
                "fold": int(fold),
                "model": "hybrid_gru_blend",
                "gru_weight": weight,
                "macro_f1": score,
                "delta_vs_hybrid": score - baseline_score,
            })

    pooled_baseline = macro_f1(actual, hybrid)

    for weight in base.GRU_WEIGHTS:
        combined = (1.0 - weight) * hybrid + weight * gru
        score = macro_f1(actual, combined)

        results.append({
            "fold": "POOLED",
            "model": "pooled_hybrid_gru_blend",
            "gru_weight": weight,
            "macro_f1": score,
            "delta_vs_hybrid": score - pooled_baseline,
        })

    results_df = pd.DataFrame(results)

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
        "experiment": "direct_congestion_gru_classifier_oof_recovery",
        "data_scope": "training_only",
        "validation_accessed": False,
        "test_accessed": False,
        "frozen_models_modified": False,
        "original_experiment_modified": False,
        "fold_1_model_reused": True,
        "matched_oof_rows": int(len(merged)),
        "original_hybrid_oof_rows": int(len(baseline)),
        "matched_row_coverage": float(len(merged) / len(baseline)),
        "matched_baseline_pooled_macro_f1": pooled_baseline,
        "note": (
            "Exploratory chronological training-only OOF. "
            "All hybrid comparisons use identical matched rows. "
            "Pooled OOF is not an independent final estimate."
        ),
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 72)
    print("RECOVERY COMPLETE")
    print("=" * 72)
    print("Matched OOF rows:", len(merged))
    print("Original hybrid OOF rows:", len(baseline))
    print("Matched row coverage:", round(len(merged) / len(baseline), 4))
    print("Matched baseline Macro-F1:", round(pooled_baseline, 6))
    print("\nBlend metrics:")
    print(results_df.to_string(index=False))
    print("\nOutput:", OUTPUT_DIR)
    print("Original experiment preserved: YES")
    print("Frozen models modified: NO")
    print("Validation accessed: NO")
    print("Test accessed: NO")


if __name__ == "__main__":
    main()
