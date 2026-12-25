
from __future__ import annotations

import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
)
from xgboost import XGBClassifier


# ============================================================
# FLOWCAST - HYBRID V2 OOF BASELINE RECONSTRUCTION
# Training-only | Chronological | Target-time purged
#
# Original hybrid:
# CatBoost 60% + Ordinal XGBoost 40%
#
# Frozen artifacts: READ ONLY
# Validation: NEVER READ
# Test: NEVER READ
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "data/model_ready/30min/train.csv"
)

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

ORDINAL_DIR = (
    ROOT / "outputs/ordinal_congestion_v2/models"
)

OUTPUT_DIR = (
    ROOT / "outputs/hybrid_v2_oof_baseline_01"
)

TARGET = "target_congestion_level_derived_30min"
TIMESTAMP = "timestamp"
TARGET_TIMESTAMP = "target_timestamp"

CLASS_MAP = {
    "free-flow": 0,
    "moderate": 1,
    "heavy": 2,
    "severe": 3,
}

CLASS_NAMES = [
    "Free-flow",
    "Moderate",
    "Heavy",
    "Severe",
]

CLASSES = [0, 1, 2, 3]

N_FOLDS = 4
INITIAL_TRAIN_FRACTION = 0.40

CAT_WEIGHT = 0.60
ORDINAL_WEIGHT = 0.40

RANDOM_SEED = 42


# ============================================================
# UTILITIES
# ============================================================

def stop(message):
    raise RuntimeError(message)


def encode_target(series):
    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.replace(r"\s+", "-", regex=True)
    )

    encoded = normalized.map(CLASS_MAP)

    if encoded.isna().any():
        unknown = normalized[encoded.isna()].unique().tolist()
        stop(f"Unknown or missing target labels: {unknown}")

    return encoded.to_numpy(dtype=int)


def macro_f1(y, predictions):
    return float(
        f1_score(
            y,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
    )


def class_f1(y, predictions):
    values = f1_score(
        y,
        predictions,
        labels=CLASSES,
        average=None,
        zero_division=0,
    )

    return {
        CLASS_NAMES[i]: float(values[i])
        for i in range(4)
    }


def cumulative_to_class(q):
    # Enforce valid non-increasing cumulative probabilities.
    q = np.minimum.accumulate(q, axis=1)

    probabilities = np.column_stack([
        1.0 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])

    probabilities = np.clip(probabilities, 0.0, 1.0)

    probabilities /= np.maximum(
        probabilities.sum(axis=1, keepdims=True),
        1e-12,
    )

    return probabilities


# ============================================================
# LOAD MODEL CONFIGURATIONS - READ ONLY
# ============================================================

def load_configurations():

    if not CATBOOST_PATH.exists():
        stop(f"CatBoost model missing: {CATBOOST_PATH}")

    reference = CatBoostClassifier()
    reference.load_model(str(CATBOOST_PATH))

    cat_features = list(reference.feature_names_)

    if len(cat_features) != 40:
        stop(
            f"Expected 40 CatBoost features, "
            f"found {len(cat_features)}."
        )

    categorical_indices = list(
        reference.get_cat_feature_indices()
    )

    categorical_features = [
        cat_features[i]
        for i in categorical_indices
    ]

    all_params = reference.get_all_params()

    allowed_params = [
        "iterations",
        "depth",
        "learning_rate",
        "loss_function",
        "eval_metric",
        "l2_leaf_reg",
        "random_strength",
        "border_count",
        "bootstrap_type",
        "subsample",
        "rsm",
        "leaf_estimation_iterations",
        "leaf_estimation_method",
        "auto_class_weights",
        "one_hot_max_size",
        "max_ctr_complexity",
        "boosting_type",
        "grow_policy",
    ]

    cat_params = {
        key: all_params[key]
        for key in allowed_params
        if key in all_params and all_params[key] is not None
    }

    # Avoid conflicting derived parameters.
    cat_params.pop("class_weights", None)
    cat_params.pop("scale_pos_weight", None)

    cat_params.update({
        "random_seed": RANDOM_SEED,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": -1,
    })

    if "iterations" not in cat_params:
        stop("Could not recover CatBoost iterations.")

    preprocessor_path = (
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    preprocessor = joblib.load(preprocessor_path)

    ordinal_features = list(
        preprocessor.feature_names_in_
    )

    if len(ordinal_features) != 40:
        stop(
            f"Expected 40 ordinal features, "
            f"found {len(ordinal_features)}."
        )

    ordinal_models = []

    for threshold in [1, 2, 3]:

        path = (
            ORDINAL_DIR
            / f"ordinal_model_ge_{threshold}.joblib"
        )

        if not path.exists():
            stop(f"Ordinal model missing: {path}")

        model = joblib.load(path)

        if not isinstance(model, XGBClassifier):
            stop(
                f"Threshold {threshold} is not an XGBClassifier."
            )

        ordinal_models.append(model)

    if set(cat_features) != set(ordinal_features):
        stop(
            "CatBoost and ordinal feature sets differ. "
            "Do not continue without investigating."
        )

    print("\nMODEL CONFIGURATION")
    print("CatBoost features:", len(cat_features))
    print("CatBoost categorical features:", categorical_features)
    print("CatBoost iterations:", cat_params["iterations"])
    print("CatBoost depth:", cat_params["depth"])
    print("Ordinal features:", len(ordinal_features))

    for threshold, model in zip([1, 2, 3], ordinal_models):
        print(
            f"Ordinal >= {threshold}: "
            f"{model.get_params().get('n_estimators')} estimators"
        )

    return (
        cat_features,
        categorical_features,
        cat_params,
        ordinal_features,
        preprocessor,
        ordinal_models,
    )


# ============================================================
# TRAINING DATA
# ============================================================

def load_training_data(features):

    if not TRAIN_PATH.exists():
        stop(f"Training CSV missing: {TRAIN_PATH}")

    print("\nLoading training CSV only...")

    df = pd.read_csv(TRAIN_PATH)

    required = [
        TIMESTAMP,
        TARGET_TIMESTAMP,
        TARGET,
        "road_id",
        "hour",
    ]

    missing = [
        column for column in required + features
        if column not in df.columns
    ]

    if missing:
        stop(f"Missing required columns: {missing}")

    df["source_row_index"] = np.arange(len(df))

    df[TIMESTAMP] = pd.to_datetime(
        df[TIMESTAMP],
        errors="raise",
    )

    df[TARGET_TIMESTAMP] = pd.to_datetime(
        df[TARGET_TIMESTAMP],
        errors="raise",
    )

    if df[[TIMESTAMP, TARGET_TIMESTAMP]].isna().any().any():
        stop("Missing timestamp values detected.")

    df["actual"] = encode_target(df[TARGET])

    df = (
        df.sort_values(TIMESTAMP, kind="mergesort")
        .reset_index(drop=True)
    )

    print("Training rows:", f"{len(df):,}")
    print("Features:", len(features))
    print("Timestamp range:")
    print(df[TIMESTAMP].min(), "to", df[TIMESTAMP].max())

    return df


# ============================================================
# CHRONOLOGICAL FOLDS
# ============================================================

def build_folds(df):

    unique_timestamps = np.array(
        sorted(df[TIMESTAMP].unique())
    )

    initial_count = int(
        len(unique_timestamps) * INITIAL_TRAIN_FRACTION
    )

    remaining = unique_timestamps[initial_count:]

    blocks = np.array_split(remaining, N_FOLDS)

    folds = []

    for block in blocks:

        if len(block) == 0:
            stop("An OOF fold is empty.")

        folds.append((
            pd.Timestamp(block[0]),
            pd.Timestamp(block[-1]),
        ))

    return folds


def make_fold_data(df, fold_start, fold_end):

    test_mask = (
        (df[TIMESTAMP] >= fold_start)
        & (df[TIMESTAMP] <= fold_end)
    )

    # Strict target-time purge.
    train_mask = (
        df[TARGET_TIMESTAMP] < fold_start
    )

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    if train_df.empty or test_df.empty:
        stop("Empty fold partition.")

    latest_target = train_df[TARGET_TIMESTAMP].max()
    earliest_oof = test_df[TIMESTAMP].min()

    if latest_target >= earliest_oof:
        stop("Target timestamp leakage detected.")

    if train_df[TIMESTAMP].max() >= earliest_oof:
        stop("Chronological training boundary violation.")

    return train_df, test_df


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_catboost_features(
    df,
    feature_names,
    categorical_features,
):

    X = df[feature_names].copy()

    for column in categorical_features:
        X[column] = (
            X[column]
            .where(X[column].notna(), "__MISSING__")
            .astype(str)
        )

    categorical_indices = [
        i for i, name in enumerate(feature_names)
        if name in categorical_features
    ]

    return X, categorical_indices


# ============================================================
# FOLD TRAINING
# ============================================================

def train_catboost_fold(
    train_df,
    test_df,
    y_train,
    features,
    categorical_features,
    params,
):

    X_train, cat_indices = prepare_catboost_features(
        train_df,
        features,
        categorical_features,
    )

    X_test, _ = prepare_catboost_features(
        test_df,
        features,
        categorical_features,
    )

    model = CatBoostClassifier(**params)

    model.fit(
        X_train,
        y_train,
        cat_features=cat_indices,
        verbose=False,
    )

    raw = model.predict_proba(X_test)

    probabilities = np.zeros(
        (len(test_df), 4),
        dtype=float,
    )

    for column, class_id in enumerate(model.classes_):
        probabilities[:, int(class_id)] = raw[:, column]

    del model
    gc.collect()

    return probabilities


def train_ordinal_fold(
    train_df,
    test_df,
    y_train,
    features,
    preprocessor_template,
    model_templates,
):

    X_train = train_df[features].copy()
    X_test = test_df[features].copy()

    # Critical: fit preprocessing on this fold's training rows only.
    preprocessor = clone(preprocessor_template)

    transformed_train = preprocessor.fit_transform(X_train)
    transformed_test = preprocessor.transform(X_test)

    cumulative_probabilities = []

    for threshold, template in zip(
        [1, 2, 3],
        model_templates,
    ):

        binary_target = (
            y_train >= threshold
        ).astype(int)

        if len(np.unique(binary_target)) != 2:
            stop(
                f"Fold lacks both classes for ordinal threshold "
                f">= {threshold}."
            )

        # Clone the saved estimator configuration.
        model = clone(template)

        model.fit(
            transformed_train,
            binary_target,
        )

        raw = model.predict_proba(transformed_test)

        positive_index = list(model.classes_).index(1)

        probability = raw[:, positive_index]

        cumulative_probabilities.append(probability)

        del model
        gc.collect()

    q = np.column_stack(cumulative_probabilities)

    probabilities = cumulative_to_class(q)

    del preprocessor
    gc.collect()

    return probabilities


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("FLOWCAST - HYBRID V2 OOF BASELINE RECONSTRUCTION")
    print("=" * 76)

    print("Data scope: TRAINING CSV ONLY")
    print("Validation: NOT READ")
    print("Test: NOT READ")
    print("Frozen models: READ ONLY")
    print("Original hybrid: NOT MODIFIED")

    if OUTPUT_DIR.exists():
        stop(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Rename it or choose a fresh experiment directory. "
            "Existing results will not be overwritten."
        )

    (
        cat_features,
        categorical_features,
        cat_params,
        ordinal_features,
        preprocessor_template,
        ordinal_templates,
    ) = load_configurations()

    df = load_training_data(
        cat_features
    )

    y_all = df["actual"].to_numpy(dtype=int)

    folds = build_folds(df)

    print("\nChronological folds:", len(folds))
    print("Initial training fraction:", INITIAL_TRAIN_FRACTION)
    print("Purge: target_timestamp < OOF start")
    print(
        f"Hybrid blend: CatBoost {CAT_WEIGHT:.0%} + "
        f"Ordinal XGBoost {ORDINAL_WEIGHT:.0%}"
    )

    records = []
    fold_reports = []

    # --------------------------------------------------------
    # OOF GENERATION
    # --------------------------------------------------------

    for fold_number, (fold_start, fold_end) in enumerate(
        folds,
        start=1,
    ):

        print("\n" + "=" * 76)
        print(f"FOLD {fold_number}/{N_FOLDS}")
        print("=" * 76)

        train_df, test_df = make_fold_data(
            df,
            fold_start,
            fold_end,
        )

        y_train = train_df["actual"].to_numpy(dtype=int)
        y_test = test_df["actual"].to_numpy(dtype=int)

        if set(np.unique(y_train)) != set(CLASSES):
            stop(
                f"Fold {fold_number} training partition "
                "does not contain all four classes."
            )

        print("Training rows:", f"{len(train_df):,}")
        print("OOF rows:", f"{len(test_df):,}")
        print("Training end:", train_df[TIMESTAMP].max())
        print("OOF start:", fold_start)
        print("OOF end:", fold_end)
        print(
            "Latest training target:",
            train_df[TARGET_TIMESTAMP].max(),
        )

        # CatBoost probabilities.
        print("\nTraining fold CatBoost...")

        cat_probs = train_catboost_fold(
            train_df,
            test_df,
            y_train,
            cat_features,
            categorical_features,
            cat_params,
        )

        # Ordinal XGBoost probabilities.
        print("\nTraining fold ordinal XGBoost...")

        ordinal_probs = train_ordinal_fold(
            train_df,
            test_df,
            y_train,
            ordinal_features,
            preprocessor_template,
            ordinal_templates,
        )

        # Original 60:40 probability blend.
        hybrid_probs = (
            CAT_WEIGHT * cat_probs
            + ORDINAL_WEIGHT * ordinal_probs
        )

        hybrid_predictions = np.argmax(
            hybrid_probs,
            axis=1,
        )

        cat_predictions = np.argmax(cat_probs, axis=1)
        ordinal_predictions = np.argmax(ordinal_probs, axis=1)

        cat_score = macro_f1(y_test, cat_predictions)
        ordinal_score = macro_f1(y_test, ordinal_predictions)
        hybrid_score = macro_f1(y_test, hybrid_predictions)

        fold_reports.append({
            "fold": fold_number,
            "training_rows": int(len(train_df)),
            "oof_rows": int(len(test_df)),
            "training_end": str(train_df[TIMESTAMP].max()),
            "latest_training_target": str(
                train_df[TARGET_TIMESTAMP].max()
            ),
            "oof_start": str(fold_start),
            "oof_end": str(fold_end),
            "catboost_macro_f1": cat_score,
            "ordinal_macro_f1": ordinal_score,
            "hybrid_macro_f1": hybrid_score,
            "hybrid_class_f1": class_f1(
                y_test,
                hybrid_predictions,
            ),
        })

        print("\nFOLD RESULTS")
        print("CatBoost:", f"{cat_score:.6f}")
        print("Ordinal:", f"{ordinal_score:.6f}")
        print("Hybrid 60:40:", f"{hybrid_score:.6f}")

        # Save complete keyed OOF predictions.
        for i in range(len(test_df)):

            row = {
                "source_row_index": int(
                    test_df.iloc[i]["source_row_index"]
                ),
                "timestamp": str(test_df.iloc[i][TIMESTAMP]),
                "target_timestamp": str(
                    test_df.iloc[i][TARGET_TIMESTAMP]
                ),
                "road_id": str(test_df.iloc[i]["road_id"]),
                "hour": int(test_df.iloc[i]["hour"]),
                "fold": fold_number,
                "actual": int(y_test[i]),
                "catboost_prediction": int(cat_predictions[i]),
                "ordinal_prediction": int(ordinal_predictions[i]),
                "hybrid_prediction": int(hybrid_predictions[i]),
                "catboost_correct": bool(
                    cat_predictions[i] == y_test[i]
                ),
                "ordinal_correct": bool(
                    ordinal_predictions[i] == y_test[i]
                ),
                "hybrid_correct": bool(
                    hybrid_predictions[i] == y_test[i]
                ),
            }

            for class_id in CLASSES:
                row[f"cat_p{class_id}"] = float(
                    cat_probs[i, class_id]
                )
                row[f"ordinal_p{class_id}"] = float(
                    ordinal_probs[i, class_id]
                )
                row[f"hybrid_p{class_id}"] = float(
                    hybrid_probs[i, class_id]
                )

            records.append(row)

        del cat_probs, ordinal_probs, hybrid_probs
        del train_df, test_df
        gc.collect()

    # --------------------------------------------------------
    # POOLED OOF RESULTS
    # --------------------------------------------------------

    oof = pd.DataFrame(records)

    if oof.empty:
        stop("No OOF predictions generated.")

    if oof["source_row_index"].duplicated().any():
        stop("Duplicate source rows detected in OOF predictions.")

    y = oof["actual"].to_numpy(dtype=int)

    cat_pred = oof["catboost_prediction"].to_numpy(dtype=int)
    ordinal_pred = oof["ordinal_prediction"].to_numpy(dtype=int)
    hybrid_pred = oof["hybrid_prediction"].to_numpy(dtype=int)

    cat_score = macro_f1(y, cat_pred)
    ordinal_score = macro_f1(y, ordinal_pred)
    hybrid_score = macro_f1(y, hybrid_pred)

    cat_correct = cat_pred == y
    ordinal_correct = ordinal_pred == y
    hybrid_correct = hybrid_pred == y

    complementarity = {
        "both_components_correct": int(
            np.sum(cat_correct & ordinal_correct)
        ),
        "both_components_wrong": int(
            np.sum(~cat_correct & ~ordinal_correct)
        ),
        "catboost_only_correct": int(
            np.sum(cat_correct & ~ordinal_correct)
        ),
        "ordinal_only_correct": int(
            np.sum(~cat_correct & ordinal_correct)
        ),
        "hybrid_correct": int(np.sum(hybrid_correct)),
        "hybrid_wrong": int(np.sum(~hybrid_correct)),
        "prediction_agreement": float(
            np.mean(cat_pred == ordinal_pred)
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    oof.to_csv(
        OUTPUT_DIR / "hybrid_oof_predictions.csv",
        index=False,
    )

    fold_df = pd.DataFrame(fold_reports)

    fold_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        confusion_matrix(
            y,
            hybrid_pred,
            labels=CLASSES,
        ),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "hybrid_confusion_matrix.csv"
    )

    pd.DataFrame(
        confusion_matrix(
            y,
            cat_pred,
            labels=CLASSES,
        ),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "catboost_confusion_matrix.csv"
    )

    pd.DataFrame(
        confusion_matrix(
            y,
            ordinal_pred,
            labels=CLASSES,
        ),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "ordinal_confusion_matrix.csv"
    )

    summary = {
        "experiment": "hybrid_v2_chronological_oof_baseline",
        "data_scope": "training_only",
        "validation_accessed": False,
        "test_accessed": False,
        "frozen_models_modified": False,
        "existing_artifacts_modified": False,
        "fold_count": N_FOLDS,
        "initial_train_fraction": INITIAL_TRAIN_FRACTION,
        "purge": "target_timestamp < OOF start",
        "catboost_weight": CAT_WEIGHT,
        "ordinal_weight": ORDINAL_WEIGHT,
        "oof_rows": int(len(oof)),
        "warmup_rows": int(len(df) - len(oof)),
        "catboost_macro_f1": cat_score,
        "ordinal_macro_f1": ordinal_score,
        "hybrid_macro_f1": hybrid_score,
        "catboost_class_f1": class_f1(y, cat_pred),
        "ordinal_class_f1": class_f1(y, ordinal_pred),
        "hybrid_class_f1": class_f1(y, hybrid_pred),
        "complementarity": complementarity,
        "folds": fold_reports,
        "note": (
            "Training-only chronological OOF reconstruction. "
            "This is not the frozen hybrid validation score."
        ),
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("POOLED CHRONOLOGICAL OOF RESULTS")
    print("=" * 76)

    print("OOF rows:", f"{len(oof):,}")
    print("Warm-up rows:", f"{len(df) - len(oof):,}")

    print("\nMODEL COMPARISON")
    print("CatBoost:", f"{cat_score:.6f}")
    print("Ordinal XGBoost:", f"{ordinal_score:.6f}")
    print("Hybrid 60:40:", f"{hybrid_score:.6f}")

    print("\nHYBRID CLASS F1")
    for name, score in class_f1(y, hybrid_pred).items():
        print(f"{name:<12}: {score:.6f}")

    print("\nPREDICTION COMPLEMENTARITY")
    for key, value in complementarity.items():
        print(f"{key}: {value}")

    print("\nFOLD COMPARISON")
    print(fold_df.to_string(index=False))

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nVALIDATION NOT READ.")
    print("TEST NOT READ.")
    print("FROZEN MODELS NOT MODIFIED.")
    print("EXISTING ARTIFACTS NOT MODIFIED.")


if __name__ == "__main__":
    main()
