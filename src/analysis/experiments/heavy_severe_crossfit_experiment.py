
from __future__ import annotations

import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


# ============================================================
# FLOWCAST - HEAVY/SEVERE CHRONOLOGICAL CROSSFIT EXPERIMENT
#
# Threshold selection: training-only cross-fitted OOF
# Final specialist training: training CSV only
# Validation: one final evaluation
# Test: never read
# Existing models: read only
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

OOF_PATH = (
    ROOT / "outputs/hybrid_v2_oof_baseline_01/"
    "hybrid_oof_predictions.csv"
)

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

ORDINAL_DIR = ROOT / "outputs/ordinal_congestion_v2/models"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_congestion_30min.joblib"
)

OUTPUT_DIR = ROOT / "outputs/heavy_severe_crossfit_experiment_01"

TARGET = "target_congestion_level_derived_30min"
TIMESTAMP = "timestamp"
TARGET_TIMESTAMP = "target_timestamp"

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]
CLASSES = [0, 1, 2, 3]

CLASS_MAP = {
    "free-flow": 0,
    "moderate": 1,
    "heavy": 2,
    "severe": 3,
}

# Specialist configuration. Fixed iterations: no validation
# early stopping or validation-based model selection.
SPECIALIST_PARAMS = {
    "iterations": 1800,
    "learning_rate": 0.03,
    "depth": 7,
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "l2_leaf_reg": 5,
    "random_strength": 0.5,
    "random_seed": 42,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": -1,
}

# Cross-fitting configuration.
INITIAL_TRAIN_FRACTION = 0.40
N_CROSSFIT_FOLDS = 4

# Thresholds are selected exclusively from cross-fitted OOF rows.
THRESHOLDS = np.round(
    np.arange(0.30, 0.701, 0.01),
    2,
)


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


def macro_f1(y_true, predictions):
    return float(
        f1_score(
            y_true,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
    )


def cumulative_to_class(q):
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


def prepare_catboost_features(data, feature_names, cat_indices):
    missing = set(feature_names) - set(data.columns)

    if missing:
        stop(f"Missing CatBoost features: {sorted(missing)}")

    X = data[feature_names].copy()

    for index in cat_indices:
        column = feature_names[index]

        X[column] = (
            X[column]
            .where(X[column].notna(), "__MISSING__")
            .astype(str)
        )

    return X


def shift_severe_probability(probability, threshold):
    """
    Shift specialist probabilities so that an original probability
    equal to threshold maps to 0.5.

    This changes the Heavy/Severe division while preserving the
    combined Heavy + Severe probability mass.
    """
    probability = np.clip(probability, 1e-8, 1.0 - 1e-8)

    numerator = probability * (1.0 - threshold)

    denominator = (
        numerator
        + (1.0 - probability) * threshold
    )

    return numerator / np.maximum(denominator, 1e-12)


def redistribute_probabilities(base_probabilities, severe_probability):
    adjusted = base_probabilities.copy()

    heavy_severe_mass = (
        base_probabilities[:, 2]
        + base_probabilities[:, 3]
    )

    adjusted[:, 2] = (
        heavy_severe_mass * (1.0 - severe_probability)
    )

    adjusted[:, 3] = (
        heavy_severe_mass * severe_probability
    )

    return adjusted


def create_specialist():
    return CatBoostClassifier(**SPECIALIST_PARAMS)


# ============================================================
# LOAD AND VERIFY INPUTS
# ============================================================

def load_inputs():

    required_paths = [
        TRAIN_PATH,
        VALIDATION_PATH,
        OOF_PATH,
        CATBOOST_PATH,
        ORDINAL_DIR / "ordinal_preprocessor.joblib",
        BASE_MODEL_PATH,
    ]

    required_paths.extend(
        ORDINAL_DIR / f"ordinal_model_ge_{i}.joblib"
        for i in [1, 2, 3]
    )

    missing = [str(p) for p in required_paths if not p.exists()]

    if missing:
        stop("Missing required files:\n" + "\n".join(missing))

    if OUTPUT_DIR.exists():
        stop(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Nothing will be overwritten."
        )

    print("Loading training, OOF and validation data...")

    train = pd.read_csv(TRAIN_PATH)
    oof = pd.read_csv(OOF_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    required_oof_columns = [
        "source_row_index",
        "timestamp",
        "target_timestamp",
        "actual",
    ] + [f"hybrid_p{i}" for i in CLASSES]

    missing_oof = [
        c for c in required_oof_columns
        if c not in oof.columns
    ]

    if missing_oof:
        stop(f"Missing OOF columns: {missing_oof}")

    train[TIMESTAMP] = pd.to_datetime(
        train[TIMESTAMP], errors="raise"
    )
    train[TARGET_TIMESTAMP] = pd.to_datetime(
        train[TARGET_TIMESTAMP], errors="raise"
    )

    oof[TIMESTAMP] = pd.to_datetime(
        oof[TIMESTAMP], errors="raise"
    )
    oof[TARGET_TIMESTAMP] = pd.to_datetime(
        oof[TARGET_TIMESTAMP], errors="raise"
    )

    validation[TIMESTAMP] = pd.to_datetime(
        validation[TIMESTAMP], errors="raise"
    )

    train_y = encode_target(train[TARGET])
    validation_y = encode_target(validation[TARGET])

    # Verify that the saved OOF rows still match the source training CSV.
    source_indices = oof["source_row_index"].to_numpy(dtype=int)

    if (
        source_indices.min() < 0
        or source_indices.max() >= len(train)
    ):
        stop("OOF source_row_index is outside the training CSV.")

    source_rows = train.iloc[source_indices].reset_index(drop=True)

    source_y = train_y[source_indices]

    if not np.array_equal(source_y, oof["actual"].to_numpy(dtype=int)):
        stop("OOF labels do not match their original training rows.")

    if not np.array_equal(
        source_rows[TIMESTAMP].to_numpy(),
        oof[TIMESTAMP].to_numpy(),
    ):
        stop("OOF timestamps do not match their source training rows.")

    if not np.array_equal(
        source_rows[TARGET_TIMESTAMP].to_numpy(),
        oof[TARGET_TIMESTAMP].to_numpy(),
    ):
        stop("OOF target timestamps do not match their source rows.")

    if oof["source_row_index"].duplicated().any():
        stop("Duplicate OOF source rows detected.")

    hybrid_columns = [f"hybrid_p{i}" for i in CLASSES]
    hybrid_probabilities = oof[hybrid_columns].to_numpy(dtype=float)

    if not np.isfinite(hybrid_probabilities).all():
        stop("Non-finite OOF hybrid probabilities detected.")

    if not np.allclose(
        hybrid_probabilities.sum(axis=1),
        1.0,
        atol=1e-4,
    ):
        stop("OOF hybrid probabilities do not sum to one.")

    print("Training rows:", f"{len(train):,}")
    print("OOF rows:", f"{len(oof):,}")
    print("Validation rows:", f"{len(validation):,}")
    print("OOF source-row and timestamp checks passed.")

    return train, train_y, oof, validation, validation_y


# ============================================================
# LOAD FROZEN MODEL CONFIGURATION
# ============================================================

def load_model_configuration():

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(CATBOOST_PATH))

    feature_names = list(cat_model.feature_names_)
    cat_indices = list(cat_model.get_cat_feature_indices())

    if len(feature_names) != 40:
        stop(f"Expected 40 CatBoost features, found {len(feature_names)}.")

    preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    base_model = joblib.load(BASE_MODEL_PATH)
    ordinal_features = list(base_model.feature_names_in_)

    if len(ordinal_features) != 40:
        stop(
            f"Expected 40 ordinal features, found {len(ordinal_features)}."
        )

    ordinal_models = []

    for threshold in [1, 2, 3]:
        model = joblib.load(
            ORDINAL_DIR / f"ordinal_model_ge_{threshold}.joblib"
        )
        ordinal_models.append(model)

    print("\nFrozen model configuration loaded.")
    print("CatBoost features:", len(feature_names))
    print("Categorical feature indices:", cat_indices)
    print("Ordinal features:", len(ordinal_features))

    return (
        cat_model,
        feature_names,
        cat_indices,
        preprocessor,
        ordinal_features,
        ordinal_models,
    )


# ============================================================
# CHRONOLOGICAL SPECIALIST CROSSFITTING
# ============================================================

def build_crossfit_blocks(oof):

    unique_timestamps = np.array(
        sorted(oof[TIMESTAMP].unique())
    )

    initial_count = int(
        len(unique_timestamps) * INITIAL_TRAIN_FRACTION
    )

    remaining = unique_timestamps[initial_count:]

    blocks = np.array_split(remaining, N_CROSSFIT_FOLDS)

    if any(len(block) == 0 for block in blocks):
        stop("An empty specialist cross-fit block was created.")

    return [
        (pd.Timestamp(block[0]), pd.Timestamp(block[-1]))
        for block in blocks
    ]


def generate_crossfit_predictions(
    train,
    train_y,
    oof,
    feature_names,
    cat_indices,
):

    print("\nStarting chronological specialist cross-fitting...")
    print("Initial OOF history:", INITIAL_TRAIN_FRACTION)
    print("Cross-fit folds:", N_CROSSFIT_FOLDS)
    print("Purge: training target_timestamp < prediction block start")

    source_indices = oof["source_row_index"].to_numpy(dtype=int)

    # Reconstruct raw feature rows in exactly the OOF row order.
    raw_oof_features = (
        train.iloc[source_indices][feature_names]
        .reset_index(drop=True)
    )

    y_oof = oof["actual"].to_numpy(dtype=int)

    blocks = build_crossfit_blocks(oof)

    severe_probabilities = np.full(len(oof), np.nan, dtype=float)
    fold_records = []

    for fold_number, (fold_start, fold_end) in enumerate(
        blocks,
        start=1,
    ):

        test_mask = (
            (oof[TIMESTAMP] >= fold_start)
            & (oof[TIMESTAMP] <= fold_end)
        )

        train_mask = (
            oof[TARGET_TIMESTAMP] < fold_start
        )

        train_indices = np.flatnonzero(train_mask.to_numpy())
        test_indices = np.flatnonzero(test_mask.to_numpy())

        if len(train_indices) == 0 or len(test_indices) == 0:
            stop(f"Empty specialist partition in fold {fold_number}.")

        if (
            oof.iloc[train_indices][TARGET_TIMESTAMP].max()
            >= fold_start
        ):
            stop(f"Target-time leakage in specialist fold {fold_number}.")

        if (
            oof.iloc[train_indices][TIMESTAMP].max()
            >= fold_start
        ):
            stop(f"Chronological leakage in specialist fold {fold_number}.")

        y_train_fold = y_oof[train_indices]

        specialist_train_mask = np.isin(y_train_fold, [2, 3])

        specialist_indices = train_indices[specialist_train_mask]

        y_binary = (
            y_oof[specialist_indices] == 3
        ).astype(int)

        if set(np.unique(y_binary)) != {0, 1}:
            stop(
                f"Fold {fold_number} specialist training data "
                "does not contain both Heavy and Severe."
            )

        X_train = prepare_catboost_features(
            raw_oof_features.iloc[specialist_indices],
            feature_names,
            cat_indices,
        )

        X_test = prepare_catboost_features(
            raw_oof_features.iloc[test_indices],
            feature_names,
            cat_indices,
        )

        print(
            f"\nFOLD {fold_number}/{N_CROSSFIT_FOLDS}",
            f"| training rows: {len(specialist_indices):,}",
            f"| prediction rows: {len(test_indices):,}",
        )
        print("Training end:", oof.iloc[train_indices][TIMESTAMP].max())
        print("Prediction start:", fold_start)
        print(
            "Latest training target:",
            oof.iloc[train_indices][TARGET_TIMESTAMP].max(),
        )

        specialist = create_specialist()

        specialist.fit(
            X_train,
            y_binary,
            cat_features=cat_indices,
        )

        raw_probability = specialist.predict_proba(X_test)

        classes = [int(c) for c in specialist.classes_]
        severe_index = classes.index(1)

        severe_probabilities[test_indices] = (
            raw_probability[:, severe_index]
        )

        fold_records.append({
            "fold": fold_number,
            "training_rows": int(len(specialist_indices)),
            "prediction_rows": int(len(test_indices)),
            "training_end": str(
                oof.iloc[train_indices][TIMESTAMP].max()
            ),
            "latest_training_target": str(
                oof.iloc[train_indices][TARGET_TIMESTAMP].max()
            ),
            "prediction_start": str(fold_start),
            "prediction_end": str(fold_end),
        })

        del specialist, X_train, X_test
        gc.collect()

    valid_mask = np.isfinite(severe_probabilities)

    if valid_mask.sum() == 0:
        stop("No cross-fitted specialist predictions were generated.")

    print(
        "\nCross-fitted prediction coverage:",
        f"{valid_mask.sum():,}/{len(oof):,}",
    )

    return severe_probabilities, valid_mask, fold_records


# ============================================================
# THRESHOLD SELECTION - OOF ONLY
# ============================================================

def select_threshold(oof, severe_probabilities, valid_mask):

    y = oof.loc[valid_mask, "actual"].to_numpy(dtype=int)

    base_probabilities = oof.loc[
        valid_mask,
        [f"hybrid_p{i}" for i in CLASSES],
    ].to_numpy(dtype=float)

    raw_severe_probability = severe_probabilities[valid_mask]

    baseline_predictions = np.argmax(base_probabilities, axis=1)
    baseline_score = macro_f1(y, baseline_predictions)

    results = []

    for threshold in THRESHOLDS:

        shifted = shift_severe_probability(
            raw_severe_probability,
            float(threshold),
        )

        adjusted_probabilities = redistribute_probabilities(
            base_probabilities,
            shifted,
        )

        predictions = np.argmax(adjusted_probabilities, axis=1)

        results.append({
            "threshold": float(threshold),
            "macro_f1": macro_f1(y, predictions),
            "severe_probability_threshold": float(threshold),
        })

    results_df = pd.DataFrame(results)

    # Deterministic tie-break: prefer the threshold closest to 0.50.
    results_df = results_df.sort_values(
        ["macro_f1"],
        ascending=False,
        kind="mergesort",
    )

    best_score = results_df["macro_f1"].max()

    tied = results_df[
        np.isclose(results_df["macro_f1"], best_score)
    ].copy()

    tied["distance_from_half"] = (
        tied["threshold"] - 0.50
    ).abs()

    best_row = tied.sort_values(
        ["distance_from_half", "threshold"],
        ascending=[True, True],
    ).iloc[0]

    selected_threshold = float(best_row["threshold"])

    print("\nOOF THRESHOLD SELECTION")
    print("Cross-fitted OOF baseline Macro-F1:", f"{baseline_score:.6f}")
    print("Selected threshold:", selected_threshold)
    print("Best cross-fitted OOF Macro-F1:", f"{best_score:.6f}")

    return selected_threshold, results_df, baseline_score


# ============================================================
# FINAL SPECIALIST - TRAINING DATA ONLY
# ============================================================

def train_final_specialist(
    train,
    train_y,
    feature_names,
    cat_indices,
):

    specialist_mask = np.isin(train_y, [2, 3])

    X_train = prepare_catboost_features(
        train.loc[specialist_mask],
        feature_names,
        cat_indices,
    )

    y_binary = (
        train_y[specialist_mask] == 3
    ).astype(int)

    if set(np.unique(y_binary)) != {0, 1}:
        stop("Final specialist training data lacks Heavy or Severe.")

    print("\nTraining final specialist on training CSV only...")
    print("Heavy rows:", int((y_binary == 0).sum()))
    print("Severe rows:", int((y_binary == 1).sum()))
    print("Iterations:", SPECIALIST_PARAMS["iterations"])

    specialist = create_specialist()

    specialist.fit(
        X_train,
        y_binary,
        cat_features=cat_indices,
    )

    del X_train
    gc.collect()

    return specialist


# ============================================================
# VALIDATION BASE PROBABILITIES
# ============================================================

def generate_validation_base_probabilities(
    validation,
    cat_model,
    feature_names,
    cat_indices,
    preprocessor,
    ordinal_features,
    ordinal_models,
):

    print("\nGenerating frozen base-model validation probabilities...")

    X_cat = prepare_catboost_features(
        validation,
        feature_names,
        cat_indices,
    )

    raw_cat = cat_model.predict_proba(X_cat)

    cat_probabilities = np.zeros(
        (len(validation), 4),
        dtype=float,
    )

    for index, class_id in enumerate(cat_model.classes_):
        cat_probabilities[:, int(class_id)] = raw_cat[:, index]

    X_ordinal = validation[ordinal_features].copy()

    transformed = preprocessor.transform(X_ordinal)

    cumulative = []

    for model in ordinal_models:
        raw = model.predict_proba(transformed)
        classes = list(model.classes_)
        positive_index = classes.index(1)

        cumulative.append(raw[:, positive_index])

    ordinal_probabilities = cumulative_to_class(
        np.column_stack(cumulative)
    )

    baseline_probabilities = (
        0.60 * cat_probabilities
        + 0.40 * ordinal_probabilities
    )

    baseline_predictions = np.argmax(
        baseline_probabilities,
        axis=1,
    )

    return baseline_probabilities, baseline_predictions


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("FLOWCAST - HEAVY/SEVERE CROSSFIT EXPERIMENT")
    print("=" * 76)

    print("Threshold selection: cross-fitted OOF only")
    print("Specialist training: training CSV only")
    print("Validation: final evaluation only")
    print("Test: NOT READ")
    print("Existing models: READ ONLY")

    train, train_y, oof, validation, validation_y = load_inputs()

    (
        cat_model,
        feature_names,
        cat_indices,
        preprocessor,
        ordinal_features,
        ordinal_models,
    ) = load_model_configuration()

    # OOF specialist cross-fitting.
    severe_probabilities, valid_mask, fold_records = (
        generate_crossfit_predictions(
            train,
            train_y,
            oof,
            feature_names,
            cat_indices,
        )
    )

    # Select the probability threshold using cross-fitted OOF only.
    selected_threshold, threshold_results, oof_baseline_score = (
        select_threshold(
            oof,
            severe_probabilities,
            valid_mask,
        )
    )

    # Train final specialist on all available training rows.
    final_specialist = train_final_specialist(
        train,
        train_y,
        feature_names,
        cat_indices,
    )

    # Save the experimental model only in the new experiment directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    final_specialist.save_model(
        str(OUTPUT_DIR / "heavy_severe_specialist.cbm")
    )

    # Generate validation base predictions from frozen models.
    validation_base_probabilities, baseline_predictions = (
        generate_validation_base_probabilities(
            validation,
            cat_model,
            feature_names,
            cat_indices,
            preprocessor,
            ordinal_features,
            ordinal_models,
        )
    )

    # Apply final specialist to validation.
    X_validation_specialist = prepare_catboost_features(
        validation,
        feature_names,
        cat_indices,
    )

    specialist_raw = final_specialist.predict_proba(
        X_validation_specialist
    )

    specialist_classes = [
        int(c) for c in final_specialist.classes_
    ]

    severe_index = specialist_classes.index(1)

    raw_validation_severe_probability = (
        specialist_raw[:, severe_index]
    )

    shifted_validation_severe_probability = (
        shift_severe_probability(
            raw_validation_severe_probability,
            selected_threshold,
        )
    )

    adjusted_probabilities = redistribute_probabilities(
        validation_base_probabilities,
        shifted_validation_severe_probability,
    )

    adjusted_predictions = np.argmax(
        adjusted_probabilities,
        axis=1,
    )

    baseline_score = macro_f1(
        validation_y,
        baseline_predictions,
    )

    adjusted_score = macro_f1(
        validation_y,
        adjusted_predictions,
    )

    specialist_mask = np.isin(validation_y, [2, 3])

    specialist_auc = roc_auc_score(
        validation_y[specialist_mask] == 3,
        raw_validation_severe_probability[specialist_mask],
    )

    print("\n" + "=" * 76)
    print("FINAL VALIDATION RESULTS")
    print("=" * 76)

    print("Selected OOF threshold:", selected_threshold)
    print("Baseline Macro-F1:", f"{baseline_score:.6f}")
    print("Specialist Macro-F1:", f"{adjusted_score:.6f}")
    print("Improvement:", f"{adjusted_score - baseline_score:+.6f}")
    print("Heavy-Severe ROC-AUC:", f"{specialist_auc:.6f}")
    print("Target 0.80 reached:", adjusted_score >= 0.80)

    print("\nClassification report:")
    print(
        classification_report(
            validation_y,
            adjusted_predictions,
            labels=CLASSES,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            validation_y,
            adjusted_predictions,
            labels=CLASSES,
        )
    )

    # Save cross-fitted OOF predictions.
    crossfit_output = oof.loc[
        valid_mask,
        [
            "source_row_index",
            "timestamp",
            "target_timestamp",
            "fold",
            "actual",
        ],
    ].copy()

    crossfit_output["specialist_severe_probability"] = (
        severe_probabilities[valid_mask]
    )

    crossfit_output["selected_threshold"] = selected_threshold

    crossfit_output.to_csv(
        OUTPUT_DIR / "crossfitted_specialist_oof_predictions.csv",
        index=False,
    )

    # Save threshold sweep, which is based on OOF only.
    threshold_results.to_csv(
        OUTPUT_DIR / "oof_threshold_results.csv",
        index=False,
    )

    pd.DataFrame(fold_records).to_csv(
        OUTPUT_DIR / "crossfit_fold_metrics.csv",
        index=False,
    )

    # Save final validation predictions.
    pd.DataFrame({
        "actual": validation_y,
        "baseline_prediction": baseline_predictions,
        "specialist_prediction": adjusted_predictions,
        "raw_specialist_severe_probability":
            raw_validation_severe_probability,
        "shifted_specialist_severe_probability":
            shifted_validation_severe_probability,
    }).to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    pd.DataFrame(
        confusion_matrix(
            validation_y,
            adjusted_predictions,
            labels=CLASSES,
        ),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / "validation_confusion_matrix.csv"
    )

    summary = {
        "experiment": "heavy_severe_chronological_crossfit",
        "data_scope": "training_oof_plus_final_validation_evaluation",
        "training_rows": int(len(train)),
        "base_oof_rows": int(len(oof)),
        "crossfitted_oof_rows": int(valid_mask.sum()),
        "crossfit_fold_count": N_CROSSFIT_FOLDS,
        "initial_crossfit_training_fraction": INITIAL_TRAIN_FRACTION,
        "specialist_iterations": SPECIALIST_PARAMS["iterations"],
        "threshold_selection_source": "chronologically_crossfitted_training_oof",
        "selected_threshold": selected_threshold,
        "oof_baseline_macro_f1_on_crossfit_rows": oof_baseline_score,
        "validation_baseline_macro_f1": baseline_score,
        "validation_specialist_macro_f1": adjusted_score,
        "validation_macro_f1_improvement": adjusted_score - baseline_score,
        "validation_heavy_severe_roc_auc": float(specialist_auc),
        "target_macro_f1": 0.80,
        "target_reached": bool(adjusted_score >= 0.80),
        "validation_used_for_training": False,
        "validation_used_for_early_stopping": False,
        "validation_used_for_threshold_selection": False,
        "test_accessed": False,
        "frozen_models_modified": False,
        "existing_artifacts_modified": False,
        "experimental_specialist_saved": True,
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nEXPERIMENT SUMMARY")
    print(json.dumps(summary, indent=4))
    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
