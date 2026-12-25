
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score


# ============================================================
# FLOWCAST - CHRONOLOGICAL OOF META-LEARNING EXPERIMENT 01
# Does not modify existing models or access test data.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
VALIDATION_PATH = ROOT / "data/model_ready/30min/validation.csv"

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

ORDINAL_DIR = ROOT / "outputs/ordinal_congestion_v2/models"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/"
    "best_congestion_30min.joblib"
)

OUTPUT_DIR = (
    ROOT / "outputs/congestion_oof_meta_experiment_01"
)

TARGET = "target_congestion_level_derived_30min"

CLASS_MAP = {
    "Free-flow": 0,
    "Moderate": 1,
    "Heavy": 2,
    "Severe": 3,
}

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]

# Three expanding chronological folds.
FOLD_BOUNDARIES = [
    (0.70, 0.80),
    (0.80, 0.90),
    (0.90, 1.00),
]

# Raw context features available to the meta-model.
CONTEXT_FEATURES = [
    "volume_capacity_ratio",
    "avg_speed",
    "occupancy",
    "traffic_volume",
    "hour",
    "minute",
    "temperature",
    "signal_timing",
    "travel_time",
]


# ============================================================
# UTILITIES
# ============================================================

def macro_f1(y_true, predictions):
    return float(
        f1_score(
            y_true,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0,
        )
    )


def encode_target(data):
    y = data[TARGET].map(CLASS_MAP)

    if y.isna().any():
        raise ValueError("Unknown or missing target labels.")

    return y.to_numpy(dtype=int)


def cumulative_to_class(q):
    q = np.minimum.accumulate(q, axis=1)

    probabilities = np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])

    probabilities = np.clip(probabilities, 0, 1)

    probabilities /= np.maximum(
        probabilities.sum(axis=1, keepdims=True),
        1e-12,
    )

    return probabilities


def prepare_catboost_features(data, feature_names):
    X = data[feature_names].copy()

    categorical_names = {
        "road_id",
        "weather_station_id",
        "weather_condition",
        "congestion_level_derived",
    }

    categorical_indices = [
        i for i, name in enumerate(feature_names)
        if name in categorical_names
    ]

    for index in categorical_indices:
        column = feature_names[index]

        X[column] = (
            X[column]
            .where(X[column].notna(), "__MISSING__")
            .astype(str)
        )

    return X, categorical_indices


def predict_catboost(model, data):
    features = list(model.feature_names_)

    X, _ = prepare_catboost_features(data, features)

    raw = model.predict_proba(X)

    probabilities = np.zeros((len(data), 4), dtype=float)

    for index, class_id in enumerate(model.classes_):
        probabilities[:, int(class_id)] = raw[:, index]

    return probabilities


def predict_ordinal(models, preprocessor, data, features):
    X = data[features]

    transformed = preprocessor.transform(X)

    cumulative = []

    for model in models:
        cumulative.append(
            model.predict_proba(transformed)[:, 1]
        )

    return cumulative_to_class(np.column_stack(cumulative))


def make_meta_features(cat_probs, ordinal_probs, data):
    blended = (
        0.60 * cat_probs
        + 0.40 * ordinal_probs
    )

    context = data[CONTEXT_FEATURES].copy()

    context = context.apply(
        pd.to_numeric,
        errors="coerce",
    )

    context = context.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0)

    context_array = context.to_numpy(dtype=float)

    features = np.column_stack([
        cat_probs,
        ordinal_probs,
        blended,
        context_array,
    ])

    return features, blended


def fit_catboost_fold(X, y, categorical_indices):
    model = CatBoostClassifier(
        iterations=1275,
        learning_rate=0.03,
        depth=7,
        loss_function="MultiClass",
        eval_metric="MultiClass",
        l2_leaf_reg=5,
        random_strength=0.5,
        random_seed=42,
        auto_class_weights="SqrtBalanced",
        bootstrap_type="Bayesian",
        bagging_temperature=1,
        border_count=254,
        model_size_reg=0.5,
        score_function="Cosine",
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        X,
        y,
        cat_features=categorical_indices,
        verbose=False,
    )

    return model


def fit_ordinal_fold(X, y, preprocessor_template):
    preprocessor = clone(preprocessor_template)

    transformed = preprocessor.fit_transform(X)

    models = []

    for threshold in [1, 2, 3]:
        binary_target = (y >= threshold).astype(int)

        if len(np.unique(binary_target)) != 2:
            raise ValueError(
                f"Fold does not contain both classes for threshold {threshold}"
            )

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            enable_categorical=True,
        )

        model.fit(transformed, binary_target)

        models.append(model)

    return models, preprocessor


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FLOWCAST - CHRONOLOGICAL OOF META EXPERIMENT 01")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLoading training and validation data...")

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    train["timestamp"] = pd.to_datetime(
        train["timestamp"],
        errors="raise",
    )

    validation["timestamp"] = pd.to_datetime(
        validation["timestamp"],
        errors="raise",
    )

    train = (
        train.sort_values("timestamp", kind="mergesort")
        .reset_index(drop=True)
    )

    y_train = encode_target(train)
    y_validation = encode_target(validation)

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))

    # --------------------------------------------------------
    # 2. LOAD FEATURE CONFIGURATION
    # --------------------------------------------------------

    print("\nLoading model configurations...")

    cat_reference = CatBoostClassifier()
    cat_reference.load_model(str(CATBOOST_PATH))

    cat_features = list(cat_reference.feature_names_)

    _, cat_indices = prepare_catboost_features(
        train.iloc[:1],
        cat_features,
    )

    base_reference = joblib.load(BASE_MODEL_PATH)

    ordinal_features = list(
        base_reference.feature_names_in_
    )

    preprocessor_template = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    for feature in CONTEXT_FEATURES:
        if feature not in train.columns:
            raise ValueError(
                f"Missing meta context feature: {feature}"
            )

    print("CatBoost features:", len(cat_features))
    print("Ordinal raw features:", len(ordinal_features))
    print("CatBoost categorical indices:", cat_indices)

    # --------------------------------------------------------
    # 3. PREPARE CHRONOLOGICAL OOF STORAGE
    # --------------------------------------------------------

    unique_timestamps = np.sort(
        train["timestamp"].unique()
    )

    timestamp_count = len(unique_timestamps)

    timestamp_to_rank = {
        timestamp: index
        for index, timestamp in enumerate(unique_timestamps)
    }

    row_ranks = (
        train["timestamp"]
        .map(timestamp_to_rank)
        .to_numpy()
    )

    oof_cat = np.full((len(train), 4), np.nan)
    oof_ordinal = np.full((len(train), 4), np.nan)

    fold_reports = []

    # --------------------------------------------------------
    # 4. GENERATE CHRONOLOGICAL OOF PREDICTIONS
    # --------------------------------------------------------

    for fold_number, (train_fraction, test_fraction) in enumerate(
        FOLD_BOUNDARIES,
        start=1,
    ):

        train_end = int(timestamp_count * train_fraction)
        test_end = int(timestamp_count * test_fraction)

        train_end = max(1, train_end)
        test_end = min(timestamp_count, test_end)

        train_mask = row_ranks < train_end

        test_mask = (
            (row_ranks >= train_end)
            & (row_ranks < test_end)
        )

        train_indices = np.flatnonzero(train_mask)
        test_indices = np.flatnonzero(test_mask)

        if len(train_indices) == 0 or len(test_indices) == 0:
            raise ValueError(
                f"Fold {fold_number} has empty train/test rows."
            )

        X_fold_train = train.iloc[train_indices]
        X_fold_test = train.iloc[test_indices]

        y_fold_train = y_train[train_indices]

        print("\n" + "-" * 65)
        print(f"FOLD {fold_number}")
        print("-" * 65)

        print("Training rows:", len(train_indices))
        print("OOF rows:", len(test_indices))
        print("Training end:", X_fold_train["timestamp"].max())
        print("OOF start:", X_fold_test["timestamp"].min())
        print("OOF end:", X_fold_test["timestamp"].max())

        if len(np.unique(y_fold_train)) != 4:
            raise ValueError(
                f"Fold {fold_number} training lacks one or more classes."
            )

        # CatBoost
        print("\nTraining CatBoost...")

        X_cat_train, fold_cat_indices = prepare_catboost_features(
            X_fold_train,
            cat_features,
        )

        X_cat_test, _ = prepare_catboost_features(
            X_fold_test,
            cat_features,
        )

        cat_model = fit_catboost_fold(
            X_cat_train,
            y_fold_train,
            fold_cat_indices,
        )

        cat_probs = cat_model.predict_proba(X_cat_test)

        cat_order = [
            int(value) for value in cat_model.classes_
        ]

        cat_aligned = np.zeros(
            (len(test_indices), 4),
            dtype=float,
        )

        for column, class_id in enumerate(cat_order):
            cat_aligned[:, class_id] = cat_probs[:, column]

        oof_cat[test_indices] = cat_aligned

        # Ordinal XGBoost
        print("\nTraining ordinal XGBoost...")

        X_xgb_train = X_fold_train[ordinal_features]
        X_xgb_test = X_fold_test[ordinal_features]

        ordinal_models, fold_preprocessor = fit_ordinal_fold(
            X_xgb_train,
            y_fold_train,
            preprocessor_template,
        )

        ordinal_probs = predict_ordinal(
            ordinal_models,
            fold_preprocessor,
            X_fold_test,
            ordinal_features,
        )

        oof_ordinal[test_indices] = ordinal_probs

        # Fold report
        blended = (
            0.60 * cat_aligned
            + 0.40 * ordinal_probs
        )

        fold_score = macro_f1(
            y_train[test_indices],
            np.argmax(blended, axis=1),
        )

        fold_reports.append({
            "fold": fold_number,
            "training_rows": int(len(train_indices)),
            "oof_rows": int(len(test_indices)),
            "training_end": str(X_fold_train["timestamp"].max()),
            "oof_start": str(X_fold_test["timestamp"].min()),
            "oof_end": str(X_fold_test["timestamp"].max()),
            "base_blend_macro_f1": fold_score,
        })

        print("Fold base blend Macro-F1:", round(fold_score, 6))

        del cat_model
        del ordinal_models
        del fold_preprocessor

    # --------------------------------------------------------
    # 5. EXTRACT VALID OOF ROWS
    # --------------------------------------------------------

    valid_oof_mask = (
        np.isfinite(oof_cat).all(axis=1)
        & np.isfinite(oof_ordinal).all(axis=1)
    )

    if valid_oof_mask.sum() == 0:
        raise ValueError("No valid OOF predictions were generated.")

    oof_data = train.loc[valid_oof_mask].reset_index(drop=True)

    oof_cat_valid = oof_cat[valid_oof_mask]
    oof_ordinal_valid = oof_ordinal[valid_oof_mask]
    oof_y = y_train[valid_oof_mask]

    print("\n" + "=" * 75)
    print("OOF DATA SUMMARY")
    print("=" * 75)

    print("Valid OOF rows:", len(oof_data))
    print("Warm-up rows:", int((~valid_oof_mask).sum()))

    oof_features, oof_blend = make_meta_features(
        oof_cat_valid,
        oof_ordinal_valid,
        oof_data,
    )

    print(
        "OOF base blend Macro-F1:",
        round(
            macro_f1(oof_y, np.argmax(oof_blend, axis=1)),
            6,
        ),
    )

    # --------------------------------------------------------
    # 6. FIT META CLASSIFIER
    # --------------------------------------------------------

    print("\nTraining fixed regularized meta-classifier...")

    meta_model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=5.0,
        random_state=42,
    )

    meta_model.fit(oof_features, oof_y)

    # --------------------------------------------------------
    # 7. LOAD FROZEN FULL-TRAINING MODELS
    # --------------------------------------------------------

    print("\nLoading frozen full-training base models...")

    cat_full = CatBoostClassifier()
    cat_full.load_model(str(CATBOOST_PATH))

    ordinal_full_models = [
        joblib.load(
            ORDINAL_DIR / f"ordinal_model_ge_{threshold}.joblib"
        )
        for threshold in [1, 2, 3]
    ]

    ordinal_full_preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    # --------------------------------------------------------
    # 8. VALIDATION EVALUATION
    # --------------------------------------------------------

    print("\nGenerating validation probabilities...")

    validation_cat = predict_catboost(
        cat_full,
        validation,
    )

    validation_ordinal = predict_ordinal(
        ordinal_full_models,
        ordinal_full_preprocessor,
        validation,
        ordinal_features,
    )

    validation_features, validation_blend = make_meta_features(
        validation_cat,
        validation_ordinal,
        validation,
    )

    baseline_predictions = np.argmax(
        validation_blend,
        axis=1,
    )

    meta_predictions = meta_model.predict(
        validation_features
    ).astype(int)

    baseline_score = macro_f1(
        y_validation,
        baseline_predictions,
    )

    meta_score = macro_f1(
        y_validation,
        meta_predictions,
    )

    # --------------------------------------------------------
    # 9. SAVE EXPERIMENT ARTIFACTS
    # --------------------------------------------------------

    oof_output = pd.DataFrame({
        "timestamp": oof_data["timestamp"],
        "actual": oof_y,
        "base_prediction": np.argmax(oof_blend, axis=1),
    })

    for class_id in range(4):
        oof_output[f"cat_p{class_id}"] = oof_cat_valid[:, class_id]
        oof_output[f"ordinal_p{class_id}"] = (
            oof_ordinal_valid[:, class_id]
        )
        oof_output[f"blend_p{class_id}"] = oof_blend[:, class_id]

    oof_output.to_csv(
        OUTPUT_DIR / "oof_predictions.csv",
        index=False,
    )

    validation_output = pd.DataFrame({
        "actual": y_validation,
        "baseline_prediction": baseline_predictions,
        "meta_prediction": meta_predictions,
    })

    for class_id in range(4):
        validation_output[f"blend_p{class_id}"] = (
            validation_blend[:, class_id]
        )

    validation_output.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    summary = {
        "experiment": "Chronological OOF Meta Experiment 01",
        "test_set_used": False,
        "original_models_modified": False,
        "oof_rows": int(len(oof_data)),
        "warmup_rows": int((~valid_oof_mask).sum()),
        "folds": fold_reports,
        "base_validation_macro_f1": baseline_score,
        "meta_validation_macro_f1": meta_score,
        "improvement_over_base": meta_score - baseline_score,
        "previous_best_hybrid_validation_macro_f1": 0.7681789301,
        "beats_previous_best": bool(meta_score > 0.7681789301),
        "target": 0.80,
        "target_reached": bool(meta_score >= 0.80),
        "meta_model": {
            "type": "HistGradientBoostingClassifier",
            "learning_rate": 0.05,
            "max_iter": 150,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 50,
            "l2_regularization": 5.0,
            "random_state": 42,
        },
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # 10. RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT RESULTS")
    print("=" * 75)

    print("Base validation Macro-F1:", round(baseline_score, 8))
    print("Meta validation Macro-F1:", round(meta_score, 8))

    print(
        "Improvement:",
        round(meta_score - baseline_score, 8),
    )

    print("Previous best:", 0.7681789301)
    print("Beats previous best:", meta_score > 0.7681789301)
    print("Target reached:", meta_score >= 0.80)

    print("\nSaved experiment to:")
    print(OUTPUT_DIR)

    print("\nOriginal models were not modified.")
    print("Test data was not accessed.")


if __name__ == "__main__":
    main()
