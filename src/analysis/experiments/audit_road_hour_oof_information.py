
from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score


# ============================================================
# FLOWCAST — ROAD × HOUR OOF INFORMATION AUDIT
# ============================================================
#
# Baseline: original 40 saved-model features.
# Candidate: original features + road_id × hour.
#
# Training-only chronological out-of-fold experiment.
#
# Validation: NEVER READ
# Test: NEVER READ
# Frozen model: READ ONLY
# Existing artifacts: NEVER MODIFIED
# ============================================================


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "data" / "model_ready" / "30min" / "train.csv"
)

MODEL_PATH = (
    ROOT
    / "outputs"
    / "catboost_final_attempt"
    / "models"
    / "30min"
    / "selected_best_model.cbm"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "road_hour_oof_information_audit"
)


# ------------------------------------------------------------
# DATA CONFIGURATION
# ------------------------------------------------------------

TIMESTAMP_COLUMN = "timestamp"
TARGET_TIMESTAMP_COLUMN = "target_timestamp"

TARGET_COLUMN = "target_congestion_level_derived_30min"

ROAD_COLUMN = "road_id"
HOUR_COLUMN = "hour"

LABEL_MAP = {
    "free-flow": 0,
    "moderate": 1,
    "heavy": 2,
    "severe": 3,
}

CLASS_NAMES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}

EXPECTED_CLASSES = [0, 1, 2, 3]


# ------------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

N_FOLDS = 4
INITIAL_TRAIN_FRACTION = 0.40

RANDOM_SEED = 42
THREAD_COUNT = -1


def stop(message: str) -> None:
    raise RuntimeError(message)


# ============================================================
# LOAD SAVED MODEL CONFIGURATION
# ============================================================

def load_model_configuration():
    if not MODEL_PATH.exists():
        stop(f"Saved model not found: {MODEL_PATH}")

    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))

    features = list(model.feature_names_ or [])

    if len(features) != 40:
        stop(
            f"Expected 40 saved features, found {len(features)}."
        )

    categorical_indices = list(
        model.get_cat_feature_indices()
    )

    categorical_features = [
        features[i] for i in categorical_indices
    ]

    all_params = model.get_all_params()

    allowed = [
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

    params = {
        key: all_params[key]
        for key in allowed
        if key in all_params and all_params[key] is not None
    }

    params.pop("class_weights", None)
    params.pop("scale_pos_weight", None)

    params["random_seed"] = RANDOM_SEED
    params["verbose"] = False
    params["allow_writing_files"] = False
    params["thread_count"] = THREAD_COUNT

    if "iterations" not in params or "depth" not in params:
        stop("Could not recover iterations/depth from saved model.")

    return features, categorical_features, params


# ============================================================
# TARGET LABEL ENCODING
# ============================================================

def encode_target(series: pd.Series) -> pd.Series:
    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.replace(r"\s+", "-", regex=True)
    )

    encoded = normalized.map(LABEL_MAP)

    unknown = sorted(
        normalized[encoded.isna()]
        .dropna()
        .unique()
        .tolist()
    )

    if unknown:
        stop(
            "Unknown congestion target labels found:\n"
            f"{unknown}\n"
            "Expected: Free-flow, Moderate, Heavy, Severe."
        )

    if encoded.isna().any():
        stop("Congestion target contains missing values.")

    return encoded.astype(int)


# ============================================================
# TRAINING DATA VALIDATION
# ============================================================

def load_training_data(features: list[str]) -> pd.DataFrame:
    if not TRAIN_PATH.exists():
        stop(f"Training CSV not found: {TRAIN_PATH}")

    print("Loading training CSV only...")
    df = pd.read_csv(TRAIN_PATH)

    required = [
        TIMESTAMP_COLUMN,
        TARGET_TIMESTAMP_COLUMN,
        TARGET_COLUMN,
        ROAD_COLUMN,
        HOUR_COLUMN,
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        stop(f"Required columns missing: {missing}")

    missing_features = [
        c for c in features if c not in df.columns
    ]

    if missing_features:
        stop(
            f"Saved model features missing from training CSV: "
            f"{missing_features}"
        )

    print(f"Rows loaded: {len(df):,}")

    # Parse timestamps.
    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce",
    )

    df[TARGET_TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TARGET_TIMESTAMP_COLUMN],
        errors="coerce",
    )

    invalid_timestamps = (
        df[TIMESTAMP_COLUMN].isna()
        | df[TARGET_TIMESTAMP_COLUMN].isna()
    )

    if invalid_timestamps.any():
        stop(
            f"{int(invalid_timestamps.sum())} rows have invalid "
            "timestamps. No rows will be silently discarded."
        )

    # Encode the text congestion labels.
    df[TARGET_COLUMN] = encode_target(df[TARGET_COLUMN])

    # Validate hour.
    hour = pd.to_numeric(
        df[HOUR_COLUMN],
        errors="coerce",
    )

    if hour.isna().any():
        stop("Hour column contains invalid values.")

    if not hour.between(0, 23).all():
        stop("Hour column contains values outside 0–23.")

    df[HOUR_COLUMN] = hour.astype(int)

    df[ROAD_COLUMN] = (
        df[ROAD_COLUMN]
        .fillna("__MISSING__")
        .astype(str)
    )

    df = (
        df.sort_values(TIMESTAMP_COLUMN)
        .reset_index(drop=True)
    )

    print(f"Validated rows: {len(df):,}")
    print(
        f"Timestamp range: {df[TIMESTAMP_COLUMN].min()} "
        f"to {df[TIMESTAMP_COLUMN].max()}"
    )

    print("\nEncoded target distribution:")

    counts = (
        df[TARGET_COLUMN]
        .value_counts()
        .reindex(EXPECTED_CLASSES, fill_value=0)
    )

    for class_id, count in counts.items():
        print(
            f"{CLASS_NAMES[class_id]:<12}: {count:,}"
        )

    if (counts == 0).any():
        stop(
            "At least one target class is absent from training data."
        )

    return df


# ============================================================
# CHRONOLOGICAL FOLDS
# ============================================================

def build_folds(df: pd.DataFrame):
    unique_timestamps = np.array(
        sorted(df[TIMESTAMP_COLUMN].unique())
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

        folds.append(
            (
                pd.Timestamp(block[0]),
                pd.Timestamp(block[-1]),
            )
        )

    if len(folds) != N_FOLDS:
        stop("Could not construct all requested folds.")

    return folds


# ============================================================
# TARGET-TIMESTAMP PURGING
# ============================================================

def make_fold_data(df, fold_start, fold_end):
    test_mask = (
        (df[TIMESTAMP_COLUMN] >= fold_start)
        & (df[TIMESTAMP_COLUMN] <= fold_end)
    )

    # Strict target-time purge:
    # Training labels must be fully available before the
    # first timestamp of the held-out OOF period.
    train_mask = (
        df[TARGET_TIMESTAMP_COLUMN] < fold_start
    )

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    if train_df.empty or test_df.empty:
        stop("A fold has an empty training or OOF partition.")

    latest_train_target = (
        train_df[TARGET_TIMESTAMP_COLUMN].max()
    )

    earliest_oof = (
        test_df[TIMESTAMP_COLUMN].min()
    )

    if latest_train_target >= earliest_oof:
        stop("Target timestamp leakage detected.")

    return train_df, test_df


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(
    df,
    feature_names,
    categorical_features,
    add_interaction=False,
):
    X = df[feature_names].copy()

    cat_features = list(categorical_features)

    for column in cat_features:
        X[column] = (
            X[column]
            .fillna("__MISSING__")
            .astype(str)
        )

    if add_interaction:
        X["road_hour_interaction"] = (
            df[ROAD_COLUMN].astype(str)
            + "__H"
            + df[HOUR_COLUMN].astype(int).astype(str)
        )

        cat_features.append("road_hour_interaction")

    return X, cat_features


# ============================================================
# MODEL AND METRICS
# ============================================================

def create_model(params):
    return CatBoostClassifier(**params)


def calculate_metrics(y_true, predictions):
    scores = f1_score(
        y_true,
        predictions,
        labels=EXPECTED_CLASSES,
        average=None,
        zero_division=0,
    )

    return {
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=EXPECTED_CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
        "class_f1": {
            str(class_id): float(score)
            for class_id, score in zip(
                EXPECTED_CLASSES,
                scores,
            )
        },
    }


# ============================================================
# MAIN
# ============================================================

def main():
    warnings.filterwarnings("ignore", category=FutureWarning)

    print("=" * 72)
    print("FLOWCAST — ROAD × HOUR OOF INFORMATION AUDIT")
    print("=" * 72)

    print("Data scope: training CSV only")
    print("Validation: NOT READ")
    print("Test: NOT READ")
    print("Frozen model: READ ONLY")
    print("Existing artifacts: NOT MODIFIED")
    print()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Recover frozen model information.
    features, categorical_features, params = (
        load_model_configuration()
    )

    print(f"Saved model features: {len(features)}")
    print(f"Categorical features: {categorical_features}")
    print(f"Iterations: {params['iterations']}")
    print(f"Depth: {params['depth']}")
    print(f"Learning rate: {params['learning_rate']}")
    print(f"Auto class weights: {params.get('auto_class_weights')}")
    print()

    if ROAD_COLUMN not in features or HOUR_COLUMN not in features:
        stop("Saved model must contain road_id and hour.")

    # Load only training data.
    df = load_training_data(features)

    # Build folds.
    folds = build_folds(df)

    print()
    print(f"Chronological folds: {len(folds)}")
    print("Purging: target_timestamp < OOF start")
    print()

    baseline_fold_results = []
    interaction_fold_results = []
    prediction_records = []

    # --------------------------------------------------------
    # Paired OOF experiment
    # --------------------------------------------------------

    for fold_number, (fold_start, fold_end) in enumerate(
        folds,
        start=1,
    ):
        print("=" * 72)
        print(f"FOLD {fold_number}/{N_FOLDS}")
        print("=" * 72)

        train_df, test_df = make_fold_data(
            df,
            fold_start,
            fold_end,
        )

        y_train = train_df[TARGET_COLUMN].to_numpy()
        y_test = test_df[TARGET_COLUMN].to_numpy()

        if set(np.unique(y_train)) != set(EXPECTED_CLASSES):
            stop(
                f"Fold {fold_number} training partition "
                "does not contain all four classes."
            )

        print(f"Training rows: {len(train_df):,}")
        print(f"OOF rows:      {len(test_df):,}")
        print(f"OOF start:     {fold_start}")
        print(f"OOF end:       {fold_end}")
        print(
            "Latest training target: "
            f"{train_df[TARGET_TIMESTAMP_COLUMN].max()}"
        )
        print()

        # ------------------------------
        # BASELINE
        # ------------------------------

        X_train_base, base_cat = prepare_features(
            train_df,
            features,
            categorical_features,
            add_interaction=False,
        )

        X_test_base, _ = prepare_features(
            test_df,
            features,
            categorical_features,
            add_interaction=False,
        )

        print("Training baseline CatBoost...")

        baseline_model = create_model(params)

        baseline_model.fit(
            Pool(
                X_train_base,
                y_train,
                cat_features=base_cat,
            )
        )

        baseline_pred = (
            baseline_model.predict(X_test_base)
            .reshape(-1)
            .astype(int)
        )

        baseline_metrics = calculate_metrics(
            y_test,
            baseline_pred,
        )

        del baseline_model
        gc.collect()

        # ------------------------------
        # ROAD × HOUR CANDIDATE
        # ------------------------------

        X_train_candidate, candidate_cat = prepare_features(
            train_df,
            features,
            categorical_features,
            add_interaction=True,
        )

        X_test_candidate, _ = prepare_features(
            test_df,
            features,
            categorical_features,
            add_interaction=True,
        )

        print("Training road × hour CatBoost...")

        candidate_model = create_model(params)

        candidate_model.fit(
            Pool(
                X_train_candidate,
                y_train,
                cat_features=candidate_cat,
            )
        )

        candidate_pred = (
            candidate_model.predict(X_test_candidate)
            .reshape(-1)
            .astype(int)
        )

        candidate_metrics = calculate_metrics(
            y_test,
            candidate_pred,
        )

        del candidate_model
        gc.collect()

        # ------------------------------
        # RECORD METRICS
        # ------------------------------

        baseline_fold_results.append(
            {
                "fold": fold_number,
                "train_rows": len(train_df),
                "oof_rows": len(test_df),
                "fold_start": str(fold_start),
                "fold_end": str(fold_end),
                "macro_f1": baseline_metrics["macro_f1"],
                **{
                    f"f1_class_{k}": v
                    for k, v in baseline_metrics["class_f1"].items()
                },
            }
        )

        interaction_fold_results.append(
            {
                "fold": fold_number,
                "train_rows": len(train_df),
                "oof_rows": len(test_df),
                "fold_start": str(fold_start),
                "fold_end": str(fold_end),
                "macro_f1": candidate_metrics["macro_f1"],
                **{
                    f"f1_class_{k}": v
                    for k, v in candidate_metrics["class_f1"].items()
                },
            }
        )

        for row_index, actual, base, candidate in zip(
            test_df.index,
            y_test,
            baseline_pred,
            candidate_pred,
        ):
            prediction_records.append(
                {
                    "row_index": int(row_index),
                    "timestamp": str(
                        df.loc[row_index, TIMESTAMP_COLUMN]
                    ),
                    "target_timestamp": str(
                        df.loc[row_index, TARGET_TIMESTAMP_COLUMN]
                    ),
                    "road_id": str(
                        df.loc[row_index, ROAD_COLUMN]
                    ),
                    "hour": int(
                        df.loc[row_index, HOUR_COLUMN]
                    ),
                    "actual": int(actual),
                    "baseline_prediction": int(base),
                    "interaction_prediction": int(candidate),
                    "fold": fold_number,
                }
            )

        delta = (
            candidate_metrics["macro_f1"]
            - baseline_metrics["macro_f1"]
        )

        print()
        print(
            f"Baseline Macro-F1:    "
            f"{baseline_metrics['macro_f1']:.6f}"
        )
        print(
            f"Interaction Macro-F1: "
            f"{candidate_metrics['macro_f1']:.6f}"
        )
        print(f"Fold delta:            {delta:+.6f}")
        print()

        del X_train_base, X_test_base
        del X_train_candidate, X_test_candidate
        gc.collect()

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    baseline_df = pd.DataFrame(baseline_fold_results)
    candidate_df = pd.DataFrame(interaction_fold_results)
    predictions_df = pd.DataFrame(prediction_records)

    baseline_df.to_csv(
        OUTPUT_DIR / "baseline_fold_metrics.csv",
        index=False,
    )

    candidate_df.to_csv(
        OUTPUT_DIR / "road_hour_fold_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "training_oof_predictions.csv",
        index=False,
    )

    # ========================================================
    # POOLED OOF METRICS
    # ========================================================

    y_oof = predictions_df["actual"].to_numpy()

    baseline_oof = (
        predictions_df["baseline_prediction"].to_numpy()
    )

    candidate_oof = (
        predictions_df["interaction_prediction"].to_numpy()
    )

    baseline_metrics = calculate_metrics(
        y_oof,
        baseline_oof,
    )

    candidate_metrics = calculate_metrics(
        y_oof,
        candidate_oof,
    )

    macro_delta = (
        candidate_metrics["macro_f1"]
        - baseline_metrics["macro_f1"]
    )

    fold_deltas = (
        candidate_df["macro_f1"].to_numpy()
        - baseline_df["macro_f1"].to_numpy()
    )

    # ========================================================
    # SUMMARY JSON
    # ========================================================

    summary = {
        "experiment": "road_id_x_hour_incremental_information",
        "data_scope": "training_only",
        "training_file": str(TRAIN_PATH),
        "saved_model_read_only": str(MODEL_PATH),
        "validation_accessed": False,
        "test_accessed": False,
        "existing_artifacts_modified": False,
        "timestamp_column": TIMESTAMP_COLUMN,
        "target_timestamp_column": TARGET_TIMESTAMP_COLUMN,
        "target_column": TARGET_COLUMN,
        "target_label_mapping": LABEL_MAP,
        "base_feature_count": len(features),
        "candidate_feature_count": len(features) + 1,
        "interaction_feature": "road_hour_interaction",
        "fold_count": N_FOLDS,
        "purge_method": "target_timestamp < OOF start",
        "pooled_oof_rows": len(predictions_df),
        "baseline_pooled_macro_f1": baseline_metrics["macro_f1"],
        "interaction_pooled_macro_f1": candidate_metrics["macro_f1"],
        "macro_f1_delta": macro_delta,
        "baseline_class_f1": baseline_metrics["class_f1"],
        "interaction_class_f1": candidate_metrics["class_f1"],
        "fold_macro_f1_deltas": [
            float(x) for x in fold_deltas
        ],
        "folds_improved": int(np.sum(fold_deltas > 0)),
        "folds_worsened": int(np.sum(fold_deltas < 0)),
        "folds_tied": int(np.sum(fold_deltas == 0)),
        "model_parameters": params,
    }

    with open(
        OUTPUT_DIR / "oof_experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, default=str)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 72)
    print("POOLED CHRONOLOGICAL OOF RESULTS")
    print("=" * 72)

    print(f"OOF rows:             {len(predictions_df):,}")
    print(
        f"Baseline Macro-F1:    "
        f"{baseline_metrics['macro_f1']:.6f}"
    )
    print(
        f"Road × hour Macro-F1: "
        f"{candidate_metrics['macro_f1']:.6f}"
    )
    print(f"Macro-F1 delta:       {macro_delta:+.6f}")

    print()
    print("CLASS-WISE F1")
    print(
        f"{'Class':<12}"
        f"{'Baseline':<16}"
        f"{'Road×Hour':<16}"
        f"{'Delta':<12}"
    )

    for class_id in EXPECTED_CLASSES:
        base = baseline_metrics["class_f1"][str(class_id)]
        candidate = candidate_metrics["class_f1"][str(class_id)]

        print(
            f"{CLASS_NAMES[class_id]:<12}"
            f"{base:<16.6f}"
            f"{candidate:<16.6f}"
            f"{candidate - base:+.6f}"
        )

    print()
    print(f"Folds improved: {int(np.sum(fold_deltas > 0))}/{N_FOLDS}")
    print(f"Folds worsened: {int(np.sum(fold_deltas < 0))}/{N_FOLDS}")
    print(f"Folds tied:     {int(np.sum(fold_deltas == 0))}/{N_FOLDS}")

    print()
    print("OUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print()
    print("VALIDATION NOT READ.")
    print("TEST NOT READ.")
    print("FROZEN MODEL NOT MODIFIED.")
    print("EXISTING ARTIFACTS NOT MODIFIED.")

    print("=" * 72)


if __name__ == "__main__":
    main()
