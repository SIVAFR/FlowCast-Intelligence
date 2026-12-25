
from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, confusion_matrix

warnings.filterwarnings("ignore")


# ============================================================
# FLOWCAST - LIGHTGBM CHRONOLOGICAL OOF EXPERIMENT
# ============================================================
#
# Purpose:
# Test whether LightGBM provides complementary information
# compared with the existing CatBoost OOF predictions.
#
# Training data only.
# Validation: NEVER READ
# Test: NEVER READ
# Frozen CatBoost model: READ ONLY
# Existing OOF predictions: READ ONLY
# Existing artifacts: NEVER MODIFIED
# ============================================================


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "data" / "model_ready" / "30min" / "train.csv"
)

CATBOOST_MODEL_PATH = (
    ROOT
    / "outputs"
    / "catboost_final_attempt"
    / "models"
    / "30min"
    / "selected_best_model.cbm"
)

EXISTING_OOF_PATH = (
    ROOT
    / "outputs"
    / "road_hour_oof_information_audit"
    / "training_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "lightgbm_chronological_oof_01"
)

TIMESTAMP_COLUMN = "timestamp"
TARGET_TIMESTAMP_COLUMN = "target_timestamp"
TARGET_COLUMN = "target_congestion_level_derived_30min"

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

CLASSES = [0, 1, 2, 3]

N_FOLDS = 4
INITIAL_TRAIN_FRACTION = 0.40
RANDOM_STATE = 42

ROAD_COLUMN = "road_id"
HOUR_COLUMN = "hour"

# Exact original LightGBM competition configuration.
LIGHTGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "verbosity": -1,
}


def stop(message):
    raise RuntimeError(message)


# ============================================================
# FEATURE RECOVERY
# ============================================================

def load_feature_names():

    if not CATBOOST_MODEL_PATH.exists():
        stop(f"Frozen CatBoost model missing: {CATBOOST_MODEL_PATH}")

    model = CatBoostClassifier()
    model.load_model(str(CATBOOST_MODEL_PATH))

    features = list(model.feature_names_ or [])

    if len(features) != 40:
        stop(f"Expected 40 frozen features, found {len(features)}")

    if ROAD_COLUMN not in features or HOUR_COLUMN not in features:
        stop("Frozen feature list does not contain road_id and hour.")

    del model
    gc.collect()

    return features


# ============================================================
# TARGET ENCODING
# ============================================================

def encode_target(series):

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.replace(r"\s+", "-", regex=True)
    )

    encoded = normalized.map(LABEL_MAP)

    if encoded.isna().any():
        unknown = sorted(
            normalized[encoded.isna()]
            .dropna()
            .unique()
            .tolist()
        )
        stop(f"Unknown or missing target labels: {unknown}")

    return encoded.astype(int)


# ============================================================
# LOAD TRAINING DATA ONLY
# ============================================================

def load_training_data(features):

    if not TRAIN_PATH.exists():
        stop(f"Training data missing: {TRAIN_PATH}")

    print("Loading training CSV only...")

    df = pd.read_csv(TRAIN_PATH)

    required = [
        TIMESTAMP_COLUMN,
        TARGET_TIMESTAMP_COLUMN,
        TARGET_COLUMN,
        ROAD_COLUMN,
        HOUR_COLUMN,
    ]

    missing = [c for c in required + features if c not in df.columns]

    if missing:
        stop(f"Missing required columns: {missing}")

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce"
    )

    df[TARGET_TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TARGET_TIMESTAMP_COLUMN],
        errors="coerce"
    )

    if (
        df[TIMESTAMP_COLUMN].isna().any()
        or df[TARGET_TIMESTAMP_COLUMN].isna().any()
    ):
        stop("Invalid timestamps detected. No rows discarded.")

    df[TARGET_COLUMN] = encode_target(df[TARGET_COLUMN])

    df[ROAD_COLUMN] = (
        df[ROAD_COLUMN]
        .fillna("__MISSING__")
        .astype(str)
    )

    hour = pd.to_numeric(df[HOUR_COLUMN], errors="coerce")

    if hour.isna().any() or not hour.between(0, 23).all():
        stop("Invalid hour values detected.")

    df[HOUR_COLUMN] = hour.astype(int)

    df = (
        df.sort_values(TIMESTAMP_COLUMN)
        .reset_index(drop=True)
    )

    print(f"Training rows: {len(df):,}")
    print(f"Features: {len(features)}")
    print(
        f"Timestamp range: {df[TIMESTAMP_COLUMN].min()} "
        f"to {df[TIMESTAMP_COLUMN].max()}"
    )

    return df


# ============================================================
# REPRODUCE EXISTING CHRONOLOGICAL FOLDS
# ============================================================

def build_folds(df):

    timestamps = np.array(
        sorted(df[TIMESTAMP_COLUMN].unique())
    )

    initial_count = int(
        len(timestamps) * INITIAL_TRAIN_FRACTION
    )

    remaining = timestamps[initial_count:]

    blocks = np.array_split(remaining, N_FOLDS)

    folds = []

    for block in blocks:

        if len(block) == 0:
            stop("Empty chronological fold.")

        folds.append(
            (
                pd.Timestamp(block[0]),
                pd.Timestamp(block[-1]),
            )
        )

    return folds


def make_fold_data(df, fold_start, fold_end):

    test_mask = (
        (df[TIMESTAMP_COLUMN] >= fold_start)
        & (df[TIMESTAMP_COLUMN] <= fold_end)
    )

    train_mask = (
        df[TARGET_TIMESTAMP_COLUMN] < fold_start
    )

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    if train_df.empty or test_df.empty:
        stop("Empty fold training or OOF partition.")

    if (
        train_df[TARGET_TIMESTAMP_COLUMN].max()
        >= test_df[TIMESTAMP_COLUMN].min()
    ):
        stop("Target timestamp leakage detected.")

    return train_df, test_df


# ============================================================
# ORIGINAL ADVANCED MODELS PREPROCESSING
# ============================================================

def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                )
            ]
        )

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:

        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
        except TypeError:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False,
            )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                ("encoder", encoder),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predictions):

    class_scores = f1_score(
        actual,
        predictions,
        labels=CLASSES,
        average=None,
        zero_division=0,
    )

    return {
        "macro_f1": float(
            f1_score(
                actual,
                predictions,
                labels=CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
        "class_f1": {
            str(class_id): float(score)
            for class_id, score in zip(CLASSES, class_scores)
        },
        "confusion_matrix": confusion_matrix(
            actual,
            predictions,
            labels=CLASSES,
        ).tolist(),
    }


# ============================================================
# EXISTING CATBOOST OOF ALIGNMENT
# ============================================================

def load_existing_oof():

    if not EXISTING_OOF_PATH.exists():
        stop(f"Existing OOF file missing: {EXISTING_OOF_PATH}")

    existing = pd.read_csv(EXISTING_OOF_PATH)

    required = [
        "timestamp",
        "target_timestamp",
        "road_id",
        "hour",
        "actual",
        "baseline_prediction",
        "fold",
    ]

    missing = [c for c in required if c not in existing.columns]

    if missing:
        stop(f"Existing OOF columns missing: {missing}")

    existing["timestamp"] = pd.to_datetime(existing["timestamp"])
    existing["target_timestamp"] = pd.to_datetime(
        existing["target_timestamp"]
    )

    existing["road_id"] = existing["road_id"].astype(str)

    return existing


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 72)
    print("FLOWCAST - LIGHTGBM CHRONOLOGICAL OOF EXPERIMENT")
    print("=" * 72)

    print("Data scope: training CSV only")
    print("Validation: NOT READ")
    print("Test: NOT READ")
    print("Frozen CatBoost model: READ ONLY")
    print("Existing OOF predictions: READ ONLY")
    print("Existing artifacts: NOT MODIFIED")
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    features = load_feature_names()

    df = load_training_data(features)

    existing = load_existing_oof()

    folds = build_folds(df)

    print(f"\nChronological folds: {len(folds)}")
    print("Purge: target_timestamp < OOF start")
    print("LightGBM configuration:")
    print(json.dumps(LIGHTGBM_PARAMS, indent=2))
    print()

    prediction_records = []
    fold_results = []

    # --------------------------------------------------------
    # FOUR CHRONOLOGICAL FOLDS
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

        if set(np.unique(y_train)) != set(CLASSES):
            stop(f"Fold {fold_number}: missing training classes.")

        X_train = train_df[features].copy()
        X_test = test_df[features].copy()

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("model", LGBMClassifier(**LIGHTGBM_PARAMS)),
            ]
        )

        print(f"Training rows: {len(train_df):,}")
        print(f"OOF rows:      {len(test_df):,}")
        print(f"OOF start:     {fold_start}")
        print(f"OOF end:       {fold_end}")
        print(
            "Latest training target: "
            f"{train_df[TARGET_TIMESTAMP_COLUMN].max()}"
        )

        print("\nTraining LightGBM...")

        pipeline.fit(X_train, y_train)

        predictions = np.asarray(
            pipeline.predict(X_test)
        ).reshape(-1).astype(int)

        if not set(np.unique(predictions)).issubset(set(CLASSES)):
            stop("LightGBM returned unexpected class predictions.")

        metrics = calculate_metrics(y_test, predictions)

        print(
            f"\nLightGBM Macro-F1: {metrics['macro_f1']:.6f}"
        )

        fold_results.append(
            {
                "fold": fold_number,
                "train_rows": len(train_df),
                "oof_rows": len(test_df),
                "fold_start": str(fold_start),
                "fold_end": str(fold_end),
                "macro_f1": metrics["macro_f1"],
                **{
                    f"f1_class_{k}": v
                    for k, v in metrics["class_f1"].items()
                },
            }
        )

        for row_index, actual, prediction in zip(
            test_df.index,
            y_test,
            predictions,
        ):

            row = df.loc[row_index]

            prediction_records.append(
                {
                    "timestamp": row[TIMESTAMP_COLUMN],
                    "target_timestamp": row[TARGET_TIMESTAMP_COLUMN],
                    "road_id": str(row[ROAD_COLUMN]),
                    "hour": int(row[HOUR_COLUMN]),
                    "actual": int(actual),
                    "lightgbm_prediction": int(prediction),
                    "fold": fold_number,
                }
            )

        del pipeline, X_train, X_test
        gc.collect()

    # --------------------------------------------------------
    # SAVE LIGHTGBM OOF RESULTS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame(prediction_records)

    folds_df = pd.DataFrame(fold_results)

    if predictions_df.empty:
        stop("No OOF predictions generated.")

    predictions_df.to_csv(
        OUTPUT_DIR / "lightgbm_oof_predictions.csv",
        index=False,
    )

    folds_df.to_csv(
        OUTPUT_DIR / "lightgbm_fold_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # ALIGN WITH EXISTING CATBOOST OOF PREDICTIONS
    # --------------------------------------------------------

    merge_keys = [
        "timestamp",
        "target_timestamp",
        "road_id",
        "hour",
        "actual",
        "fold",
    ]

    if predictions_df.duplicated(merge_keys).any():
        stop("Duplicate LightGBM OOF alignment keys.")

    if existing.duplicated(merge_keys).any():
        stop("Duplicate existing CatBoost OOF alignment keys.")

    aligned = predictions_df.merge(
        existing[
            merge_keys + ["baseline_prediction"]
        ],
        on=merge_keys,
        how="inner",
        validate="one_to_one",
    )

    if len(aligned) != len(predictions_df):
        stop(
            "OOF alignment incomplete. "
            f"LightGBM rows={len(predictions_df)}, "
            f"aligned rows={len(aligned)}"
        )

    if len(aligned) != len(existing):
        print(
            "Note: existing CatBoost OOF has additional or "
            "different rows outside the LightGBM alignment."
        )

    y = aligned["actual"].to_numpy()

    lgb_pred = aligned["lightgbm_prediction"].to_numpy()
    cat_pred = aligned["baseline_prediction"].to_numpy()

    lgb_metrics = calculate_metrics(y, lgb_pred)
    cat_metrics = calculate_metrics(y, cat_pred)

    # --------------------------------------------------------
    # COMPLEMENTARITY
    # --------------------------------------------------------

    lgb_correct = lgb_pred == y
    cat_correct = cat_pred == y

    cat_only_correct = int(
        np.sum(cat_correct & ~lgb_correct)
    )

    lgb_only_correct = int(
        np.sum(lgb_correct & ~cat_correct)
    )

    both_correct = int(
        np.sum(cat_correct & lgb_correct)
    )

    both_wrong = int(
        np.sum(~cat_correct & ~lgb_correct)
    )

    agreement = float(np.mean(cat_pred == lgb_pred))

    aligned.to_csv(
        OUTPUT_DIR / "aligned_catboost_lightgbm_oof.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FOLD-BY-FOLD PAIRED COMPARISON
    # --------------------------------------------------------

    paired_fold_results = []

    for fold_number in range(1, N_FOLDS + 1):

        part = aligned[aligned["fold"] == fold_number]

        fold_actual = part["actual"].to_numpy()
        fold_cat = part["baseline_prediction"].to_numpy()
        fold_lgb = part["lightgbm_prediction"].to_numpy()

        cat_score = calculate_metrics(
            fold_actual,
            fold_cat,
        )["macro_f1"]

        lgb_score = calculate_metrics(
            fold_actual,
            fold_lgb,
        )["macro_f1"]

        paired_fold_results.append(
            {
                "fold": fold_number,
                "rows": len(part),
                "catboost_macro_f1": cat_score,
                "lightgbm_macro_f1": lgb_score,
                "delta": lgb_score - cat_score,
            }
        )

    paired_df = pd.DataFrame(paired_fold_results)

    paired_df.to_csv(
        OUTPUT_DIR / "paired_fold_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = {
        "experiment": "lightgbm_chronological_oof_complementarity",
        "data_scope": "training_only",
        "training_file": str(TRAIN_PATH),
        "validation_accessed": False,
        "test_accessed": False,
        "frozen_catboost_modified": False,
        "existing_artifacts_modified": False,
        "existing_oof_file": str(EXISTING_OOF_PATH),
        "feature_count": len(features),
        "features": features,
        "fold_count": N_FOLDS,
        "initial_train_fraction": INITIAL_TRAIN_FRACTION,
        "purge_method": "target_timestamp < OOF start",
        "lightgbm_parameters": LIGHTGBM_PARAMS,
        "lightgbm_oof_rows": len(predictions_df),
        "aligned_oof_rows": len(aligned),
        "catboost_pooled_macro_f1": cat_metrics["macro_f1"],
        "lightgbm_pooled_macro_f1": lgb_metrics["macro_f1"],
        "macro_f1_delta": (
            lgb_metrics["macro_f1"] - cat_metrics["macro_f1"]
        ),
        "catboost_class_f1": cat_metrics["class_f1"],
        "lightgbm_class_f1": lgb_metrics["class_f1"],
        "prediction_agreement": agreement,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "catboost_only_correct": cat_only_correct,
        "lightgbm_only_correct": lgb_only_correct,
        "paired_fold_results": paired_fold_results,
        "catboost_confusion_matrix": cat_metrics["confusion_matrix"],
        "lightgbm_confusion_matrix": lgb_metrics["confusion_matrix"],
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, default=str)

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("POOLED CHRONOLOGICAL OOF COMPARISON")
    print("=" * 72)

    print(f"Aligned rows:       {len(aligned):,}")
    print(f"CatBoost Macro-F1:  {cat_metrics['macro_f1']:.6f}")
    print(f"LightGBM Macro-F1:  {lgb_metrics['macro_f1']:.6f}")

    print(
        "Macro-F1 delta:    "
        f"{lgb_metrics['macro_f1'] - cat_metrics['macro_f1']:+.6f}"
    )

    print("\nCLASS-WISE F1")

    print(
        f"{'Class':<12}"
        f"{'CatBoost':<16}"
        f"{'LightGBM':<16}"
        f"{'Delta':<12}"
    )

    for class_id in CLASSES:

        cat_score = cat_metrics["class_f1"][str(class_id)]
        lgb_score = lgb_metrics["class_f1"][str(class_id)]

        print(
            f"{CLASS_NAMES[class_id]:<12}"
            f"{cat_score:<16.6f}"
            f"{lgb_score:<16.6f}"
            f"{lgb_score - cat_score:+.6f}"
        )

    print("\nPREDICTION COMPLEMENTARITY")

    print(f"Prediction agreement:       {agreement:.4%}")
    print(f"Both correct:                {both_correct:,}")
    print(f"Both wrong:                  {both_wrong:,}")
    print(f"CatBoost only correct:       {cat_only_correct:,}")
    print(f"LightGBM only correct:       {lgb_only_correct:,}")

    print("\nFOLD COMPARISON")
    print(paired_df.to_string(index=False))

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nVALIDATION NOT READ.")
    print("TEST NOT READ.")
    print("FROZEN CATBOOST MODEL NOT MODIFIED.")
    print("EXISTING ARTIFACTS NOT MODIFIED.")

    print("=" * 72)


if __name__ == "__main__":
    main()
