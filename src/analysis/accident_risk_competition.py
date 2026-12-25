
from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "accident_risk_competition_roadid_accidentcount"
)

HORIZONS = ["30min", "60min", "90min", "120min"]

RANDOM_STATE = 42
THRESHOLD = 0.50

# Keep road_id as a categorical feature.
# Keep current accident_count as a numeric feature.
# Exclude duplicate identity columns and timestamp metadata.
EXCLUDED_COLUMNS = {
    "road_name",
    "road_id.1",
    "road_name.1",
    "timestamp",
    "target_timestamp",
}

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_station_id",
    "weather_condition",
    "congestion_level_derived",
]


# ============================================================
# DATA LOADING AND FEATURE PREPARATION
# ============================================================

def load_data(horizon):
    horizon_dir = DATA_DIR / horizon

    train_path = horizon_dir / "train.csv"
    validation_path = horizon_dir / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing training file: {train_path}")

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Missing validation file: {validation_path}"
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    target_column = f"target_accident_risk_{horizon}"

    if target_column not in train_df.columns:
        raise ValueError(
            f"Target column missing from training data: {target_column}"
        )

    if target_column not in validation_df.columns:
        raise ValueError(
            f"Target column missing from validation data: {target_column}"
        )

    return train_df, validation_df, target_column


def prepare_features(train_df, validation_df, target_column):
    excluded = set(EXCLUDED_COLUMNS)

    # Never use target columns as model inputs.
    excluded.update(
        column
        for column in train_df.columns
        if column.startswith("target_")
    )

    # Do not include the prediction target itself.
    excluded.add(target_column)

    feature_columns = [
        column
        for column in train_df.columns
        if column not in excluded
        and column in validation_df.columns
    ]

    if not feature_columns:
        raise ValueError("No usable features were found.")

    # Ensure road_id and accident_count are included.
    required_features = ["road_id", "accident_count"]

    for column in required_features:
        if column not in feature_columns:
            raise ValueError(
                f"Required feature '{column}' is missing or excluded."
            )

    X_train = train_df[feature_columns].copy()
    X_validation = validation_df[feature_columns].copy()

    y_train = train_df[target_column].astype(int)
    y_validation = validation_df[target_column].astype(int)

    categorical_columns = [
        column
        for column in CATEGORICAL_FEATURES
        if column in feature_columns
    ]

    numeric_columns = [
        column
        for column in feature_columns
        if column not in categorical_columns
    ]

    # Convert categorical columns to strings.
    for column in categorical_columns:
        X_train[column] = (
            X_train[column].fillna("missing").astype(str)
        )
        X_validation[column] = (
            X_validation[column].fillna("missing").astype(str)
        )

    # Convert numeric columns safely.
    for column in numeric_columns:
        X_train[column] = pd.to_numeric(
            X_train[column], errors="coerce"
        )
        X_validation[column] = pd.to_numeric(
            X_validation[column], errors="coerce"
        )

    print(f"Features: {len(feature_columns)}")
    print(f"Numeric: {len(numeric_columns)}")
    print(f"Categorical: {len(categorical_columns)}")
    print(f"Categorical columns: {categorical_columns}")
    print(
        "Current accident_count included:",
        "accident_count" in feature_columns,
    )
    print("road_id included:", "road_id" in feature_columns)

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        numeric_columns,
        categorical_columns,
        feature_columns,
    )


# ============================================================
# PREPROCESSING
# ============================================================

def create_preprocessor(numeric_columns, categorical_columns):

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_models(y_train):

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())

    if positive_count == 0:
        raise ValueError("Training data contains no positive cases.")

    scale_pos_weight = negative_count / positive_count

    print(
        f"XGBoost scale_pos_weight: {scale_pos_weight:.2f}"
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        ),
    }

    return models


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, X_validation, y_validation):

    probabilities = model.predict_proba(X_validation)

    positive_class_index = list(model.classes_).index(1)
    y_probability = probabilities[:, positive_class_index]

    y_prediction = (
        y_probability >= THRESHOLD
    ).astype(int)

    roc_auc = roc_auc_score(
        y_validation,
        y_probability,
    )

    pr_auc = average_precision_score(
        y_validation,
        y_probability,
    )

    precision = precision_score(
        y_validation,
        y_prediction,
        zero_division=0,
    )

    recall = recall_score(
        y_validation,
        y_prediction,
        zero_division=0,
    )

    f1 = f1_score(
        y_validation,
        y_prediction,
        zero_division=0,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_validation,
        y_prediction,
    )

    matrix = confusion_matrix(
        y_validation,
        y_prediction,
        labels=[0, 1],
    )

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy),
        "threshold": THRESHOLD,
        "confusion_matrix": matrix.tolist(),
        "predicted_positives": int(y_prediction.sum()),
        "actual_positives": int(y_validation.sum()),
    }


# ============================================================
# RUN ONE HORIZON
# ============================================================

def run_horizon(horizon):

    print("\n" + "=" * 70)
    print(
        f"ACCIDENT RISK EXPERIMENT 3: {horizon}"
    )
    print("=" * 70)

    train_df, validation_df, target_column = load_data(
        horizon
    )

    X_train, X_validation, y_train, y_validation, \
        numeric_columns, categorical_columns, feature_columns = (
            prepare_features(
                train_df,
                validation_df,
                target_column,
            )
        )

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")
    print(f"Positive training cases: {int(y_train.sum()):,}")
    print(f"Positive validation cases: {int(y_validation.sum()):,}")

    preprocessor = create_preprocessor(
        numeric_columns,
        categorical_columns,
    )

    models = create_models(y_train)

    horizon_output = OUTPUT_DIR / "models" / horizon
    horizon_output.mkdir(parents=True, exist_ok=True)

    results = []

    for model_name, classifier in models.items():

        print(f"\nTraining {model_name}...")

        start_time = time.time()

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(
            pipeline,
            X_validation,
            y_validation,
        )

        elapsed = time.time() - start_time

        model_path = (
            horizon_output / f"{model_name.lower()}.joblib"
        )

        joblib.dump(
            {
                "pipeline": pipeline,
                "feature_columns": feature_columns,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "target_column": target_column,
                "horizon": horizon,
                "experiment": (
                    "road_id_included_current_accident_included"
                ),
            },
            model_path,
        )

        result = {
            "horizon": horizon,
            "model": model_name,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "threshold": metrics["threshold"],
            "predicted_positives": metrics["predicted_positives"],
            "actual_positives": metrics["actual_positives"],
            "training_seconds": round(elapsed, 2),
            "confusion_matrix": metrics["confusion_matrix"],
        }

        results.append(result)

        print(
            f"ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FLOWCAST — ACCIDENT RISK EXPERIMENT 3")
    print("road_id INCLUDED + current accident_count INCLUDED")
    print("=" * 70)

    print("\nData usage:")
    print("- Training split: used")
    print("- Validation split: used")
    print("- Test split: NOT loaded or used")
    print("- Threshold: 0.50")
    print("- Model parameters: unchanged")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    for horizon in HORIZONS:
        horizon_results = run_horizon(horizon)
        all_results.extend(horizon_results)

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by=["horizon", "roc_auc"],
        ascending=[True, False],
    )

    results_df.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False,
    )

    rankings_df = results_df[
        [
            "horizon",
            "model",
            "roc_auc",
            "pr_auc",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "predicted_positives",
            "actual_positives",
        ]
    ]

    rankings_df.to_csv(
        OUTPUT_DIR / "validation_rankings.csv",
        index=False,
    )

    report = {
        "project": "FlowCast",
        "experiment": (
            "road_id_included_current_accident_included"
        ),
        "description": (
            "Third accident-risk experiment. "
            "Includes road_id and current accident_count."
        ),
        "selection_split": "validation",
        "test_split_used": False,
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "horizons": HORIZONS,
        "models": [
            "RandomForest",
            "ExtraTrees",
            "XGBoost",
            "LightGBM",
        ],
        "features": {
            "road_id_included": True,
            "current_accident_count_included": True,
            "duplicate_identity_columns_excluded": True,
            "target_columns_excluded": True,
        },
        "results": all_results,
    }

    with open(
        OUTPUT_DIR / "competition_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("EXPERIMENT 3 COMPLETE")
    print("=" * 70)

    print(
        results_df[
            [
                "horizon",
                "model",
                "roc_auc",
                "pr_auc",
                "precision",
                "recall",
                "f1",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
