
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


# ============================================================
# FLOWCAST - STAGE 6: CLASSICAL ML MODELS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"
OUTPUT_DIR = ROOT / "outputs" / "classical_models"

HORIZONS = ["30min", "60min", "90min", "120min"]

REGRESSION_TARGETS = [
    "traffic_volume",
    "avg_speed",
    "travel_time",
]

CONGESTION_TARGET = "congestion_level_derived"


# ============================================================
# MODEL CONFIGURATION
# ============================================================

REGRESSION_MODELS = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42
    ),
}

CLASSIFICATION_MODELS = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    ),
}


# ============================================================
# FEATURE SELECTION
# ============================================================

def get_feature_columns(df):

    excluded = {
        "timestamp",
        "target_timestamp",
        "road_name",
        "road_id.1",
        "road_name.1",
    }

    feature_columns = []

    for column in df.columns:

        if column in excluded:
            continue

        if column.startswith("target_"):
            continue

        feature_columns.append(column)

    return feature_columns


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(X, scale_numeric=False):

    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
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
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# REGRESSION METRICS
# ============================================================

def evaluate_regression(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    nonzero = actual != 0

    mape = None

    if nonzero.any():
        mape = float(
            np.mean(
                np.abs(
                    (actual[nonzero] - predicted[nonzero])
                    / actual[nonzero]
                )
            ) * 100
        )

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "MAPE_percent": mape,
        "R2": float(
            r2_score(actual, predicted)
        ),
    }


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def evaluate_classification(actual, predicted):

    labels = sorted(
        set(actual.tolist()) | set(predicted.tolist())
    )

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ),
        "precision_macro": float(
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "labels": [str(label) for label in labels],
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=labels
        ).tolist(),
    }


# ============================================================
# REGRESSION TRAINING
# ============================================================

def train_regression_models(
    horizon,
    target,
    train_df,
    validation_df,
    feature_columns
):

    target_column = f"target_{target}_{horizon}"

    X_train = train_df[feature_columns]
    X_val = validation_df[feature_columns]

    y_train = train_df[target_column]
    y_val = validation_df[target_column]

    results = {}

    print(f"\nREGRESSION: {target}")

    for model_name, model in REGRESSION_MODELS.items():

        print(f"Training {model_name}...")

        preprocessor = build_preprocessor(
            X_train,
            scale_numeric=(model_name == "Linear Regression")
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        metrics = evaluate_regression(
            y_val,
            predictions
        )

        results[model_name] = metrics

        print(
            f"  MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"MAPE: {metrics['MAPE_percent']:.2f}% | "
            f"R2: {metrics['R2']:.4f}"
        )

    return results


# ============================================================
# CONGESTION CLASSIFICATION
# ============================================================

def train_congestion_models(
    horizon,
    train_df,
    validation_df,
    feature_columns
):

    target_column = (
        f"target_{CONGESTION_TARGET}_{horizon}"
    )

    X_train = train_df[feature_columns]
    X_val = validation_df[feature_columns]

    y_train = train_df[target_column]
    y_val = validation_df[target_column]

    results = {}

    print("\nCONGESTION CLASSIFICATION")

    for model_name, model in CLASSIFICATION_MODELS.items():

        print(f"Training {model_name}...")

        preprocessor = build_preprocessor(
            X_train,
            scale_numeric=False
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        metrics = evaluate_classification(
            y_val,
            predictions
        )

        results[model_name] = metrics

        print(
            f"  Accuracy: {metrics['accuracy']:.4f} | "
            f"Balanced Accuracy: "
            f"{metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f}"
        )

    return results


# ============================================================
# MAIN HORIZON PROCESSING
# ============================================================

def process_horizon(horizon):

    print("\n" + "=" * 65)
    print(f"CLASSICAL MODELS - {horizon.upper()}")
    print("=" * 65)

    folder = DATA_DIR / horizon

    train_df = pd.read_csv(folder / "train.csv")
    validation_df = pd.read_csv(folder / "validation.csv")

    feature_columns = get_feature_columns(train_df)

    # Ensure validation uses the same feature columns.
    missing_columns = [
        column
        for column in feature_columns
        if column not in validation_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing validation features: {missing_columns}"
        )

    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(validation_df)}")
    print(f"Features: {len(feature_columns)}")

    horizon_results = {
        "horizon": horizon,
        "training_rows": len(train_df),
        "validation_rows": len(validation_df),
        "feature_count": len(feature_columns),
        "regression": {},
        "congestion_classification": {},
    }

    for target in REGRESSION_TARGETS:

        horizon_results["regression"][target] = (
            train_regression_models(
                horizon,
                target,
                train_df,
                validation_df,
                feature_columns
            )
        )

    horizon_results["congestion_classification"] = (
        train_congestion_models(
            horizon,
            train_df,
            validation_df,
            feature_columns
        )
    )

    return horizon_results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FLOWCAST - CLASSICAL ML MODEL DEVELOPMENT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    for horizon in HORIZONS:

        results = process_horizon(horizon)

        all_results.append(results)

    report = {
        "project": "FlowCast",
        "stage": "Stage 6 - Classical ML Models",
        "evaluation_dataset": "Validation only",
        "test_data_used": False,
        "models": {
            "regression": list(REGRESSION_MODELS.keys()),
            "classification": list(CLASSIFICATION_MODELS.keys()),
        },
        "horizon_results": all_results,
    }

    report_path = (
        OUTPUT_DIR / "classical_models_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # CREATE COMPARISON CSV
    # --------------------------------------------------------

    comparison_rows = []

    for horizon_result in all_results:

        horizon = horizon_result["horizon"]

        for target, models in horizon_result["regression"].items():

            for model_name, metrics in models.items():

                comparison_rows.append({
                    "horizon": horizon,
                    "task": "regression",
                    "target": target,
                    "model": model_name,
                    **metrics,
                })

        for model_name, metrics in (
            horizon_result["congestion_classification"].items()
        ):

            comparison_rows.append({
                "horizon": horizon,
                "task": "congestion_classification",
                "target": CONGESTION_TARGET,
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
            })

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_path = (
        OUTPUT_DIR / "classical_models_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("CLASSICAL MODEL TRAINING COMPLETED")
    print("=" * 65)

    print("\nCOMPARISON RESULTS")
    print(comparison_df.to_string(index=False))

    print(f"\nJSON report: {report_path}")
    print(f"CSV comparison: {comparison_path}")

    print("\nValidation data used for evaluation.")
    print("Test datasets remain untouched.")


if __name__ == "__main__":
    main()
