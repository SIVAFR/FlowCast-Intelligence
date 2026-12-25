
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


# ============================================================
# FLOWCAST - EXTENDED RANDOM FOREST OPTIMIZATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"

# Separate output directory: existing 30m/90m results are untouched.
OUTPUT_DIR = ROOT / "outputs" / "random_forest_tuning_extended"

MODEL_DIR = OUTPUT_DIR / "models"

# Only process the missing horizons.
HORIZONS = ["60min", "120min"]

REGRESSION_TARGETS = [
    "traffic_volume",
    "avg_speed",
    "travel_time",
]

CONGESTION_TARGET = "congestion_level_derived"


# ============================================================
# RANDOM FOREST CONFIGURATIONS
# Same configurations as the original tuning script.
# ============================================================

REGRESSION_CONFIGS = {
    "RF_Baseline": {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 3,
        "max_features": 1.0,
    },
    "RF_Conservative": {
        "n_estimators": 150,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 3,
        "max_features": 0.8,
    },
    "RF_Deep": {
        "n_estimators": 150,
        "max_depth": 30,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": 0.8,
    },
    "RF_Large": {
        "n_estimators": 150,
        "max_depth": None,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": 0.8,
    },
    "RF_Regularized": {
        "n_estimators": 200,
        "max_depth": 25,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": 0.7,
    },
}

CLASSIFICATION_CONFIGS = {
    "RF_Baseline": {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 3,
        "max_features": 1.0,
        "class_weight": "balanced",
    },
    "RF_Conservative": {
        "n_estimators": 150,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 3,
        "max_features": 0.8,
        "class_weight": "balanced",
    },
    "RF_Deep": {
        "n_estimators": 150,
        "max_depth": 30,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "class_weight": "balanced",
    },
    "RF_Large": {
        "n_estimators": 150,
        "max_depth": None,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "class_weight": "balanced",
    },
    "RF_Regularized": {
        "n_estimators": 200,
        "max_depth": 25,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": 0.7,
        "class_weight": "balanced_subsample",
    },
}


# ============================================================
# FEATURE SELECTION
# Same feature-selection logic as the original script.
# ============================================================

def get_feature_columns(df):

    excluded = {
        "timestamp",
        "target_timestamp",
        "road_name",
        "road_id.1",
        "road_name.1",
    }

    return [
        column
        for column in df.columns
        if column not in excluded
        and not column.startswith("target_")
    ]


# ============================================================
# PREPROCESSING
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
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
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

def regression_metrics(actual, predicted):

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


def classification_metrics(actual, predicted):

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
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "labels": [str(label) for label in labels],
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=labels,
        ).tolist(),
    }


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    pipeline,
    task_name,
    horizon,
    model_name,
):

    model = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False,
    )

    importance_df["feature"] = (
        importance_df["feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )

    output_file = (
        OUTPUT_DIR
        / f"importance_{task_name}_{horizon}_{model_name}.csv"
    )

    importance_df.to_csv(
        output_file,
        index=False,
    )

    return importance_df


# ============================================================
# TRAIN AND TUNE REGRESSION
# ============================================================

def tune_regression(
    horizon,
    target,
    train_df,
    validation_df,
    feature_columns,
):

    target_column = f"target_{target}_{horizon}"

    X_train = train_df[feature_columns]
    X_val = validation_df[feature_columns]

    y_train = train_df[target_column]
    y_val = validation_df[target_column]

    best_score = float("inf")
    best_model = None
    best_name = None
    best_metrics = None

    results = {}

    print(f"\nREGRESSION TARGET: {target}")

    for model_name, config in REGRESSION_CONFIGS.items():

        print(f"\nTesting {model_name}...")

        preprocessor = build_preprocessor(X_train)

        model = RandomForestRegressor(
            **config,
            n_jobs=-1,
            random_state=42,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        metrics = regression_metrics(
            y_val,
            predictions,
        )

        results[model_name] = metrics

        print(
            f"MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"MAPE: {metrics['MAPE_percent']:.2f}% | "
            f"R2: {metrics['R2']:.4f}"
        )

        # MAE is the selection metric.
        if metrics["MAE"] < best_score:

            best_score = metrics["MAE"]
            best_model = pipeline
            best_name = model_name
            best_metrics = metrics

    model_path = (
        MODEL_DIR
        / f"best_{target}_{horizon}.joblib"
    )

    joblib.dump(best_model, model_path)

    importance_df = save_feature_importance(
        best_model,
        target,
        horizon,
        best_name,
    )

    print("\nBEST MODEL:", best_name)
    print("BEST MAE:", round(best_score, 4))
    print("Saved:", model_path)

    print("\nTOP 10 FEATURES")

    print(
        importance_df.head(10).to_string(index=False)
    )

    return {
        "best_model": best_name,
        "best_metrics": best_metrics,
        "all_configurations": results,
        "model_path": str(model_path),
    }


# ============================================================
# TRAIN AND TUNE CONGESTION CLASSIFICATION
# ============================================================

def tune_congestion(
    horizon,
    train_df,
    validation_df,
    feature_columns,
):

    target_column = (
        f"target_{CONGESTION_TARGET}_{horizon}"
    )

    X_train = train_df[feature_columns]
    X_val = validation_df[feature_columns]

    y_train = train_df[target_column]
    y_val = validation_df[target_column]

    best_score = -1
    best_model = None
    best_name = None
    best_metrics = None

    results = {}

    print("\nCONGESTION CLASSIFICATION")

    for model_name, config in CLASSIFICATION_CONFIGS.items():

        print(f"\nTesting {model_name}...")

        preprocessor = build_preprocessor(X_train)

        model = RandomForestClassifier(
            **config,
            n_jobs=-1,
            random_state=42,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        metrics = classification_metrics(
            y_val,
            predictions,
        )

        results[model_name] = metrics

        print(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Balanced Accuracy: "
            f"{metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f}"
        )

        # Macro F1 is the selection metric.
        if metrics["f1_macro"] > best_score:

            best_score = metrics["f1_macro"]
            best_model = pipeline
            best_name = model_name
            best_metrics = metrics

    model_path = (
        MODEL_DIR
        / f"best_congestion_{horizon}.joblib"
    )

    joblib.dump(best_model, model_path)

    importance_df = save_feature_importance(
        best_model,
        "congestion",
        horizon,
        best_name,
    )

    print("\nBEST MODEL:", best_name)
    print("BEST MACRO F1:", round(best_score, 4))
    print("Saved:", model_path)

    print("\nTOP 10 FEATURES")

    print(
        importance_df.head(10).to_string(index=False)
    )

    return {
        "best_model": best_name,
        "best_metrics": best_metrics,
        "all_configurations": results,
        "model_path": str(model_path),
    }


# ============================================================
# PROCESS ONE HORIZON
# ============================================================

def process_horizon(horizon):

    print("\n" + "=" * 70)
    print(f"EXTENDED RANDOM FOREST OPTIMIZATION: {horizon.upper()}")
    print("=" * 70)

    folder = DATA_DIR / horizon

    train_path = folder / "train.csv"
    validation_path = folder / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {validation_path}"
        )

    train_df = pd.read_csv(train_path)

    validation_df = pd.read_csv(validation_path)

    feature_columns = get_feature_columns(train_df)

    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Features:", len(feature_columns))

    missing_features = [
        column
        for column in feature_columns
        if column not in validation_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing validation features: {missing_features}"
        )

    required_targets = [
        f"target_{target}_{horizon}"
        for target in REGRESSION_TARGETS
    ]

    required_targets.append(
        f"target_{CONGESTION_TARGET}_{horizon}"
    )

    for target_column in required_targets:

        if target_column not in train_df.columns:
            raise ValueError(
                f"Missing training target: {target_column}"
            )

        if target_column not in validation_df.columns:
            raise ValueError(
                f"Missing validation target: {target_column}"
            )

        if train_df[target_column].isna().any():
            raise ValueError(
                f"Missing values in training target: {target_column}"
            )

        if validation_df[target_column].isna().any():
            raise ValueError(
                f"Missing values in validation target: {target_column}"
            )

    horizon_results = {
        "horizon": horizon,
        "regression": {},
        "congestion_classification": {},
    }

    for target in REGRESSION_TARGETS:

        horizon_results["regression"][target] = (
            tune_regression(
                horizon,
                target,
                train_df,
                validation_df,
                feature_columns,
            )
        )

    horizon_results["congestion_classification"] = (
        tune_congestion(
            horizon,
            train_df,
            validation_df,
            feature_columns,
        )
    )

    return horizon_results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FLOWCAST - EXTENDED RANDOM FOREST OPTIMIZATION")
    print("=" * 70)

    print("Horizons:", HORIZONS)
    print("Output directory:", OUTPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    for horizon in HORIZONS:

        results = process_horizon(horizon)

        all_results.append(results)

    report = {
        "project": "FlowCast",
        "stage": "Extended Random Forest Optimization",
        "horizons": HORIZONS,
        "evaluation": "Validation only",
        "test_data_used": False,
        "original_30min_90min_results_modified": False,
        "selection_metrics": {
            "regression": "MAE",
            "congestion": "Macro F1",
        },
        "horizon_results": all_results,
    }

    report_path = (
        OUTPUT_DIR / "random_forest_tuning_extended_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # SUMMARY TABLE
    # --------------------------------------------------------

    summary_rows = []

    for horizon_result in all_results:

        horizon = horizon_result["horizon"]

        for target, result in (
            horizon_result["regression"].items()
        ):

            summary_rows.append({
                "horizon": horizon,
                "task": target,
                "best_model": result["best_model"],
                **result["best_metrics"],
            })

        congestion = (
            horizon_result["congestion_classification"]
        )

        summary_rows.append({
            "horizon": horizon,
            "task": "congestion",
            "best_model": congestion["best_model"],
            **congestion["best_metrics"],
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        OUTPUT_DIR / "random_forest_best_models_extended.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("EXTENDED RANDOM FOREST OPTIMIZATION COMPLETED")
    print("=" * 70)

    print("\nBEST MODEL SUMMARY")

    print(
        summary_df.to_string(index=False)
    )

    print("\nReport:", report_path)
    print("Summary:", summary_path)
    print("Saved models:", MODEL_DIR)

    print("\nOnly 60min and 120min datasets were used.")
    print("Validation data used for model selection.")
    print("Test datasets remain untouched.")
    print("Original 30min/90min outputs were not modified.")


if __name__ == "__main__":
    main()
