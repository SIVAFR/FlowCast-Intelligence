
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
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

from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor, CatBoostClassifier

warnings.filterwarnings("ignore")


# ============================================================
# FLOWCAST - ADVANCED MODEL COMPETITION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"

RF_MODEL_DIR = (
    ROOT / "outputs" / "random_forest_tuning_extended" / "models"
)

OUTPUT_DIR = ROOT / "outputs" / "advanced_models_extended"
MODEL_DIR = OUTPUT_DIR / "models"

HORIZONS = ["60min", "120min"]

REGRESSION_TARGETS = [
    "traffic_volume",
    "avg_speed",
    "travel_time",
]

CONGESTION_TARGET = "congestion_level_derived"

RANDOM_STATE = 42


# ============================================================
# FEATURE SELECTION
# ============================================================

EXCLUDED_COLUMNS = {
    "timestamp",
    "target_timestamp",
    "road_name",
    "road_id.1",
    "road_name.1",
    "vehicle_count",
}


def get_feature_columns(df):

    return [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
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
                    SimpleImputer(strategy="median")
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
                sparse_output=False
            )

        except TypeError:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False
            )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                ("encoder", encoder),
            ]
        )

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
# REGRESSION MODEL FACTORY
# ============================================================

def get_regression_models():

    return {

        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300,
            max_features=0.9,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0
        ),

        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=-1
        ),

        "CatBoost": CatBoostRegressor(
            iterations=300,
            depth=8,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=RANDOM_STATE
        ),
    }


# ============================================================
# CLASSIFICATION MODEL FACTORY
# ============================================================

def get_classification_models():

    return {

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            max_features=0.9,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=-1
        ),

        "CatBoost": CatBoostClassifier(
            iterations=300,
            depth=8,
            learning_rate=0.05,
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
    }


# ============================================================
# REGRESSION METRICS
# ============================================================

def regression_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)

    if len(actual) != len(predicted):
        raise ValueError(
            f"Regression prediction length mismatch: "
            f"{len(actual)} actual vs {len(predicted)} predicted"
        )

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
            np.sqrt(mean_squared_error(actual, predicted))
        ),

        "MAPE_percent": mape,

        "R2": float(
            r2_score(actual, predicted)
        ),
    }


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(actual, predicted):

    # FIX: Flatten nested CatBoost / sklearn predictions.
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    if len(actual) != len(predicted):
        raise ValueError(
            f"Classification prediction length mismatch: "
            f"{len(actual)} actual vs {len(predicted)} predicted"
        )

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

        "labels": [
            str(label) for label in labels
        ],

        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=labels
        ).tolist(),
    }


# ============================================================
# TRAIN REGRESSION MODELS
# ============================================================

def train_regression(
    horizon,
    target,
    train_df,
    validation_df,
    features
):

    print("\n" + "-" * 65)
    print(f"REGRESSION: {target} | {horizon}")
    print("-" * 65)

    target_column = f"target_{target}_{horizon}"

    X_train = train_df[features]
    X_val = validation_df[features]

    y_train = train_df[target_column]
    y_val = validation_df[target_column]

    results = {}

    best_score = float("inf")
    best_name = None
    best_pipeline = None

    for model_name, model in get_regression_models().items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        metrics = regression_metrics(
            y_val,
            predictions
        )

        results[model_name] = metrics

        print(
            f"MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"MAPE: {metrics['MAPE_percent']:.2f}% | "
            f"R2: {metrics['R2']:.4f}"
        )

        if metrics["MAE"] < best_score:

            best_score = metrics["MAE"]
            best_name = model_name
            best_pipeline = pipeline

    # --------------------------------------------------------
    # RANDOM FOREST BENCHMARK
    # --------------------------------------------------------

    rf_path = (
        RF_MODEL_DIR
        / f"best_{target}_{horizon}.joblib"
    )

    if rf_path.exists():

        print("\nEvaluating tuned Random Forest benchmark...")

        rf_pipeline = joblib.load(rf_path)

        rf_predictions = rf_pipeline.predict(X_val)

        rf_metrics = regression_metrics(
            y_val,
            rf_predictions
        )

        results["TunedRandomForest"] = rf_metrics

        print(
            f"RF MAE: {rf_metrics['MAE']:.4f} | "
            f"RMSE: {rf_metrics['RMSE']:.4f} | "
            f"MAPE: {rf_metrics['MAPE_percent']:.2f}%"
        )

        if rf_metrics["MAE"] < best_score:

            best_score = rf_metrics["MAE"]
            best_name = "TunedRandomForest"
            best_pipeline = rf_pipeline

    else:

        print(
            "WARNING: Tuned RF benchmark not found:",
            rf_path
        )

    if best_pipeline is None:
        raise RuntimeError(
            f"No regression model was successfully trained "
            f"for {target} at {horizon}."
        )

    model_path = (
        MODEL_DIR
        / f"best_{target}_{horizon}.joblib"
    )

    joblib.dump(best_pipeline, model_path)

    print("\nBEST REGRESSION MODEL:", best_name)
    print("BEST MAE:", round(best_score, 4))
    print("Saved:", model_path)

    return {
        "task": "regression",
        "target": target,
        "horizon": horizon,
        "winner": best_name,
        "best_MAE": float(best_score),
        "models": results,
        "model_path": str(model_path),
    }


# ============================================================
# TRAIN CONGESTION CLASSIFIERS
# ============================================================

def train_classification(
    horizon,
    train_df,
    validation_df,
    features
):

    print("\n" + "-" * 65)
    print(f"CONGESTION CLASSIFICATION | {horizon}")
    print("-" * 65)

    target_column = (
        f"target_{CONGESTION_TARGET}_{horizon}"
    )

    X_train = train_df[features]
    X_val = validation_df[features]

    y_train = train_df[target_column].astype(str)
    y_val = validation_df[target_column].astype(str)

    # --------------------------------------------------------
    # XGBOOST LABEL ENCODING
    # --------------------------------------------------------

    label_encoder = LabelEncoder()

    y_train_encoded = label_encoder.fit_transform(y_train)

    missing_validation_classes = sorted(
        set(y_val.unique()) - set(label_encoder.classes_)
    )

    if missing_validation_classes:

        raise ValueError(
            "Validation contains congestion classes absent "
            "from training: "
            f"{missing_validation_classes}"
        )

    results = {}

    best_score = -1.0
    best_name = None
    best_pipeline = None
    best_encoded_labels = False

    # --------------------------------------------------------
    # MODEL COMPETITION
    # --------------------------------------------------------

    for model_name, model in get_classification_models().items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("model", model),
            ]
        )

        if model_name == "XGBoost":

            pipeline.fit(
                X_train,
                y_train_encoded
            )

            encoded_predictions = np.asarray(
                pipeline.predict(X_val)
            ).reshape(-1).astype(int)

            predictions = label_encoder.inverse_transform(
                encoded_predictions
            )

            uses_encoded_labels = True

        else:

            pipeline.fit(
                X_train,
                y_train
            )

            # FIX: normalize every classifier's output shape.
            predictions = np.asarray(
                pipeline.predict(X_val)
            ).reshape(-1).astype(str)

            uses_encoded_labels = False

        metrics = classification_metrics(
            y_val.to_numpy(),
            predictions
        )

        results[model_name] = metrics

        print(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Balanced Accuracy: "
            f"{metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f}"
        )

        if metrics["f1_macro"] > best_score:

            best_score = metrics["f1_macro"]
            best_name = model_name
            best_pipeline = pipeline
            best_encoded_labels = uses_encoded_labels

    # --------------------------------------------------------
    # RANDOM FOREST BENCHMARK
    # --------------------------------------------------------

    rf_path = (
        RF_MODEL_DIR
        / f"best_congestion_{horizon}.joblib"
    )

    if rf_path.exists():

        print("\nEvaluating tuned Random Forest benchmark...")

        rf_pipeline = joblib.load(rf_path)

        rf_predictions = np.asarray(
            rf_pipeline.predict(X_val)
        ).reshape(-1).astype(str)

        rf_metrics = classification_metrics(
            y_val.to_numpy(),
            rf_predictions
        )

        results["TunedRandomForest"] = rf_metrics

        print(
            f"RF Accuracy: {rf_metrics['accuracy']:.4f} | "
            f"Balanced Accuracy: "
            f"{rf_metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {rf_metrics['f1_macro']:.4f}"
        )

        if rf_metrics["f1_macro"] > best_score:

            best_score = rf_metrics["f1_macro"]
            best_name = "TunedRandomForest"
            best_pipeline = rf_pipeline
            best_encoded_labels = False

    else:

        print(
            "WARNING: Tuned RF benchmark not found:",
            rf_path
        )

    if best_pipeline is None:

        raise RuntimeError(
            f"No congestion classifier was successfully "
            f"trained for {horizon}."
        )

    # --------------------------------------------------------
    # SAVE WINNING CLASSIFIER
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"best_congestion_{horizon}.joblib"
    )

    joblib.dump(best_pipeline, model_path)

    label_map_path = None

    if best_encoded_labels:

        label_map_path = (
            MODEL_DIR
            / f"congestion_label_map_{horizon}.json"
        )

        label_map = {
            str(index): str(label)
            for index, label in enumerate(
                label_encoder.classes_
            )
        }

        with open(
            label_map_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                label_map,
                file,
                indent=4
            )

    print("\nBEST CLASSIFICATION MODEL:", best_name)
    print("BEST MACRO F1:", round(best_score, 4))
    print("Saved:", model_path)

    if label_map_path:

        print(
            "XGBoost label map saved:",
            label_map_path
        )

    return {
        "task": "congestion_classification",
        "target": CONGESTION_TARGET,
        "horizon": horizon,
        "winner": best_name,
        "best_macro_f1": float(best_score),
        "models": results,
        "model_path": str(model_path),
        "encoded_labels": best_encoded_labels,
        "label_map_path": (
            str(label_map_path)
            if label_map_path else None
        ),
    }


# ============================================================
# PROCESS ONE HORIZON
# ============================================================

def process_horizon(horizon):

    print("\n" + "=" * 70)
    print(
        f"FLOWCAST ADVANCED MODEL COMPETITION: {horizon}"
    )
    print("=" * 70)

    folder = DATA_DIR / horizon

    train_path = folder / "train.csv"
    validation_path = folder / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_path}"
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Validation data not found: {validation_path}"
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    features = get_feature_columns(train_df)

    missing = [
        col
        for col in features
        if col not in validation_df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing validation features: {missing}"
        )

    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Features:", len(features))

    results = []

    # --------------------------------------------------------
    # REGRESSION TASKS
    # --------------------------------------------------------

    for target in REGRESSION_TARGETS:

        results.append(
            train_regression(
                horizon,
                target,
                train_df,
                validation_df,
                features
            )
        )

    # --------------------------------------------------------
    # CONGESTION CLASSIFICATION
    # --------------------------------------------------------

    results.append(
        train_classification(
            horizon,
            train_df,
            validation_df,
            features
        )
    )

    return results


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("FLOWCAST - ADVANCED MODEL COMPETITION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    for horizon in HORIZONS:

        horizon_results = process_horizon(horizon)

        all_results.extend(horizon_results)

    # --------------------------------------------------------
    # SAVE DETAILED JSON REPORT
    # --------------------------------------------------------

    report = {

        "project": "FlowCast",

        "stage": "Advanced Model Competition",

        "horizons": HORIZONS,

        "evaluation": "Validation only",

        "test_data_used": False,

        "features_excluded": sorted(
            EXCLUDED_COLUMNS
        ),

        "advanced_models": [
            "ExtraTrees",
            "XGBoost",
            "LightGBM",
            "CatBoost",
            "HistGradientBoosting",
        ],

        "benchmark": "Tuned Random Forest",

        "results": all_results,
    }

    report_path = (
        OUTPUT_DIR / "advanced_models_report.json"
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
    # BUILD COMPARISON TABLE
    # --------------------------------------------------------

    rows = []

    for task_result in all_results:

        for model_name, metrics in task_result["models"].items():

            row = {

                "horizon": task_result["horizon"],

                "task": task_result["task"],

                "target": task_result["target"],

                "model": model_name,

                "is_winner": (
                    model_name == task_result["winner"]
                ),
            }

            row.update({

                key: value

                for key, value in metrics.items()

                if key not in [
                    "labels",
                    "confusion_matrix"
                ]
            })

            rows.append(row)

    comparison = pd.DataFrame(rows)

    comparison_path = (
        OUTPUT_DIR / "advanced_models_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ADVANCED MODEL COMPETITION COMPLETED")
    print("=" * 70)

    print("\nMODEL COMPARISON:")

    print(
        comparison.to_string(index=False)
    )

    print("\nJSON report:", report_path)

    print("CSV comparison:", comparison_path)

    print("\nWinning models saved in:", MODEL_DIR)

    print(
        "\nValidation data was used for model selection."
    )

    print(
        "Test datasets remain untouched."
    )


if __name__ == "__main__":
    main()
