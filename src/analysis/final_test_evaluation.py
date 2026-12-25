
import gc
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"

ADVANCED_MODEL_DIRS = {
    "30min": ROOT / "outputs" / "advanced_models" / "models",
    "60min": ROOT / "outputs" / "advanced_models_extended" / "models",
    "90min": ROOT / "outputs" / "advanced_models" / "models",
    "120min": ROOT / "outputs" / "advanced_models_extended" / "models",
}

RF_MODEL_DIRS = {
    "30min": ROOT / "outputs" / "random_forest_tuning" / "models",
    "60min": ROOT / "outputs" / "random_forest_tuning_extended" / "models",
    "90min": ROOT / "outputs" / "random_forest_tuning" / "models",
    "120min": ROOT / "outputs" / "random_forest_tuning_extended" / "models",
}

OUTPUT_DIR = ROOT / "outputs" / "final_test_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["30min", "60min", "90min", "120min"]

REGRESSION_TARGETS = [
    "traffic_volume",
    "avg_speed",
    "travel_time",
]

CONGESTION_TARGET = "congestion_level_derived"

CLASS_LABELS = [
    "Free-flow",
    "Moderate",
    "Heavy",
    "Severe",
]

# Existing label-map convention from the project.
DEFAULT_LABEL_MAP = {
    "0": "Free-flow",
    "1": "Heavy",
    "2": "Moderate",
    "3": "Severe",
}


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def load_label_map(horizon):
    directories = [
        ADVANCED_MODEL_DIRS[horizon],
        RF_MODEL_DIRS[horizon],
    ]

    for directory in directories:
        path = directory / f"congestion_label_map_{horizon}.json"

        if path.exists():
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)

    return DEFAULT_LABEL_MAP.copy()


def get_model_features(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    if hasattr(model, "named_steps"):
        preprocessor = model.named_steps.get("preprocessor")

        if preprocessor is not None and hasattr(
            preprocessor, "feature_names_in_"
        ):
            return list(preprocessor.feature_names_in_)

    raise ValueError(
        "Could not retrieve the saved model's input feature names."
    )


def normalize_label(value, label_map):
    if pd.isna(value):
        raise ValueError("Missing congestion label encountered.")

    if isinstance(value, (int, np.integer)):
        return label_map.get(str(int(value)), str(int(value)))

    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            key = str(int(value))
            return label_map.get(key, key)

    value = str(value).strip()

    if value in label_map:
        return label_map[value]

    return value


def regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    # Project convention: exclude zero actual values from MAPE.
    nonzero_mask = actual != 0

    if nonzero_mask.any():
        mape = (
            np.mean(
                np.abs(
                    (actual[nonzero_mask] - predicted[nonzero_mask])
                    / actual[nonzero_mask]
                )
            )
            * 100
        )
    else:
        mape = np.nan

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE_percent": float(mape),
        "R2": float(r2),
        "MAPE_nonzero_rows": int(nonzero_mask.sum()),
        "test_rows": int(len(actual)),
    }


def classification_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ),
        "Macro_Precision": float(
            precision_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "Macro_Recall": float(
            recall_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "Macro_F1": float(
            f1_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "test_rows": int(len(actual)),
    }


# ============================================================
# 3. REGRESSION EVALUATION
# ============================================================

def evaluate_regression(
    horizon,
    target,
    test_data,
    source_name,
    model_directory=None,
):
    actual_column = f"target_{target}_{horizon}"

    if actual_column not in test_data.columns:
        raise ValueError(
            f"Missing actual target column: {actual_column}"
        )

    actual = test_data[actual_column].to_numpy(dtype=float)

    if source_name == "Persistence":
        # Persistence predicts that the current value continues
        # into the forecast horizon.
        predicted = test_data[target].to_numpy(dtype=float)

        feature_count = 1

    else:
        model_path = (
            model_directory
            / f"best_{target}_{horizon}.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = joblib.load(model_path)

        features = get_model_features(model)

        missing = [
            feature for feature in features
            if feature not in test_data.columns
        ]

        if missing:
            raise ValueError(
                f"{model_path.name} is missing features: {missing}"
            )

        X = test_data[features]

        predicted = model.predict(X)
        feature_count = len(features)

        del model
        del X
        gc.collect()

    metrics = regression_metrics(actual, predicted)

    return {
        "horizon": horizon,
        "target": target,
        "model": source_name,
        "feature_count": feature_count,
        **metrics,
    }


# ============================================================
# 4. CONGESTION CLASSIFICATION EVALUATION
# ============================================================

def evaluate_congestion(
    horizon,
    test_data,
    source_name,
    model_directory=None,
    label_map=None,
):
    actual_column = (
        f"target_{CONGESTION_TARGET}_{horizon}"
    )

    if actual_column not in test_data.columns:
        raise ValueError(
            f"Missing actual target column: {actual_column}"
        )

    if label_map is None:
        label_map = DEFAULT_LABEL_MAP.copy()

    actual = np.array([
        normalize_label(value, label_map)
        for value in test_data[actual_column].to_numpy()
    ])

    if source_name == "Persistence":
        predicted = np.array([
            normalize_label(value, label_map)
            for value in test_data[CONGESTION_TARGET].to_numpy()
        ])

        feature_count = 1

    else:
        model_path = (
            model_directory
            / f"best_congestion_{horizon}.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = joblib.load(model_path)

        features = get_model_features(model)

        missing = [
            feature for feature in features
            if feature not in test_data.columns
        ]

        if missing:
            raise ValueError(
                f"{model_path.name} is missing features: {missing}"
            )

        X = test_data[features]

        raw_predictions = model.predict(X)

        predicted = np.array([
            normalize_label(value, label_map)
            for value in raw_predictions
        ])

        feature_count = len(features)

        del model
        del X
        gc.collect()

    unexpected = (
        set(actual.tolist()) | set(predicted.tolist())
    ) - set(CLASS_LABELS)

    if unexpected:
        raise ValueError(
            f"Unexpected congestion labels: {unexpected}"
        )

    metrics = classification_metrics(actual, predicted)

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=CLASS_LABELS,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{label}" for label in CLASS_LABELS],
        columns=[f"Predicted_{label}" for label in CLASS_LABELS],
    )

    matrix_path = (
        OUTPUT_DIR
        / f"confusion_matrix_{horizon}_{source_name.lower()}.csv"
    )

    matrix_df.to_csv(matrix_path)

    return {
        "horizon": horizon,
        "target": CONGESTION_TARGET,
        "model": source_name,
        "feature_count": feature_count,
        **metrics,
    }


# ============================================================
# 5. FINAL TEST EVALUATION
# ============================================================

def main():
    print("=" * 70)
    print("FLOWCAST - FINAL TEST EVALUATION")
    print("=" * 70)

    print("\nEvaluation rules:")
    print("- Saved validation winners are used without retraining.")
    print("- Test data is used only for final evaluation.")
    print("- No tuning or model selection occurs here.")
    print("- Regression MAPE excludes zero actual values.")
    print("- Persistence and tuned RF are comparison baselines.")

    all_results = []

    for horizon in HORIZONS:
        print("\n" + "=" * 70)
        print(f"HORIZON: {horizon}")
        print("=" * 70)

        test_path = DATA_DIR / horizon / "test.csv"

        if not test_path.exists():
            raise FileNotFoundError(test_path)

        print(f"\nLoading test dataset: {test_path}")

        test_data = pd.read_csv(test_path)

        print(f"Test rows: {len(test_data):,}")
        print(f"Test columns: {len(test_data.columns)}")

        label_map = load_label_map(horizon)

        print("\nRegression evaluation:")

        for target in REGRESSION_TARGETS:
            print(f"\n  Target: {target}")

            # Frozen advanced-model winner.
            advanced_result = evaluate_regression(
                horizon=horizon,
                target=target,
                test_data=test_data,
                source_name="Advanced",
                model_directory=ADVANCED_MODEL_DIRS[horizon],
            )

            all_results.append(advanced_result)

            # Tuned Random Forest benchmark.
            rf_result = evaluate_regression(
                horizon=horizon,
                target=target,
                test_data=test_data,
                source_name="TunedRandomForest",
                model_directory=RF_MODEL_DIRS[horizon],
            )

            all_results.append(rf_result)

            # Persistence benchmark.
            persistence_result = evaluate_regression(
                horizon=horizon,
                target=target,
                test_data=test_data,
                source_name="Persistence",
            )

            all_results.append(persistence_result)

            print(
                f"    Advanced MAE: "
                f"{advanced_result['MAE']:.4f} | "
                f"MAPE: {advanced_result['MAPE_percent']:.2f}%"
            )

            print(
                f"    Tuned RF MAE: "
                f"{rf_result['MAE']:.4f} | "
                f"MAPE: {rf_result['MAPE_percent']:.2f}%"
            )

            print(
                f"    Persistence MAE: "
                f"{persistence_result['MAE']:.4f} | "
                f"MAPE: {persistence_result['MAPE_percent']:.2f}%"
            )

        print("\nCongestion classification evaluation:")

        for source_name, model_directory in [
            ("Advanced", ADVANCED_MODEL_DIRS[horizon]),
            ("TunedRandomForest", RF_MODEL_DIRS[horizon]),
        ]:
            result = evaluate_congestion(
                horizon=horizon,
                test_data=test_data,
                source_name=source_name,
                model_directory=model_directory,
                label_map=label_map,
            )

            all_results.append(result)

            print(
                f"  {source_name}: "
                f"Accuracy={result['Accuracy']:.4f}, "
                f"Balanced Accuracy="
                f"{result['Balanced_Accuracy']:.4f}, "
                f"Macro-F1={result['Macro_F1']:.4f}"
            )

        persistence_result = evaluate_congestion(
            horizon=horizon,
            test_data=test_data,
            source_name="Persistence",
            label_map=label_map,
        )

        all_results.append(persistence_result)

        print(
            f"  Persistence: "
            f"Accuracy={persistence_result['Accuracy']:.4f}, "
            f"Balanced Accuracy="
            f"{persistence_result['Balanced_Accuracy']:.4f}, "
            f"Macro-F1={persistence_result['Macro_F1']:.4f}"
        )

        del test_data
        gc.collect()

    # ========================================================
    # 6. SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(all_results)

    csv_path = OUTPUT_DIR / "final_test_metrics.csv"

    results_df.to_csv(csv_path, index=False)

    json_path = OUTPUT_DIR / "final_test_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            allow_nan=True,
        )

    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 70)

    print(f"\nMetrics CSV: {csv_path}")
    print(f"Report JSON: {json_path}")
    print(f"Confusion matrices: {OUTPUT_DIR}")

    print("\nFinal results:")
    print(
        results_df[
            [
                "horizon",
                "target",
                "model",
                "MAE",
                "MAPE_percent",
                "Macro_F1",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
