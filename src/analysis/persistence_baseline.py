
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# FLOWCAST - STAGE 6: PERSISTENCE BASELINE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "model_ready"
OUTPUT_DIR = ROOT / "outputs" / "baseline"

HORIZONS = ["30min", "60min", "90min", "120min"]

REGRESSION_TARGETS = {
    "traffic_volume": "traffic_volume",
    "avg_speed": "avg_speed",
    "travel_time": "travel_time",
}

CONGESTION_TARGET = "congestion_level_derived"
ACCIDENT_TARGET = "accident_count"


# ============================================================
# 1. REGRESSION METRICS
# ============================================================

def regression_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    nonzero = actual != 0

    if nonzero.any():
        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
    else:
        mape = None

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE_percent": (
            float(mape) if mape is not None else None
        ),
    }


# ============================================================
# 2. CLASSIFICATION METRICS
# ============================================================

def classification_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    labels = sorted(
        set(actual.tolist()) | set(predicted.tolist())
    )

    result = {
        "accuracy": float(
            accuracy_score(actual, predicted)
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

    return result


# ============================================================
# 3. EVALUATE ONE HORIZON
# ============================================================

def evaluate_horizon(horizon):

    print("\n" + "=" * 60)
    print(f"PERSISTENCE BASELINE - {horizon.upper()}")
    print("=" * 60)

    file_path = DATA_DIR / horizon / "validation.csv"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    results = {
        "horizon": horizon,
        "validation_rows": len(df),
        "regression": {},
        "congestion": {},
        "accident_risk": {},
    }

    # --------------------------------------------------------
    # REGRESSION BASELINES
    # Prediction = current observed value
    # --------------------------------------------------------

    print("\nREGRESSION RESULTS")

    for target_name, current_column in REGRESSION_TARGETS.items():

        future_column = (
            f"target_{target_name}_{horizon}"
        )

        actual = df[future_column]
        predicted = df[current_column]

        metrics = regression_metrics(
            actual,
            predicted
        )

        results["regression"][target_name] = metrics

        print(f"\n{target_name}")

        for metric, value in metrics.items():

            if value is not None:
                print(f"{metric}: {value:.4f}")

    # --------------------------------------------------------
    # CONGESTION CLASSIFICATION
    # Prediction = current congestion category
    # --------------------------------------------------------

    print("\nCONGESTION CLASSIFICATION")

    future_congestion = (
        f"target_{CONGESTION_TARGET}_{horizon}"
    )

    congestion_metrics = classification_metrics(
        df[future_congestion],
        df[CONGESTION_TARGET]
    )

    results["congestion"] = congestion_metrics

    print(
        f"Accuracy: {congestion_metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1: {congestion_metrics['f1_macro']:.4f}"
    )

    # --------------------------------------------------------
    # ACCIDENT RISK CLASSIFICATION
    # Prediction = current accident presence
    # --------------------------------------------------------

    print("\nACCIDENT RISK CLASSIFICATION")

    future_accident_risk = (
        f"target_accident_risk_{horizon}"
    )

    actual_accident = (
        df[future_accident_risk].astype(int)
    )

    predicted_accident = (
        (df[ACCIDENT_TARGET] > 0).astype(int)
    )

    accident_metrics = classification_metrics(
        actual_accident,
        predicted_accident
    )

    # ROC-AUC is valid only when both actual classes exist.
    if actual_accident.nunique() == 2:

        accident_metrics["ROC_AUC"] = float(
            roc_auc_score(
                actual_accident,
                predicted_accident
            )
        )

    else:
        accident_metrics["ROC_AUC"] = None

    results["accident_risk"] = accident_metrics

    print(
        f"Accuracy: {accident_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: {accident_metrics['precision_macro']:.4f}"
    )

    print(
        f"Recall: {accident_metrics['recall_macro']:.4f}"
    )

    print(
        f"F1: {accident_metrics['f1_macro']:.4f}"
    )

    print(
        f"ROC-AUC: {accident_metrics['ROC_AUC']}"
    )

    return results


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("FLOWCAST - PERSISTENCE BASELINE EVALUATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    for horizon in HORIZONS:

        result = evaluate_horizon(horizon)

        all_results.append(result)

    report = {
        "project": "FlowCast",
        "stage": "Stage 6 - Persistence Baseline",
        "model": "Persistence Baseline",
        "prediction_method": (
            "Future prediction equals the current observed value."
        ),
        "evaluation_dataset": "Validation only",
        "test_data_used": False,
        "horizon_results": all_results,
    }

    report_file = OUTPUT_DIR / "persistence_baseline_report.json"

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # Compact comparison table.
    rows = []

    for result in all_results:

        row = {
            "horizon": result["horizon"],
            "rows": result["validation_rows"],
        }

        for target, metrics in result["regression"].items():

            row[f"{target}_MAE"] = metrics["MAE"]
            row[f"{target}_RMSE"] = metrics["RMSE"]

        row["congestion_accuracy"] = (
            result["congestion"]["accuracy"]
        )

        row["congestion_macro_f1"] = (
            result["congestion"]["f1_macro"]
        )

        row["accident_accuracy"] = (
            result["accident_risk"]["accuracy"]
        )

        row["accident_f1"] = (
            result["accident_risk"]["f1_macro"]
        )

        row["accident_roc_auc"] = (
            result["accident_risk"]["ROC_AUC"]
        )

        rows.append(row)

    comparison = pd.DataFrame(rows)

    comparison_file = (
        OUTPUT_DIR / "persistence_baseline_comparison.csv"
    )

    comparison.to_csv(
        comparison_file,
        index=False
    )

    print("\n" + "=" * 60)
    print("PERSISTENCE BASELINE COMPLETED")
    print("=" * 60)

    print("\nHORIZON COMPARISON")
    print(comparison.to_string(index=False))

    print(f"\nJSON report: {report_file}")
    print(f"CSV comparison: {comparison_file}")

    print("\nTest datasets were not used.")
    print("NEXT: CLASSICAL MODEL BASELINES")


if __name__ == "__main__":
    main()
