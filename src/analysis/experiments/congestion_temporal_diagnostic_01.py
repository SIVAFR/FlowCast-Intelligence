
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/model_ready/30min/train.csv"
OOF_PATH = ROOT / "outputs/congestion_oof_meta_experiment_01/oof_predictions.csv"
VAL_PATH = ROOT / "outputs/congestion_oof_meta_experiment_01/validation_predictions.csv"

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]
CLASS_IDS = [0, 1, 2, 3]


def normalize_labels(values):
    mapping = {
        "free-flow": 0,
        "free flow": 0,
        "moderate": 1,
        "heavy": 2,
        "severe": 3,
    }

    result = []
    for value in values:
        if pd.isna(value):
            result.append(np.nan)
        elif isinstance(value, (int, np.integer)):
            result.append(int(value))
        elif isinstance(value, (float, np.floating)) and value.is_integer():
            result.append(int(value))
        else:
            result.append(mapping.get(str(value).strip().lower(), np.nan))

    return np.asarray(result, dtype=float)


def print_class_distribution(y, title):
    print(f"\n{'=' * 75}")
    print(title)
    print("=" * 75)

    valid = y[~np.isnan(y)].astype(int)
    counts = pd.Series(valid).value_counts().reindex(CLASS_IDS, fill_value=0)

    for class_id, name in enumerate(CLASS_NAMES):
        count = int(counts[class_id])
        percentage = count / max(len(valid), 1) * 100
        print(f"{name:12s}: {count:7,d} ({percentage:6.2f}%)")

    print(f"{'TOTAL':12s}: {len(valid):7,d}")


def print_model_metrics(y, pred, title, probabilities=None):
    valid = (~np.isnan(y)) & (~np.isnan(pred))
    y = y[valid].astype(int)
    pred = pred[valid].astype(int)

    print(f"\n--- {title} ---")
    print(f"Rows: {len(y):,}")
    print(f"Macro-F1: {f1_score(y, pred, average='macro'):.6f}")

    print("\nClass-wise report:")
    print(
        classification_report(
            y,
            pred,
            labels=CLASS_IDS,
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=4,
        )
    )

    print("Confusion matrix (actual rows × predicted columns):")
    print(
        pd.DataFrame(
            confusion_matrix(y, pred, labels=CLASS_IDS),
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        )
    )

    if probabilities is not None:
        probabilities = probabilities[valid]
        probabilities = np.clip(probabilities, 1e-8, 1.0)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

        try:
            print(f"Log loss: {log_loss(y, probabilities, labels=CLASS_IDS):.6f}")
        except ValueError:
            print("Log loss: unavailable")


def main():
    for path in [TRAIN_PATH, OOF_PATH, VAL_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    oof = pd.read_csv(OOF_PATH, low_memory=False)
    val = pd.read_csv(VAL_PATH, low_memory=False)

    print("FLOWCAST — CHRONOLOGICAL DIAGNOSTIC")
    print("Read-only: no training, model changes, or test-set access.")
    print(f"\nOOF columns: {oof.columns.tolist()}")
    print(f"Validation columns: {val.columns.tolist()}")

    # Reconstruct the three chronological windows from training timestamps.
    timestamps = pd.to_datetime(train["timestamp"], errors="coerce")
    unique_times = np.sort(timestamps.dropna().unique())

    if len(unique_times) == 0:
        raise ValueError("No valid training timestamps found.")

    n = len(unique_times)
    boundaries = [
        unique_times[int(n * 0.70)],
        unique_times[int(n * 0.80)],
        unique_times[int(n * 0.90)],
        unique_times[-1] + np.timedelta64(1, "ns"),
    ]

    oof["timestamp"] = pd.to_datetime(oof["timestamp"], errors="coerce")

    conditions = [
        (oof["timestamp"] >= boundaries[0]) & (oof["timestamp"] < boundaries[1]),
        (oof["timestamp"] >= boundaries[1]) & (oof["timestamp"] < boundaries[2]),
        (oof["timestamp"] >= boundaries[2]) & (oof["timestamp"] < boundaries[3]),
    ]

    oof["diagnostic_fold"] = np.select(
        conditions,
        ["Fold 1", "Fold 2", "Fold 3"],
        default="UNASSIGNED",
    )

    y_oof = normalize_labels(oof["actual"])
    oof["actual_id"] = y_oof

    probability_columns = [
        f"blend_p{i}" for i in CLASS_IDS
    ]

    if not all(column in oof.columns for column in probability_columns):
        raise ValueError(
            f"Expected OOF probability columns: {probability_columns}"
        )

    oof_probabilities = oof[probability_columns].to_numpy(dtype=float)

    oof_prediction_column = (
        "base_prediction"
        if "base_prediction" in oof.columns
        else None
    )

    if oof_prediction_column is None:
        oof["blend_prediction"] = np.argmax(oof_probabilities, axis=1)
        oof_prediction_column = "blend_prediction"

    oof_predictions = normalize_labels(oof[oof_prediction_column])

    # Per-fold diagnostics.
    for fold_name in ["Fold 1", "Fold 2", "Fold 3"]:
        subset = oof["diagnostic_fold"].eq(fold_name).to_numpy()
        fold_data = oof.loc[subset]

        if fold_data.empty:
            print(f"\nWARNING: {fold_name} has no assigned rows.")
            continue

        y = y_oof[subset]
        pred = oof_predictions[subset]
        probs = oof_probabilities[subset]

        print(f"\n\n{'#' * 75}")
        print(f"{fold_name.upper()}")
        print("#" * 75)
        print(f"Time range: {fold_data['timestamp'].min()} to {fold_data['timestamp'].max()}")

        print_class_distribution(y, f"{fold_name} — actual class distribution")
        print_model_metrics(y, pred, f"{fold_name} — blend", probs)

    # Combined OOF diagnostics.
    assigned = oof["diagnostic_fold"].ne("UNASSIGNED").to_numpy()

    print_class_distribution(
        y_oof[assigned],
        "COMBINED OOF — actual class distribution",
    )
    print_model_metrics(
        y_oof[assigned],
        oof_predictions[assigned],
        "COMBINED OOF — blend",
        oof_probabilities[assigned],
    )

    # Validation distribution and available prediction columns.
    val_y = normalize_labels(val["actual"])
    print_class_distribution(val_y, "VALIDATION — actual class distribution")

    print("\n\nVALIDATION PREDICTION CHECK")
    prediction_candidates = [
        "base_prediction",
        "baseline_prediction",
        "blend_prediction",
        "meta_prediction",
    ]

    for column in prediction_candidates:
        if column not in val.columns:
            continue

        pred = normalize_labels(val[column])

        if column == "meta_prediction":
            probs = None
        else:
            probs = None
            candidate_probs = [f"blend_p{i}" for i in CLASS_IDS]

            if all(c in val.columns for c in candidate_probs):
                probs = val[candidate_probs].to_numpy(dtype=float)

        print_model_metrics(
            val_y,
            pred,
            f"Validation — {column}",
            probs,
        )

    print("\n\nDIAGNOSTIC COMPLETE.")
    print("No model was trained or modified. No test data was accessed.")


if __name__ == "__main__":
    main()
