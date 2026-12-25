
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    confusion_matrix,
    classification_report,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "outputs/congestion_gru_classifier_oof_recovery_01/"
    "aligned_hybrid_gru_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs/congestion_gru_diagnostics_01"

CLASSES = [0, 1, 2, 3]
CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]
GRU_WEIGHT = 0.20


def get_metrics(y, probabilities):
    predictions = probabilities.argmax(axis=1)

    one_hot = np.eye(4)[y]

    return {
        "macro_f1": float(f1_score(
            y, predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )),
        "accuracy": float(np.mean(predictions == y)),
        "log_loss": float(log_loss(
            y, probabilities, labels=CLASSES
        )),
        "multiclass_brier": float(np.mean(
            np.sum((probabilities - one_hot) ** 2, axis=1)
        )),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True)

    df = pd.read_csv(INPUT_FILE)

    required = (
        ["actual", "fold"]
        + [f"hybrid_p{i}" for i in CLASSES]
        + [f"gru_p{i}" for i in CLASSES]
    )

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    y_all = df["actual"].to_numpy(dtype=int)

    if not np.isin(y_all, CLASSES).all():
        raise ValueError("Unexpected actual class values.")

    hybrid_all = df[
        [f"hybrid_p{i}" for i in CLASSES]
    ].to_numpy(dtype=float)

    gru_all = df[
        [f"gru_p{i}" for i in CLASSES]
    ].to_numpy(dtype=float)

    blend_all = (
        (1 - GRU_WEIGHT) * hybrid_all
        + GRU_WEIGHT * gru_all
    )

    metric_rows = []
    class_rows = []
    confusion_rows = []

    groups = [
        (f"FOLD_{fold}", df["fold"].to_numpy() == fold)
        for fold in sorted(df["fold"].unique())
    ]
    groups.append(("POOLED", np.ones(len(df), dtype=bool)))

    for group_name, mask in groups:
        y = y_all[mask]

        models = {
            "hybrid": hybrid_all[mask],
            "gru": gru_all[mask],
            "hybrid_gru_20pct": blend_all[mask],
        }

        print(f"\n{'=' * 60}")
        print(group_name, "ROWS:", len(y))
        print("=" * 60)

        for model_name, probabilities in models.items():
            metrics = get_metrics(y, probabilities)

            metric_rows.append({
                "group": group_name,
                "model": model_name,
                "rows": len(y),
                **metrics,
            })

            predictions = probabilities.argmax(axis=1)

            report = classification_report(
                y,
                predictions,
                labels=CLASSES,
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0,
            )

            for class_index, class_name in enumerate(CLASS_NAMES):
                class_rows.append({
                    "group": group_name,
                    "model": model_name,
                    "class": class_index,
                    "class_name": class_name,
                    "precision": report[class_name]["precision"],
                    "recall": report[class_name]["recall"],
                    "f1": report[class_name]["f1-score"],
                    "support": report[class_name]["support"],
                })

            matrix = confusion_matrix(
                y, predictions, labels=CLASSES
            )

            for actual_class in CLASSES:
                for predicted_class in CLASSES:
                    confusion_rows.append({
                        "group": group_name,
                        "model": model_name,
                        "actual_class": actual_class,
                        "predicted_class": predicted_class,
                        "count": int(
                            matrix[actual_class, predicted_class]
                        ),
                    })

            print(
                f"{model_name}: "
                f"Macro-F1={metrics['macro_f1']:.6f}, "
                f"LogLoss={metrics['log_loss']:.6f}, "
                f"Brier={metrics['multiclass_brier']:.6f}"
            )

    metrics_df = pd.DataFrame(metric_rows)
    classes_df = pd.DataFrame(class_rows)
    confusion_df = pd.DataFrame(confusion_rows)

    metrics_df.to_csv(
        OUTPUT_DIR / "overall_metrics.csv", index=False
    )
    classes_df.to_csv(
        OUTPUT_DIR / "per_class_metrics.csv", index=False
    )
    confusion_df.to_csv(
        OUTPUT_DIR / "confusion_matrices.csv", index=False
    )

    # Directly quantify class-wise F1 changes from blending.
    hybrid_classes = classes_df[
        classes_df["model"] == "hybrid"
    ].copy()

    blend_classes = classes_df[
        classes_df["model"] == "hybrid_gru_20pct"
    ].copy()

    comparison = hybrid_classes.merge(
        blend_classes,
        on=["group", "class", "class_name"],
        suffixes=("_hybrid", "_blend"),
        validate="one_to_one",
    )

    comparison["f1_delta"] = (
        comparison["f1_blend"] - comparison["f1_hybrid"]
    )
    comparison["recall_delta"] = (
        comparison["recall_blend"] - comparison["recall_hybrid"]
    )

    comparison.to_csv(
        OUTPUT_DIR / "classwise_blend_changes.csv",
        index=False,
    )

    summary = {
        "experiment": "congestion_gru_complementarity_diagnostics",
        "input_rows": len(df),
        "gru_blend_weight": GRU_WEIGHT,
        "training_or_model_changes": False,
        "validation_accessed": False,
        "test_accessed": False,
        "outputs": [
            "overall_metrics.csv",
            "per_class_metrics.csv",
            "confusion_matrices.csv",
            "classwise_blend_changes.csv",
        ],
    }

    with open(
        OUTPUT_DIR / "diagnostic_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print("\nDiagnostics completed.")
    print("Output:", OUTPUT_DIR)
    print("\nClass-wise blend changes:")
    print(comparison[[
        "group", "class_name",
        "f1_hybrid", "f1_blend", "f1_delta",
        "recall_delta",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
