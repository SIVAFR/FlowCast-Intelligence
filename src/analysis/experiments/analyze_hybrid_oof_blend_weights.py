
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "outputs/hybrid_v2_oof_baseline_01/"
    "hybrid_oof_predictions.csv"
)

OUTPUT = (
    ROOT / "outputs/hybrid_v2_blend_weight_analysis_01"
)

CLASSES = [0, 1, 2, 3]
CAT_COLUMNS = [f"cat_p{i}" for i in CLASSES]
ORD_COLUMNS = [f"ordinal_p{i}" for i in CLASSES]

def score(y, p):
    return float(f1_score(
        y, p,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    ))

def evaluate(frame, cat_weight):
    cat = frame[CAT_COLUMNS].to_numpy(dtype=float)
    ordinal = frame[ORD_COLUMNS].to_numpy(dtype=float)
    y = frame["actual"].to_numpy(dtype=int)

    probabilities = (
        cat_weight * cat
        + (1.0 - cat_weight) * ordinal
    )

    predictions = probabilities.argmax(axis=1)

    class_scores = f1_score(
        y, predictions,
        labels=CLASSES,
        average=None,
        zero_division=0,
    )

    return {
        "catboost_weight": float(cat_weight),
        "ordinal_weight": float(1.0 - cat_weight),
        "macro_f1": score(y, predictions),
        "free_flow_f1": float(class_scores[0]),
        "moderate_f1": float(class_scores[1]),
        "heavy_f1": float(class_scores[2]),
        "severe_f1": float(class_scores[3]),
        "rows": int(len(frame)),
    }

def main():
    print("=" * 72)
    print("HYBRID OOF - BLEND WEIGHT GENERALIZATION TEST")
    print("=" * 72)
    print("Input: existing training-only OOF predictions")
    print("Validation: NOT READ")
    print("Test: NOT READ")
    print("Models: NOT TRAINED OR MODIFIED")

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    df = pd.read_csv(INPUT)

    required = (
        ["fold", "actual"]
        + CAT_COLUMNS
        + ORD_COLUMNS
    )

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Missing OOF values detected.")

    if set(df["fold"].unique()) != {1, 2, 3, 4}:
        raise ValueError("Expected exactly four OOF folds.")

    # Folds 1-3 are used only to select a weight.
    selection = df[df["fold"].isin([1, 2, 3])].copy()

    # Fold 4 is held untouched until the selected weight is fixed.
    holdout = df[df["fold"] == 4].copy()

    if selection.empty or holdout.empty:
        raise ValueError("Selection or holdout partition is empty.")

    results = []

    for weight in np.round(
        np.arange(0.0, 1.0001, 0.025), 3
    ):
        result = evaluate(selection, weight)
        result["evaluation_partition"] = "folds_1_to_3"
        results.append(result)

    sweep = pd.DataFrame(results)

    # Deterministic tie-break: prefer the weight closest to 0.60.
    sweep["distance_from_original"] = (
        sweep["catboost_weight"] - 0.60
    ).abs()

    sweep = sweep.sort_values(
        ["macro_f1", "distance_from_original"],
        ascending=[False, True],
    )

    selected_weight = float(
        sweep.iloc[0]["catboost_weight"]
    )

    # Evaluate the chosen weight once on Fold 4.
    holdout_weights = [
        0.0,
        0.4,
        0.6,
        selected_weight,
        1.0,
    ]

    holdout_results = []

    for weight in sorted(set(holdout_weights)):
        result = evaluate(holdout, weight)
        result["evaluation_partition"] = "fold_4_holdout"
        holdout_results.append(result)

    holdout_table = pd.DataFrame(holdout_results)

    # Also show the original and component scores by fold.
    fold_results = []

    for fold in [1, 2, 3, 4]:
        part = df[df["fold"] == fold]

        for weight, name in [
            (1.0, "CatBoost only"),
            (0.6, "Original 60:40"),
            (selected_weight, "Selected on folds 1-3"),
            (0.0, "Ordinal only"),
        ]:
            result = evaluate(part, weight)
            result["fold"] = fold
            result["blend"] = name
            fold_results.append(result)

    fold_table = pd.DataFrame(fold_results)

    OUTPUT.mkdir(parents=True, exist_ok=False)

    sweep.to_csv(
        OUTPUT / "selection_weight_sweep.csv",
        index=False,
    )

    holdout_table.to_csv(
        OUTPUT / "fold4_holdout_results.csv",
        index=False,
    )

    fold_table.to_csv(
        OUTPUT / "per_fold_blend_results.csv",
        index=False,
    )

    original_holdout = evaluate(holdout, 0.60)
    selected_holdout = evaluate(
        holdout, selected_weight
    )
    cat_holdout = evaluate(holdout, 1.0)

    summary = {
        "experiment": "hybrid_oof_blend_weight_generalization",
        "data_scope": "existing_training_only_oof_predictions",
        "validation_accessed": False,
        "test_accessed": False,
        "models_modified": False,
        "selection_folds": [1, 2, 3],
        "untouched_holdout_fold": 4,
        "selected_catboost_weight": selected_weight,
        "selected_ordinal_weight": 1.0 - selected_weight,
        "selection_macro_f1": float(
            sweep.iloc[0]["macro_f1"]
        ),
        "fold4_original_60_40": original_holdout,
        "fold4_selected_weight": selected_holdout,
        "fold4_catboost_only": cat_holdout,
        "selected_weight_beats_original_on_fold4": (
            selected_holdout["macro_f1"]
            > original_holdout["macro_f1"]
        ),
        "selected_weight_beats_catboost_on_fold4": (
            selected_holdout["macro_f1"]
            > cat_holdout["macro_f1"]
        ),
    }

    with open(
        OUTPUT / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print("\nSELECTED USING FOLDS 1-3")
    print("CatBoost weight:", selected_weight)
    print("Ordinal weight:", 1.0 - selected_weight)
    print(
        "Selection Macro-F1:",
        f"{summary['selection_macro_f1']:.6f}",
    )

    print("\nUNTOUCHED FOLD 4")
    print(holdout_table.to_string(index=False))

    print("\nOUTPUT:")
    print(OUTPUT)

    print("\nNo validation or test data accessed.")
    print("No model or existing artifact modified.")

if __name__ == "__main__":
    main()
