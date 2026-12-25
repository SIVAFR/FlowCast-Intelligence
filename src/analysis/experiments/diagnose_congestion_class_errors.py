
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    f1_score,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/model_ready/30min/validation.csv"

CATBOOST_PATH = (
    ROOT / "outputs/catboost_final_attempt/models/30min/"
    "selected_best_model.cbm"
)

ORDINAL_DIR = ROOT / "outputs/ordinal_congestion_v2/models"

BASE_MODEL_PATH = (
    ROOT / "outputs/advanced_models/models/best_congestion_30min.joblib"
)

OUTPUT_DIR = (
    ROOT / "outputs/congestion_error_diagnostics_2026-11-10"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Free-flow", "Moderate", "Heavy", "Severe"]
CLASS_IDS = [0, 1, 2, 3]

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASS_NAMES)
}


def cumulative_to_class(q):

    q = np.minimum.accumulate(q, axis=1)

    probabilities = np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2],
    ])

    probabilities = np.clip(probabilities, 0, 1)

    probabilities /= np.maximum(
        probabilities.sum(axis=1, keepdims=True),
        1e-12,
    )

    return probabilities


def calculate_metrics(y, predictions):

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            predictions,
            labels=CLASS_IDS,
            zero_division=0,
        )
    )

    return pd.DataFrame({
        "class": CLASS_NAMES,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })


def main():

    print("=" * 70)
    print("FLOWCAST - CONGESTION CLASS ERROR DIAGNOSTICS")
    print("=" * 70)

    # --------------------------------------------------
    # 1. LOAD VALIDATION DATA
    # --------------------------------------------------

    data = pd.read_csv(DATA_PATH)

    y = data[
        "target_congestion_level_derived_30min"
    ].map(CLASS_TO_ID)

    if y.isna().any():
        raise ValueError("Unknown or missing target labels.")

    y = y.to_numpy(dtype=int)

    print("\nValidation rows:", len(data))

    # --------------------------------------------------
    # 2. LOAD CATBOOST
    # --------------------------------------------------

    print("\nLoading CatBoost...")

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(CATBOOST_PATH))

    cat_features = list(cat_model.feature_names_)

    missing = set(cat_features) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing CatBoost features: {missing}"
        )

    X_cat = data[cat_features].copy()

    for index in cat_model.get_cat_feature_indices():

        column = cat_features[index]

        X_cat[column] = (
            X_cat[column]
            .where(X_cat[column].notna(), "__MISSING__")
            .astype(str)
        )

    cat_raw = cat_model.predict_proba(X_cat)

    cat_prob = np.zeros(
        (len(data), 4),
        dtype=float,
    )

    for index, class_id in enumerate(cat_model.classes_):

        cat_prob[:, int(class_id)] = cat_raw[:, index]

    cat_pred = np.argmax(cat_prob, axis=1)

    # --------------------------------------------------
    # 3. LOAD ORDINAL XGBOOST
    # --------------------------------------------------

    print("Loading ordinal XGBoost...")

    base_model = joblib.load(BASE_MODEL_PATH)

    feature_names = list(base_model.feature_names_in_)

    missing = set(feature_names) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing ordinal features: {missing}"
        )

    X = data[feature_names]

    preprocessor = joblib.load(
        ORDINAL_DIR / "ordinal_preprocessor.joblib"
    )

    X_transformed = preprocessor.transform(X)

    cumulative = []

    for threshold in [1, 2, 3]:

        model = joblib.load(
            ORDINAL_DIR / f"ordinal_model_ge_{threshold}.joblib"
        )

        probability = model.predict_proba(
            X_transformed
        )[:, 1]

        cumulative.append(probability)

    ordinal_prob = cumulative_to_class(
        np.column_stack(cumulative)
    )

    ordinal_pred = np.argmax(
        ordinal_prob,
        axis=1,
    )

    # --------------------------------------------------
    # 4. 60:40 BLEND
    # --------------------------------------------------

    blend_prob = (
        0.60 * cat_prob
        + 0.40 * ordinal_prob
    )

    blend_pred = np.argmax(
        blend_prob,
        axis=1,
    )

    predictions = {
        "catboost": cat_pred,
        "ordinal_xgboost": ordinal_pred,
        "blend_60_40": blend_pred,
    }

    # --------------------------------------------------
    # 5. CLASS-WISE METRICS
    # --------------------------------------------------

    print("\nCLASS-WISE PERFORMANCE")

    metric_tables = []

    for model_name, pred in predictions.items():

        score = f1_score(
            y,
            pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        )

        metrics = calculate_metrics(y, pred)

        metrics.insert(0, "model", model_name)
        metrics["macro_f1"] = score

        metric_tables.append(metrics)

        print(
            f"\n{model_name} | Macro-F1: {score:.6f}"
        )

        print(
            metrics[
                ["class", "precision", "recall", "f1", "support"]
            ].to_string(index=False)
        )

        confusion = confusion_matrix(
            y,
            pred,
            labels=CLASS_IDS,
        )

        pd.DataFrame(
            confusion,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        ).to_csv(
            OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
        )

    pd.concat(
        metric_tables,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "class_wise_metrics.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. BUILD FULL PREDICTION DETAILS
    # --------------------------------------------------

    details = data.copy()

    details["actual_class"] = [
        CLASS_NAMES[value] for value in y
    ]

    for model_name, pred in predictions.items():

        details[f"{model_name}_prediction"] = [
            CLASS_NAMES[value] for value in pred
        ]

        details[f"{model_name}_correct"] = (
            pred == y
        )

    details["catboost_confidence"] = cat_prob.max(axis=1)
    details["ordinal_confidence"] = ordinal_prob.max(axis=1)
    details["blend_confidence"] = blend_prob.max(axis=1)

    details["models_disagree"] = (
        cat_pred != ordinal_pred
    )

    details["catboost_correct_ordinal_wrong"] = (
        (cat_pred == y) & (ordinal_pred != y)
    )

    details["ordinal_correct_catboost_wrong"] = (
        (ordinal_pred == y) & (cat_pred != y)
    )

    details["both_wrong"] = (
        (cat_pred != y) & (ordinal_pred != y)
    )

    details["both_correct"] = (
        (cat_pred == y) & (ordinal_pred == y)
    )

    # Save all validation rows and predictions.
    details.to_csv(
        OUTPUT_DIR / "all_validation_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. MODEL DISAGREEMENT
    # --------------------------------------------------

    print("\nMODEL DISAGREEMENT")

    disagreement = cat_pred != ordinal_pred

    disagreement_summary = {
        "total_rows": int(len(data)),
        "disagreement_rows": int(disagreement.sum()),
        "disagreement_percentage": float(
            disagreement.mean() * 100
        ),
        "catboost_correct_ordinal_wrong": int(
            details["catboost_correct_ordinal_wrong"].sum()
        ),
        "ordinal_correct_catboost_wrong": int(
            details["ordinal_correct_catboost_wrong"].sum()
        ),
        "both_wrong": int(
            details["both_wrong"].sum()
        ),
        "both_correct": int(
            details["both_correct"].sum()
        ),
    }

    print(
        json.dumps(
            disagreement_summary,
            indent=4,
        )
    )

    details.loc[disagreement].to_csv(
        OUTPUT_DIR / "model_disagreement_cases.csv",
        index=False,
    )

    # --------------------------------------------------
    # 8. ERROR BREAKDOWN BY ROAD
    # --------------------------------------------------

    if "road_id" in details.columns:

        road_results = []

        for road_id, group in details.groupby(
            "road_id",
            dropna=False,
        ):

            road_results.append({
                "road_id": str(road_id),
                "rows": len(group),

                "catboost_errors": int(
                    (~group["catboost_correct"]).sum()
                ),

                "ordinal_errors": int(
                    (~group["ordinal_xgboost_correct"]).sum()
                ),

                "blend_errors": int(
                    (~group["blend_60_40_correct"]).sum()
                ),

                "catboost_error_rate": float(
                    (~group["catboost_correct"]).mean()
                ),

                "ordinal_error_rate": float(
                    (~group["ordinal_xgboost_correct"]).mean()
                ),

                "blend_error_rate": float(
                    (~group["blend_60_40_correct"]).mean()
                ),
            })

        pd.DataFrame(road_results).sort_values(
            "blend_error_rate",
            ascending=False,
        ).to_csv(
            OUTPUT_DIR / "error_breakdown_by_road.csv",
            index=False,
        )

    # --------------------------------------------------
    # 9. ERROR BREAKDOWN BY HOUR
    # --------------------------------------------------

    if "hour" in details.columns:

        hour_results = (
            details.groupby("hour")
            .agg(
                rows=("hour", "size"),

                catboost_errors=(
                    "catboost_correct",
                    lambda values: int((~values).sum()),
                ),

                ordinal_errors=(
                    "ordinal_xgboost_correct",
                    lambda values: int((~values).sum()),
                ),

                blend_errors=(
                    "blend_60_40_correct",
                    lambda values: int((~values).sum()),
                ),
            )
            .reset_index()
        )

        hour_results["blend_error_rate"] = (
            hour_results["blend_errors"]
            / hour_results["rows"]
        )

        hour_results.to_csv(
            OUTPUT_DIR / "error_breakdown_by_hour.csv",
            index=False,
        )

    # --------------------------------------------------
    # 10. CLASSIFICATION ERROR PAIRS
    # --------------------------------------------------

    pair_results = []

    for model_name, pred in predictions.items():

        errors = pd.DataFrame({
            "actual": y,
            "predicted": pred,
        })

        errors = errors[
            errors["actual"] != errors["predicted"]
        ]

        grouped = (
            errors.groupby(["actual", "predicted"])
            .size()
            .reset_index(name="error_count")
        )

        for _, row in grouped.iterrows():

            pair_results.append({
                "model": model_name,

                "actual_class": CLASS_NAMES[
                    int(row["actual"])
                ],

                "predicted_class": CLASS_NAMES[
                    int(row["predicted"])
                ],

                "error_count": int(
                    row["error_count"]
                ),
            })

    pd.DataFrame(pair_results).to_csv(
        OUTPUT_DIR / "classification_error_pairs.csv",
        index=False,
    )

    # --------------------------------------------------
    # 11. CLASS-WISE ERROR BREAKDOWN BY HOUR
    # --------------------------------------------------

    if "hour" in details.columns:

        hour_class_results = []

        for (hour, actual_class), group in details.groupby(
            ["hour", "actual_class"],
            dropna=False,
        ):

            errors = (
                ~group["blend_60_40_correct"]
            ).sum()

            hour_class_results.append({
                "hour": int(hour),
                "actual_class": str(actual_class),
                "samples": int(len(group)),
                "errors": int(errors),
                "correct": int(len(group) - errors),
                "error_rate": float(errors / len(group)),
            })

        pd.DataFrame(
            hour_class_results
        ).sort_values(
            ["error_rate", "samples"],
            ascending=[False, False],
        ).to_csv(
            OUTPUT_DIR / "class_errors_by_hour.csv",
            index=False,
        )

    # --------------------------------------------------
    # 12. CLASS-WISE ERROR BREAKDOWN BY ROAD
    # --------------------------------------------------

    if "road_id" in details.columns:

        road_class_results = []

        for (road_id, actual_class), group in details.groupby(
            ["road_id", "actual_class"],
            dropna=False,
        ):

            errors = (
                ~group["blend_60_40_correct"]
            ).sum()

            road_class_results.append({
                "road_id": str(road_id),
                "actual_class": str(actual_class),
                "samples": int(len(group)),
                "errors": int(errors),
                "correct": int(len(group) - errors),
                "error_rate": float(errors / len(group)),
            })

        pd.DataFrame(
            road_class_results
        ).sort_values(
            ["error_rate", "samples"],
            ascending=[False, False],
        ).to_csv(
            OUTPUT_DIR / "class_errors_by_road.csv",
            index=False,
        )

    # --------------------------------------------------
    # 13. SAVE SUMMARY
    # --------------------------------------------------

    summary = {
        "validation_rows": int(len(data)),

        "catboost_macro_f1": float(
            f1_score(
                y,
                cat_pred,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        ),

        "ordinal_macro_f1": float(
            f1_score(
                y,
                ordinal_pred,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        ),

        "blend_60_40_macro_f1": float(
            f1_score(
                y,
                blend_pred,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        ),

        "disagreement": disagreement_summary,

        "validation_only": True,
        "models_modified": False,
        "test_set_used": False,
    }

    with open(
        OUTPUT_DIR / "diagnostic_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # 14. FINISH
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4,
        )
    )

    print("\nSaved diagnostic files:")

    for file_path in sorted(OUTPUT_DIR.glob("*")):
        print(" -", file_path.name)

    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
