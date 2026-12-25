
from pathlib import Path
import json

import numpy as np
import pandas as pd
from catboost import CatBoost


ROOT = Path(__file__).resolve().parents[2]

VALIDATION_PATH = (
    ROOT / "data" / "model_ready" / "30min" / "validation.csv"
)

DIAGNOSTICS_PATH = (
    ROOT
    / "outputs"
    / "congestion_targeted_error_investigation"
    / "all_validation_diagnostics.csv"
)

MODEL_PATH = (
    ROOT
    / "outputs"
    / "catboost_final_attempt"
    / "models"
    / "30min"
    / "selected_best_model.cbm"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "road_hour_feature_information_audit"
)

EXPECTED_ROWS = 25787
EXPECTED_MACRO_F1 = 0.7681789301

TARGET_PAIRS = {
    "Moderate_to_Heavy": (1, 2),
    "Heavy_to_Severe": (2, 3),
    "Severe_to_Heavy": (3, 2),
}

CANDIDATE_GROUPS = [
    ("NL-004", 17, "Heavy_to_Severe"),
    ("NL-020", 17, "Heavy_to_Severe"),
    ("NL-024", 16, "Moderate_to_Heavy"),
    ("NL-024", 18, "Moderate_to_Heavy"),
    ("NL-017", 18, "Moderate_to_Heavy"),
    ("NL-025", 18, "Moderate_to_Heavy"),
]

KEY_COLUMNS = [
    "road_id",
    "timestamp",
]


def load_inputs():
    for path in [
        VALIDATION_PATH,
        DIAGNOSTICS_PATH,
        MODEL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    validation = pd.read_csv(VALIDATION_PATH)
    diagnostics = pd.read_csv(DIAGNOSTICS_PATH)

    for frame, name in [
        (validation, "validation"),
        (diagnostics, "diagnostics"),
    ]:
        missing = [
            column for column in KEY_COLUMNS
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{name} is missing join columns: {missing}"
            )

        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            errors="coerce",
        )

    required_diagnostics = [
        "actual_class",
        "current_prediction",
    ]

    missing = [
        column for column in required_diagnostics
        if column not in diagnostics.columns
    ]

    if missing:
        raise ValueError(
            f"Diagnostics missing columns: {missing}"
        )

    if validation[KEY_COLUMNS].isna().any().any():
        raise ValueError("Validation contains invalid join keys.")

    if diagnostics[KEY_COLUMNS].isna().any().any():
        raise ValueError("Diagnostics contain invalid join keys.")

    if validation.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Validation join keys are not unique."
        )

    if diagnostics.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Diagnostics join keys are not unique."
        )

    return validation, diagnostics


def load_model_features():
    model = CatBoost()
    model.load_model(str(MODEL_PATH))

    feature_names = list(model.feature_names_)

    if not feature_names:
        raise ValueError(
            "No feature names found in saved CatBoost model."
        )

    return feature_names


def verify_benchmark(diagnostics):
    from sklearn.metrics import f1_score

    score = f1_score(
        diagnostics["actual_class"].astype(int),
        diagnostics["current_prediction"].astype(int),
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )

    print(f"Diagnostic rows: {len(diagnostics):,}")
    print(f"Reconstructed Macro-F1: {score:.10f}")

    if len(diagnostics) != EXPECTED_ROWS:
        raise ValueError(
            "Validation row count does not match incumbent."
        )

    if abs(score - EXPECTED_MACRO_F1) > 1e-6:
        raise ValueError(
            "Incumbent Macro-F1 verification failed."
        )

    print("Benchmark verification: PASSED")


def prepare_join(validation, diagnostics, feature_names):
    missing_features = [
        feature for feature in feature_names
        if feature not in validation.columns
    ]

    if missing_features:
        raise ValueError(
            "Saved model features missing from validation data: "
            f"{missing_features}"
        )

    diagnostic_columns = [
        "road_id",
        "timestamp",
        "actual_class",
        "current_prediction",
    ]

    merged = validation.merge(
        diagnostics[diagnostic_columns],
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_ROWS:
        raise ValueError(
            "Validation/diagnostics join did not reproduce "
            f"all rows. Joined={len(merged):,}"
        )

    merged["actual_class"] = (
        merged["actual_class"].astype(int)
    )

    merged["current_prediction"] = (
        merged["current_prediction"].astype(int)
    )

    merged["hour"] = merged["timestamp"].dt.hour

    merged["date"] = merged["timestamp"].dt.date

    return merged


def feature_inventory(df, feature_names):
    rows = []

    for feature in feature_names:
        series = df[feature]

        rows.append({
            "feature": feature,
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_pct": float(
                series.isna().mean() * 100
            ),
            "unique_values": int(series.nunique(dropna=True)),
            "is_numeric": bool(
                pd.api.types.is_numeric_dtype(series)
            ),
            "is_road_identifier": feature == "road_id",
            "is_hour_feature": feature in [
                "hour",
                "hour_sin",
                "hour_cos",
            ],
        })

    return pd.DataFrame(rows)


def standardized_mean_difference(target, comparison):
    target = pd.to_numeric(
        target, errors="coerce"
    ).dropna()

    comparison = pd.to_numeric(
        comparison, errors="coerce"
    ).dropna()

    if len(target) < 2 or len(comparison) < 2:
        return np.nan

    pooled_variance = (
        target.var(ddof=1) + comparison.var(ddof=1)
    ) / 2

    if pooled_variance <= 0 or not np.isfinite(pooled_variance):
        return np.nan

    return float(
        (target.mean() - comparison.mean())
        / np.sqrt(pooled_variance)
    )


def compare_feature_distributions(
    df,
    target_mask,
    comparison_mask,
    feature_names,
):
    target = df[target_mask]
    comparison = df[comparison_mask]

    results = []

    for feature in feature_names:
        if feature not in df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(df[feature]):
            continue

        target_values = target[feature]
        comparison_values = comparison[feature]

        smd = standardized_mean_difference(
            target_values,
            comparison_values,
        )

        if not np.isfinite(smd):
            continue

        results.append({
            "feature": feature,
            "target_rows": int(target_values.notna().sum()),
            "comparison_rows": int(
                comparison_values.notna().sum()
            ),
            "target_mean": float(
                target_values.mean()
            ) if target_values.notna().any() else np.nan,
            "comparison_mean": float(
                comparison_values.mean()
            ) if comparison_values.notna().any() else np.nan,
            "standardized_mean_difference": smd,
            "absolute_difference": abs(smd),
        })

    return pd.DataFrame(results).sort_values(
        "absolute_difference",
        ascending=False,
    )


def inspect_candidate_groups(df, feature_names):
    all_results = []

    for road_id, hour, pair_name in CANDIDATE_GROUPS:
        actual, predicted = TARGET_PAIRS[pair_name]

        same_class = df["actual_class"] == actual

        target_mask = (
            same_class
            & (df["road_id"].astype(str) == road_id)
            & (df["hour"] == hour)
        )

        comparison_mask = (
            same_class
            & (df["hour"] == hour)
            & (df["road_id"].astype(str) != road_id)
        )

        target = df[target_mask]
        comparison = df[comparison_mask]

        target_errors = (
            target["current_prediction"] == predicted
        )

        result = compare_feature_distributions(
            df,
            target_mask,
            comparison_mask,
            feature_names,
        )

        if result.empty:
            continue

        result.insert(0, "road_id", road_id)
        result.insert(1, "hour", hour)
        result.insert(2, "error_pair", pair_name)

        result.insert(
            3,
            "target_support",
            len(target),
        )

        result.insert(
            4,
            "target_error_count",
            int(target_errors.sum()),
        )

        result.insert(
            5,
            "comparison_support",
            len(comparison),
        )

        all_results.append(result)

    if not all_results:
        return pd.DataFrame()

    return pd.concat(
        all_results,
        ignore_index=True,
    )


def build_error_feature_comparison(df, feature_names):
    rows = []

    for pair_name, (actual, predicted) in TARGET_PAIRS.items():
        actual_mask = df["actual_class"] == actual

        error_mask = (
            actual_mask
            & (df["current_prediction"] == predicted)
        )

        correct_mask = (
            actual_mask
            & (df["current_prediction"] != predicted)
        )

        result = compare_feature_distributions(
            df,
            error_mask,
            correct_mask,
            feature_names,
        )

        if result.empty:
            continue

        result.insert(0, "error_pair", pair_name)
        result.insert(1, "error_rows", int(error_mask.sum()))
        result.insert(2, "other_actual_class_rows", int(correct_mask.sum()))

        rows.append(result)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def main():
    print("=" * 76)
    print("FLOWCAST — ROAD × HOUR FEATURE INFORMATION AUDIT")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}\n"
            "Rename/archive it before running. Nothing overwritten."
        )

    print("\n1. LOADING VALIDATION DATA AND SAVED DIAGNOSTICS")

    validation, diagnostics = load_inputs()

    print("\n2. VERIFYING INCUMBENT")
    verify_benchmark(diagnostics)

    print("\n3. READING SAVED MODEL FEATURE METADATA")

    feature_names = load_model_features()

    print(f"Saved model feature count: {len(feature_names)}")

    has_road = "road_id" in feature_names

    hour_features = [
        feature for feature in feature_names
        if feature in ["hour", "hour_sin", "hour_cos"]
    ]

    print(f"Road identifier included: {has_road}")
    print(f"Hour-related model features: {hour_features}")

    print("\n4. ALIGNING VALIDATION FEATURES")

    df = prepare_join(
        validation,
        diagnostics,
        feature_names,
    )

    print(f"Successfully aligned rows: {len(df):,}")

    print("\n5. BUILDING FEATURE INVENTORY")

    inventory = feature_inventory(
        df,
        feature_names,
    )

    print("\n6. COMPARING CANDIDATE ROAD-HOUR GROUPS")

    candidate_results = inspect_candidate_groups(
        df,
        feature_names,
    )

    print("\n7. COMPARING ERROR ROWS AGAINST OTHER ACTUAL-CLASS ROWS")

    error_results = build_error_feature_comparison(
        df,
        feature_names,
    )

    print("\n8. SAVING AUDIT OUTPUTS")

    OUTPUT_DIR.mkdir(parents=True)

    inventory.to_csv(
        OUTPUT_DIR / "saved_model_feature_inventory.csv",
        index=False,
    )

    candidate_results.to_csv(
        OUTPUT_DIR / "candidate_road_hour_feature_differences.csv",
        index=False,
    )

    error_results.to_csv(
        OUTPUT_DIR / "error_vs_correct_feature_differences.csv",
        index=False,
    )

    summary = {
        "validation_rows": int(len(df)),
        "macro_f1": EXPECTED_MACRO_F1,
        "saved_model_feature_count": len(feature_names),
        "road_id_in_saved_model": has_road,
        "hour_features_in_saved_model": hour_features,
        "candidate_group_count": len(CANDIDATE_GROUPS),
        "target_error_pairs": list(TARGET_PAIRS.keys()),
        "comparison": (
            "Numeric feature standardized mean differences. "
            "Candidate groups compared with same actual class, "
            "same hour, other roads."
        ),
        "models_trained": False,
        "models_modified": False,
        "predictions_generated": False,
        "test_data_accessed": False,
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print(f"\nReports saved to: {OUTPUT_DIR}")
    print("No models trained.")
    print("No model predictions generated.")
    print("No model artifacts modified.")
    print("No test data accessed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
