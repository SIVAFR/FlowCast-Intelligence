
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, f1_score


# ============================================================
# FLOWCAST — CONGESTION BOUNDARY INVESTIGATION
# ============================================================
#
# Investigates:
#   Moderate -> Heavy
#   Heavy -> Severe
#   Severe -> Heavy
#
# Uses:
#   Training CSV
#   Existing chronological OOF predictions
#   Frozen CatBoost model (read-only, feature inventory only)
#
# Does NOT:
#   Train models
#   Read validation or test data
#   Modify frozen models
#   Modify existing experiment outputs
# ============================================================


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "data" / "model_ready" / "30min" / "train.csv"
)

OOF_PATH = (
    ROOT
    / "outputs"
    / "road_hour_oof_information_audit"
    / "training_oof_predictions.csv"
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
    ROOT / "outputs" / "congestion_boundary_investigation"
)


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

TARGET_COLUMN = "target_congestion_level_derived_30min"

TIMESTAMP_COLUMN = "timestamp"

LABEL_MAP = {
    "free-flow": 0,
    "moderate": 1,
    "heavy": 2,
    "severe": 3,
}

CLASS_NAMES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}

CLASSES = [0, 1, 2, 3]

BOUNDARIES = [
    (1, 2, "Moderate_to_Heavy"),
    (2, 3, "Heavy_to_Severe"),
    (3, 2, "Severe_to_Heavy"),
]

CATEGORICAL_FEATURES = {
    "road_id",
    "weather_station_id",
    "weather_condition",
    "congestion_level_derived",
}

CONTEXT_COLUMNS = [
    "timestamp",
    "target_timestamp",
    "road_id",
    "hour",
    "volume_capacity_ratio",
    "avg_speed",
    "occupancy",
    "traffic_volume",
    "travel_time",
    "road_capacity",
    "temperature",
    "weather_condition",
    "weather_station_id",
    "congestion_level_derived",
    "day_of_week",
    "is_weekend",
]


# ============================================================
# UTILITIES
# ============================================================

def stop(message: str) -> None:
    raise RuntimeError(message)


def encode_target(series: pd.Series) -> pd.Series:
    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.replace(r"\s+", "-", regex=True)
    )

    encoded = normalized.map(LABEL_MAP)

    if encoded.isna().any():
        unknown = (
            normalized[encoded.isna()]
            .dropna()
            .unique()
            .tolist()
        )
        stop(f"Unknown or missing target labels: {unknown}")

    return encoded.astype(int)


def macro_f1(data: pd.DataFrame, prediction_column: str) -> float:
    return float(
        f1_score(
            data["actual"],
            data[prediction_column],
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
    )


def verify_class_column(data: pd.DataFrame, column: str) -> None:
    values = pd.to_numeric(
        data[column],
        errors="coerce",
    )

    if values.isna().any():
        stop(f"{column} contains invalid or missing class values.")

    if not values.isin(CLASSES).all():
        stop(f"{column} contains classes outside {CLASSES}.")

    data[column] = values.astype(int)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    for path in [TRAIN_PATH, OOF_PATH, MODEL_PATH]:
        if not path.exists():
            stop(f"Required file not found: {path}")

    print("Loading training data and existing OOF predictions...")
    print("Validation and test files will NOT be opened.")

    # --------------------------------------------------------
    # Load training CSV
    # --------------------------------------------------------

    df = pd.read_csv(TRAIN_PATH)

    if TARGET_COLUMN not in df.columns:
        stop(f"Target column missing: {TARGET_COLUMN}")

    if TIMESTAMP_COLUMN not in df.columns:
        stop(f"Timestamp column missing: {TIMESTAMP_COLUMN}")

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        errors="coerce",
    )

    if df[TIMESTAMP_COLUMN].isna().any():
        stop("Invalid timestamps found in training CSV.")

    df = (
        df.sort_values(TIMESTAMP_COLUMN)
        .reset_index(drop=True)
    )

    df[TARGET_COLUMN] = encode_target(df[TARGET_COLUMN])

    # --------------------------------------------------------
    # Load OOF predictions
    # --------------------------------------------------------

    oof = pd.read_csv(OOF_PATH)

    required_oof = [
        "row_index",
        "timestamp",
        "target_timestamp",
        "road_id",
        "hour",
        "actual",
        "baseline_prediction",
        "interaction_prediction",
        "fold",
    ]

    missing = [
        column
        for column in required_oof
        if column not in oof.columns
    ]

    if missing:
        stop(f"Missing OOF columns: {missing}")

    oof["row_index"] = pd.to_numeric(
        oof["row_index"],
        errors="coerce",
    )

    if oof["row_index"].isna().any():
        stop("OOF row_index contains invalid values.")

    oof["row_index"] = oof["row_index"].astype(int)

    if oof["row_index"].duplicated().any():
        stop("Duplicate OOF row_index values detected.")

    if (
        oof["row_index"].min() < 0
        or oof["row_index"].max() >= len(df)
    ):
        stop("OOF row indices are outside the training dataset.")

    for column in [
        "actual",
        "baseline_prediction",
        "interaction_prediction",
    ]:
        verify_class_column(oof, column)

    # --------------------------------------------------------
    # Verify OOF labels against original training labels
    # --------------------------------------------------------

    row_indices = oof["row_index"].to_numpy()

    expected_actual = (
        df.loc[row_indices, TARGET_COLUMN]
        .to_numpy(dtype=int)
    )

    recorded_actual = oof["actual"].to_numpy(dtype=int)

    if not np.array_equal(expected_actual, recorded_actual):
        stop(
            "OOF actual labels do not match training CSV labels. "
            "Row alignment is unsafe."
        )

    # --------------------------------------------------------
    # Load frozen model feature inventory
    # --------------------------------------------------------

    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))

    features = list(model.feature_names_ or [])

    if len(features) != 40:
        stop(
            f"Expected 40 saved model features; found {len(features)}."
        )

    missing_features = [
        column for column in features
        if column not in df.columns
    ]

    if missing_features:
        stop(f"Saved-model features missing: {missing_features}")

    # --------------------------------------------------------
    # Reconstruct training features by verified row index
    # --------------------------------------------------------

    feature_frame = (
        df.loc[row_indices, features]
        .reset_index(drop=True)
    )

    oof = oof.reset_index(drop=True)

    # Add useful context columns, but NEVER duplicate OOF columns.
    extra_columns = [
        column
        for column in CONTEXT_COLUMNS
        if column in df.columns
        and column not in oof.columns
        and column not in feature_frame.columns
    ]

    if extra_columns:
        context_frame = (
            df.loc[row_indices, extra_columns]
            .reset_index(drop=True)
        )

        feature_frame = pd.concat(
            [feature_frame, context_frame],
            axis=1,
        )

    # Final duplicate protection.
    feature_frame = feature_frame.loc[
        :,
        ~feature_frame.columns.isin(oof.columns),
    ]

    combined = pd.concat(
        [oof, feature_frame],
        axis=1,
    )

    if combined.columns.duplicated().any():
        duplicates = combined.columns[
            combined.columns.duplicated()
        ].tolist()

        stop(f"Duplicate columns remain: {duplicates}")

    # --------------------------------------------------------
    # Final target verification
    # --------------------------------------------------------

    expected_after_join = (
        df.loc[
            combined["row_index"].to_numpy(),
            TARGET_COLUMN,
        ].to_numpy(dtype=int)
    )

    if not np.array_equal(
        combined["actual"].to_numpy(dtype=int),
        expected_after_join,
    ):
        stop("Post-join target verification failed.")

    # --------------------------------------------------------
    # Timestamp validation
    # --------------------------------------------------------

    for column in ["timestamp", "target_timestamp"]:
        combined[column] = pd.to_datetime(
            combined[column],
            errors="coerce",
        )

        if combined[column].isna().any():
            stop(f"Invalid timestamps in OOF column: {column}")

    # --------------------------------------------------------
    # Verify OOF timestamp and road/hour alignment
    # --------------------------------------------------------

    expected_timestamps = (
        df.loc[row_indices, TIMESTAMP_COLUMN]
        .reset_index(drop=True)
    )

    if not np.array_equal(
        combined["timestamp"].to_numpy(),
        expected_timestamps.to_numpy(),
    ):
        stop("OOF timestamp alignment verification failed.")

    for column in ["road_id", "hour"]:
        if column in df.columns:
            expected = (
                df.loc[row_indices, column]
                .astype(str)
                .to_numpy()
            )

            actual = (
                combined[column]
                .astype(str)
                .to_numpy()
            )

            if not np.array_equal(expected, actual):
                stop(f"OOF {column} alignment verification failed.")

    print(f"\nTraining rows: {len(df):,}")
    print(f"OOF rows: {len(combined):,}")
    print(f"Saved model features: {len(features)}")
    print(f"OOF folds: {combined['fold'].nunique()}")

    return combined, features


# ============================================================
# CONFUSION MATRICES
# ============================================================

def save_confusion_matrices(data: pd.DataFrame) -> None:
    records = []

    models = [
        ("baseline", "baseline_prediction"),
        ("road_hour", "interaction_prediction"),
    ]

    for model_name, prediction_column in models:
        matrix = confusion_matrix(
            data["actual"],
            data[prediction_column],
            labels=CLASSES,
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=[
                f"Actual_{CLASS_NAMES[i]}"
                for i in CLASSES
            ],
            columns=[
                f"Predicted_{CLASS_NAMES[i]}"
                for i in CLASSES
            ],
        )

        matrix_df.to_csv(
            OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
        )

        for actual in CLASSES:
            for predicted in CLASSES:
                records.append({
                    "model": model_name,
                    "actual": CLASS_NAMES[actual],
                    "predicted": CLASS_NAMES[predicted],
                    "count": int(matrix[actual, predicted]),
                })

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "confusion_matrix_long.csv",
        index=False,
    )


# ============================================================
# BOUNDARY ERROR SUMMARY
# ============================================================

def boundary_summary(
    data: pd.DataFrame,
    prediction_column: str,
    model_name: str,
) -> list[dict]:

    rows = []

    for actual, predicted, boundary_name in BOUNDARIES:
        subset = data[data["actual"] == actual]

        errors = subset[
            subset[prediction_column] == predicted
        ]

        correct = subset[
            subset[prediction_column] == actual
        ]

        other_errors = subset[
            (subset[prediction_column] != actual)
            & (subset[prediction_column] != predicted)
        ]

        support = len(subset)

        rows.append({
            "model": model_name,
            "boundary": boundary_name,
            "actual_class": CLASS_NAMES[actual],
            "wrong_prediction": CLASS_NAMES[predicted],
            "actual_class_support": support,
            "boundary_errors": len(errors),
            "boundary_error_rate": (
                len(errors) / support if support else np.nan
            ),
            "correct_predictions": len(correct),
            "other_errors": len(other_errors),
            "correct_rate": (
                len(correct) / support if support else np.nan
            ),
        })

    return rows


# ============================================================
# NUMERIC FEATURE COMPARISON
# ============================================================

def standardized_mean_difference(
    error_values: pd.Series,
    correct_values: pd.Series,
) -> float:

    a = pd.to_numeric(
        error_values,
        errors="coerce",
    ).dropna()

    b = pd.to_numeric(
        correct_values,
        errors="coerce",
    ).dropna()

    if len(a) < 2 or len(b) < 2:
        return np.nan

    pooled = np.sqrt(
        (a.var(ddof=1) + b.var(ddof=1)) / 2
    )

    if pooled == 0 or not np.isfinite(pooled):
        return np.nan

    return float((a.mean() - b.mean()) / pooled)


def numeric_feature_analysis(
    data: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:

    records = []

    numeric_features = []

    for feature in features:
        if feature in CATEGORICAL_FEATURES:
            continue

        if pd.api.types.is_numeric_dtype(data[feature]):
            numeric_features.append(feature)

    for actual, predicted, boundary_name in BOUNDARIES:
        subset = data[data["actual"] == actual]

        errors = subset[
            subset["baseline_prediction"] == predicted
        ]

        correct = subset[
            subset["baseline_prediction"] == actual
        ]

        for feature in numeric_features:
            error_values = pd.to_numeric(
                errors[feature],
                errors="coerce",
            )

            correct_values = pd.to_numeric(
                correct[feature],
                errors="coerce",
            )

            records.append({
                "boundary": boundary_name,
                "feature": feature,
                "error_support": int(error_values.notna().sum()),
                "correct_support": int(correct_values.notna().sum()),
                "error_mean": (
                    float(error_values.mean())
                    if error_values.notna().any()
                    else np.nan
                ),
                "correct_mean": (
                    float(correct_values.mean())
                    if correct_values.notna().any()
                    else np.nan
                ),
                "error_median": (
                    float(error_values.median())
                    if error_values.notna().any()
                    else np.nan
                ),
                "correct_median": (
                    float(correct_values.median())
                    if correct_values.notna().any()
                    else np.nan
                ),
                "standardized_mean_difference": (
                    standardized_mean_difference(
                        error_values,
                        correct_values,
                    )
                ),
            })

    result = pd.DataFrame(records)

    if not result.empty:
        result["absolute_smd"] = (
            result["standardized_mean_difference"].abs()
        )

        result = result.sort_values(
            ["boundary", "absolute_smd"],
            ascending=[True, False],
        )

    result.to_csv(
        OUTPUT_DIR / "boundary_numeric_feature_differences.csv",
        index=False,
    )

    return result


# ============================================================
# CATEGORICAL FEATURE COMPARISON
# ============================================================

def categorical_feature_analysis(
    data: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:

    records = []

    categorical_features = [
        feature
        for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    for actual, predicted, boundary_name in BOUNDARIES:
        subset = data[data["actual"] == actual]

        errors = subset[
            subset["baseline_prediction"] == predicted
        ]

        correct = subset[
            subset["baseline_prediction"] == actual
        ]

        for feature in categorical_features:
            if feature not in data.columns:
                continue

            error_values = (
                errors[feature]
                .fillna("__MISSING__")
                .astype(str)
            )

            correct_values = (
                correct[feature]
                .fillna("__MISSING__")
                .astype(str)
            )

            error_shares = error_values.value_counts(normalize=True)
            correct_shares = correct_values.value_counts(normalize=True)

            categories = (
                set(error_shares.index)
                | set(correct_shares.index)
            )

            for category in categories:
                error_share = float(
                    error_shares.get(category, 0.0)
                )

                correct_share = float(
                    correct_shares.get(category, 0.0)
                )

                records.append({
                    "boundary": boundary_name,
                    "feature": feature,
                    "category": category,
                    "error_count": int(
                        (error_values == category).sum()
                    ),
                    "correct_count": int(
                        (correct_values == category).sum()
                    ),
                    "error_share": error_share,
                    "correct_share": correct_share,
                    "share_difference": (
                        error_share - correct_share
                    ),
                })

    result = pd.DataFrame(records)

    if not result.empty:
        result["absolute_share_difference"] = (
            result["share_difference"].abs()
        )

        result = result.sort_values(
            ["boundary", "absolute_share_difference"],
            ascending=[True, False],
        )

    result.to_csv(
        OUTPUT_DIR / "boundary_categorical_feature_differences.csv",
        index=False,
    )

    return result


# ============================================================
# FOLD CONSISTENCY
# ============================================================

def fold_analysis(data: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for fold in sorted(data["fold"].unique()):
        fold_data = data[data["fold"] == fold]

        for model_name, prediction_column in [
            ("baseline", "baseline_prediction"),
            ("road_hour", "interaction_prediction"),
        ]:
            for actual, predicted, boundary_name in BOUNDARIES:
                subset = fold_data[
                    fold_data["actual"] == actual
                ]

                errors = subset[
                    subset[prediction_column] == predicted
                ]

                support = len(subset)

                rows.append({
                    "fold": int(fold),
                    "model": model_name,
                    "boundary": boundary_name,
                    "support": support,
                    "errors": len(errors),
                    "error_rate": (
                        len(errors) / support if support else np.nan
                    ),
                })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "boundary_errors_by_fold.csv",
        index=False,
    )

    return result


# ============================================================
# ROAD × HOUR ERROR COUNTS
# ============================================================

def road_hour_analysis(data: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for actual, predicted, boundary_name in BOUNDARIES:
        subset = data[
            (data["actual"] == actual)
            & (data["baseline_prediction"] == predicted)
        ]

        if subset.empty:
            continue

        grouped = (
            subset.groupby(
                ["road_id", "hour"],
                dropna=False,
            )
            .size()
            .reset_index(name="error_count")
            .sort_values("error_count", ascending=False)
        )

        for _, row in grouped.iterrows():
            rows.append({
                "boundary": boundary_name,
                "road_id": row["road_id"],
                "hour": row["hour"],
                "error_count": int(row["error_count"]),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "boundary_error_road_hour_counts.csv",
        index=False,
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("FLOWCAST — CONGESTION BOUNDARY INVESTIGATION")
    print("=" * 72)

    data, features = load_data()

    # --------------------------------------------------------
    # Overall OOF metrics
    # --------------------------------------------------------

    baseline_score = macro_f1(
        data,
        "baseline_prediction",
    )

    interaction_score = macro_f1(
        data,
        "interaction_prediction",
    )

    print("\nPOOLED OOF MACRO-F1")
    print(f"Baseline:    {baseline_score:.6f}")
    print(f"Road × hour: {interaction_score:.6f}")
    print(
        f"Difference:  {interaction_score - baseline_score:+.6f}"
    )

    # --------------------------------------------------------
    # Confusion matrices
    # --------------------------------------------------------

    save_confusion_matrices(data)

    # --------------------------------------------------------
    # Boundary summaries
    # --------------------------------------------------------

    summary_rows = (
        boundary_summary(
            data,
            "baseline_prediction",
            "baseline",
        )
        +
        boundary_summary(
            data,
            "interaction_prediction",
            "road_hour",
        )
    )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT_DIR / "boundary_error_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Feature comparisons
    # --------------------------------------------------------

    numeric = numeric_feature_analysis(
        data,
        features,
    )

    categorical = categorical_feature_analysis(
        data,
        features,
    )

    # --------------------------------------------------------
    # Fold analysis
    # --------------------------------------------------------

    folds = fold_analysis(data)

    # --------------------------------------------------------
    # Road-hour analysis
    # --------------------------------------------------------

    road_hour = road_hour_analysis(data)

    # ========================================================
    # REPORT
    # ========================================================

    print("\n" + "=" * 72)
    print("BASELINE BOUNDARY ERROR SUMMARY")
    print("=" * 72)

    print(
        summary[summary["model"] == "baseline"][
            [
                "boundary",
                "actual_class_support",
                "boundary_errors",
                "boundary_error_rate",
                "correct_predictions",
                "other_errors",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("TOP NUMERIC FEATURE DIFFERENCES")
    print("=" * 72)

    if not numeric.empty:
        for boundary in numeric["boundary"].unique():
            print(f"\n{boundary}")

            print(
                numeric[
                    numeric["boundary"] == boundary
                ].head(10)[
                    [
                        "feature",
                        "error_mean",
                        "correct_mean",
                        "standardized_mean_difference",
                    ]
                ].to_string(index=False)
            )

    print("\n" + "=" * 72)
    print("TOP CATEGORICAL FEATURE DIFFERENCES")
    print("=" * 72)

    if not categorical.empty:
        for boundary in categorical["boundary"].unique():
            print(f"\n{boundary}")

            print(
                categorical[
                    categorical["boundary"] == boundary
                ].head(10)[
                    [
                        "feature",
                        "category",
                        "error_count",
                        "correct_count",
                        "share_difference",
                    ]
                ].to_string(index=False)
            )

    print("\n" + "=" * 72)
    print("BASELINE BOUNDARY ERROR RATES BY FOLD")
    print("=" * 72)

    print(
        folds[folds["model"] == "baseline"].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("TOP ROAD × HOUR ERROR COUNTS")
    print("=" * 72)

    if not road_hour.empty:
        print(
            road_hour.sort_values(
                "error_count",
                ascending=False,
            ).head(20).to_string(index=False)
        )

    # --------------------------------------------------------
    # Save JSON summary
    # --------------------------------------------------------

    report = {
        "experiment": "congestion_boundary_diagnostic",
        "data_scope": "training_only_oof_rows",
        "training_file": str(TRAIN_PATH),
        "oof_file": str(OOF_PATH),
        "frozen_model_read_only": str(MODEL_PATH),
        "validation_accessed": False,
        "test_accessed": False,
        "model_training_performed": False,
        "frozen_artifacts_modified": False,
        "oof_rows": int(len(data)),
        "baseline_macro_f1": baseline_score,
        "road_hour_macro_f1": interaction_score,
        "macro_f1_difference": (
            interaction_score - baseline_score
        ),
        "boundaries": summary_rows,
        "numeric_features_analyzed": (
            int(numeric["feature"].nunique())
            if not numeric.empty else 0
        ),
        "categorical_features_analyzed": (
            int(categorical["feature"].nunique())
            if not categorical.empty else 0
        ),
    }

    with open(
        OUTPUT_DIR / "boundary_investigation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            default=str,
        )

    print("\n" + "=" * 72)
    print("INVESTIGATION COMPLETE")
    print("=" * 72)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nGenerated outputs:")
    print("- boundary_error_summary.csv")
    print("- boundary_numeric_feature_differences.csv")
    print("- boundary_categorical_feature_differences.csv")
    print("- boundary_errors_by_fold.csv")
    print("- boundary_error_road_hour_counts.csv")
    print("- baseline_confusion_matrix.csv")
    print("- road_hour_confusion_matrix.csv")
    print("- confusion_matrix_long.csv")
    print("- boundary_investigation_summary.json")

    print("\nNo models trained.")
    print("No validation or test data accessed.")
    print("No frozen artifacts modified.")

    print("=" * 72)


if __name__ == "__main__":
    main()
