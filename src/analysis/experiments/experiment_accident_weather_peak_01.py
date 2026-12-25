
from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


# ============================================================
# FLOWCAST - ACCIDENT RISK EXPERIMENT 01
# PEAK-HOUR + ADVERSE-WEATHER FEATURES
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "model_ready" / "30min" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "model_ready" / "30min" / "validation.csv"

OUTPUT_DIR = (
    ROOT / "outputs" / "accident_risk_weather_peak_experiment_01"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_accident_risk_30min"
RANDOM_STATE = 42

BASE_FEATURES = [
    "avg_speed",
    "traffic_volume",
    "occupancy",
    "volume_capacity_ratio",
    "signal_timing",
    "vehicle_share_HCV",
    "vehicle_share_Car",
    "travel_time",
    "road_capacity",
    "rainfall",
    "visibility",
    "temperature",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "public_holiday",
    "event_flag",
    "roadwork_flag",
    "accident_count",
    "road_id",
    "weather_condition",
    "congestion_level_derived",
]

ENGINEERED_FEATURES = [
    "peak_period",
    "adverse_weather",
    "peak_adverse_weather",
]

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_condition",
    "congestion_level_derived",
]

MODEL_PARAMETERS = {
    "n_estimators": 400,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 5,
    "eval_metric": "auc",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ============================================================
# 1. LOAD TRAINING AND VALIDATION ONLY
# ============================================================

print("\nLoading training and validation data...")

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)

train.columns = train.columns.astype(str).str.strip()
validation.columns = validation.columns.astype(str).str.strip()

required_columns = list(dict.fromkeys(
    BASE_FEATURES
    + ["hour", TARGET]
))

for name, df in [
    ("training", train),
    ("validation", validation),
]:
    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {name}: {missing}"
        )

    if df[TARGET].isna().any():
        raise ValueError(f"Missing target values in {name}.")

    if not set(pd.to_numeric(df[TARGET]).unique()).issubset({0, 1}):
        raise ValueError(f"Invalid target values in {name}.")


# ============================================================
# 2. ENGINEER CURRENT-TIME FEATURES
# ============================================================

def add_engineered_features(df):

    result = df.copy()

    hour = pd.to_numeric(
        result["hour"], errors="coerce"
    )

    # Observed peak periods from the training diagnostics.
    result["peak_period"] = (
        hour.isin([7, 8, 9, 16, 17, 18])
    ).astype(int)

    # Use current-interval weather category only.
    weather = (
        result["weather_condition"]
        .fillna("missing")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    result["adverse_weather"] = (
        weather.isin(["rain", "fog"])
    ).astype(int)

    result["peak_adverse_weather"] = (
        result["peak_period"]
        * result["adverse_weather"]
    )

    return result


train = add_engineered_features(train)
validation = add_engineered_features(validation)

# Explicitly check that engineered features are present.
for column in ENGINEERED_FEATURES:
    if column not in train or column not in validation:
        raise RuntimeError(
            f"Feature generation failed: {column}"
        )


# ============================================================
# 3. MODEL TRAINING AND EVALUATION
# ============================================================

def train_and_evaluate(
    experiment_name,
    features,
    save_artifact=True,
):

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 65)

    X_train = train[features].copy()
    X_validation = validation[features].copy()

    y_train = pd.to_numeric(
        train[TARGET], errors="raise"
    ).astype(int)

    y_validation = pd.to_numeric(
        validation[TARGET], errors="raise"
    ).astype(int)

    categorical = [
        column for column in CATEGORICAL_FEATURES
        if column in features
    ]

    numeric = [
        column for column in features
        if column not in categorical
    ]

    for column in categorical:
        X_train[column] = (
            X_train[column]
            .fillna("missing")
            .astype(str)
        )

        X_validation[column] = (
            X_validation[column]
            .fillna("missing")
            .astype(str)
        )

    for column in numeric:
        X_train[column] = pd.to_numeric(
            X_train[column], errors="coerce"
        )

        X_validation[column] = pd.to_numeric(
            X_validation[column], errors="coerce"
        )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

    model = XGBClassifier(**MODEL_PARAMETERS)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")
    print(f"Training positives: {int(y_train.sum()):,}")
    print(f"Validation positives: {int(y_validation.sum()):,}")
    print(f"Feature count: {len(features)}")

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    metrics = {
        "experiment": experiment_name,
        "feature_count": len(features),
        "features": features,
        "roc_auc": float(
            roc_auc_score(y_validation, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_validation, probabilities)
        ),
        "positive_prevalence": float(y_validation.mean()),
        "train_rows": len(X_train),
        "validation_rows": len(X_validation),
        "train_positive_cases": int(y_train.sum()),
        "validation_positive_cases": int(y_validation.sum()),
        "test_split_used": False,
    }

    print(f"\nROC-AUC: {metrics['roc_auc']:.8f}")
    print(f"PR-AUC:  {metrics['pr_auc']:.8f}")

    if save_artifact:
        artifact = {
            "pipeline": pipeline,
            "experiment": experiment_name,
            "target_column": TARGET,
            "feature_columns": features,
            "categorical_columns": categorical,
            "numeric_columns": numeric,
            "hyperparameters": MODEL_PARAMETERS,
        }

        artifact_path = (
            OUTPUT_DIR / f"{experiment_name}.joblib"
        )

        joblib.dump(artifact, artifact_path)
        print(f"Saved model: {artifact_path}")

    return metrics


# ============================================================
# 4. RUN BASELINE AND EXPERIMENTAL MODEL
# ============================================================

baseline_metrics = train_and_evaluate(
    experiment_name="baseline_24_features",
    features=BASE_FEATURES,
)

extended_features = (
    BASE_FEATURES + ENGINEERED_FEATURES
)

experimental_metrics = train_and_evaluate(
    experiment_name="peak_weather_27_features",
    features=extended_features,
)


# ============================================================
# 5. COMPARE RESULTS
# ============================================================

roc_difference = (
    experimental_metrics["roc_auc"]
    - baseline_metrics["roc_auc"]
)

pr_difference = (
    experimental_metrics["pr_auc"]
    - baseline_metrics["pr_auc"]
)

comparison = {
    "experiment": "accident_weather_peak_01",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "baseline": baseline_metrics,
    "experimental": experimental_metrics,
    "difference": {
        "roc_auc": roc_difference,
        "pr_auc": pr_difference,
    },
    "decision": (
        "IMPROVED_BOTH"
        if roc_difference > 0 and pr_difference > 0
        else "NO_IMPROVEMENT_IN_BOTH"
        if roc_difference <= 0 and pr_difference <= 0
        else "MIXED_RESULT"
    ),
    "data_usage": {
        "training_used": True,
        "validation_used": True,
        "test_loaded": False,
        "test_used": False,
    },
}

comparison_path = OUTPUT_DIR / "comparison_report.json"

with open(comparison_path, "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4)

# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("ACCIDENT RISK EXPERIMENT 01 - RESULTS")
print("=" * 65)

print(
    f"Baseline ROC-AUC:     "
    f"{baseline_metrics['roc_auc']:.8f}"
)
print(
    f"Experimental ROC-AUC: "
    f"{experimental_metrics['roc_auc']:.8f}"
)
print(f"ROC-AUC difference:   {roc_difference:+.8f}")

print()

print(
    f"Baseline PR-AUC:      "
    f"{baseline_metrics['pr_auc']:.8f}"
)
print(
    f"Experimental PR-AUC:  "
    f"{experimental_metrics['pr_auc']:.8f}"
)
print(f"PR-AUC difference:    {pr_difference:+.8f}")

print(f"\nDecision: {comparison['decision']}")

print("\nComparison report:")
print(comparison_path)

print("\nTest data was not loaded or accessed.")
print("Experiment 01 completed.")
