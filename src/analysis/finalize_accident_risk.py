
from pathlib import Path
import json
import warnings
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "model_ready" / "30min" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "model_ready" / "30min" / "validation.csv"

OUTPUT_DIR = ROOT / "outputs" / "accident_risk_final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_accident_risk_30min"
RANDOM_STATE = 42

FEATURES = [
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

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_condition",
    "congestion_level_derived",
]

# ============================================================
# LOAD DATA — TRAIN AND VALIDATION ONLY
# ============================================================

print("Loading 30-minute training and validation data...")

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)

train.columns = train.columns.astype(str).str.strip()
validation.columns = validation.columns.astype(str).str.strip()

for name, df in [
    ("training", train),
    ("validation", validation),
]:
    missing = [
        column for column in FEATURES + [TARGET]
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {name} data: {missing}"
        )

X_train = train[FEATURES].copy()
X_validation = validation[FEATURES].copy()

y_train = pd.to_numeric(
    train[TARGET], errors="raise"
).astype(int)

y_validation = pd.to_numeric(
    validation[TARGET], errors="raise"
).astype(int)

if y_train.nunique() != 2 or y_validation.nunique() != 2:
    raise ValueError(
        "Training and validation targets must both contain two classes."
    )

if not set(y_train.unique()).issubset({0, 1}):
    raise ValueError("Training target contains values other than 0 and 1.")

if not set(y_validation.unique()).issubset({0, 1}):
    raise ValueError("Validation target contains values other than 0 and 1.")

# ============================================================
# PREPROCESSING
# ============================================================

numeric_features = [
    column for column in FEATURES
    if column not in CATEGORICAL_FEATURES
]

categorical_features = [
    column for column in CATEGORICAL_FEATURES
    if column in FEATURES
]

for column in categorical_features:
    X_train[column] = (
        X_train[column].fillna("missing").astype(str)
    )
    X_validation[column] = (
        X_validation[column].fillna("missing").astype(str)
    )

for column in numeric_features:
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
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

# ============================================================
# SELECTED MODEL
# ============================================================

model = XGBClassifier(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=5,
    eval_metric="auc",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model),
])

# ============================================================
# TRAIN
# ============================================================

print(f"Training rows: {len(X_train):,}")
print(f"Validation rows: {len(X_validation):,}")
print(f"Training positives: {int(y_train.sum()):,}")
print(f"Validation positives: {int(y_validation.sum()):,}")
print(f"Features: {len(FEATURES)}")

print("\nTraining selected XGBoost model...")

pipeline.fit(X_train, y_train)

# ============================================================
# VALIDATION EVALUATION
# ============================================================

print("\nEvaluating on validation data...")

probabilities = pipeline.predict_proba(X_validation)[:, 1]

roc_auc = float(
    roc_auc_score(y_validation, probabilities)
)

pr_auc = float(
    average_precision_score(y_validation, probabilities)
)

prevalence = float(y_validation.mean())

validation_metrics = {
    "horizon": "30min",
    "target": TARGET,
    "model": "XGBoost",
    "experiment": "all_features_baseline",
    "feature_count": len(FEATURES),
    "roc_auc": roc_auc,
    "pr_auc": pr_auc,
    "positive_prevalence": prevalence,
    "train_rows": len(X_train),
    "validation_rows": len(X_validation),
    "train_positive_cases": int(y_train.sum()),
    "validation_positive_cases": int(y_validation.sum()),
    "test_split_used": False,
}

# ============================================================
# SAVE MODEL AND EVIDENCE
# ============================================================

model_artifact = {
    "pipeline": pipeline,
    "model_name": "XGBoost",
    "experiment": "all_features_baseline",
    "horizon": "30min",
    "target_column": TARGET,
    "feature_columns": FEATURES,
    "numeric_columns": numeric_features,
    "categorical_columns": categorical_features,
    "hyperparameters": {
        "n_estimators": 400,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 5,
        "eval_metric": "auc",
        "random_state": RANDOM_STATE,
    },
}

model_path = OUTPUT_DIR / "accident_risk_30min_xgboost.joblib"
metrics_path = OUTPUT_DIR / "validation_metrics.json"
report_path = OUTPUT_DIR / "finalization_report.json"

joblib.dump(model_artifact, model_path)

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(validation_metrics, file, indent=4)

report = {
    "project": "FlowCast",
    "stage": "6D",
    "status": "candidate_frozen",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "selected_model": "XGBoost",
    "selected_experiment": "all_features_baseline",
    "selection_reason": (
        "Highest PR-AUC among the four interaction experiments. "
        "The interaction model had only a marginal ROC-AUC gain "
        "and a lower PR-AUC."
    ),
    "target": TARGET,
    "prediction_horizon": "30 minutes",
    "feature_count": len(FEATURES),
    "features": FEATURES,
    "validation_metrics": validation_metrics,
    "reference_interaction_experiment": {
        "all_features_baseline_roc_auc": 0.5764576403834867,
        "all_features_baseline_pr_auc": 0.013508461516359852,
        "all_features_plus_interactions_roc_auc": 0.5778176212226502,
        "all_features_plus_interactions_pr_auc": 0.01323762351262216,
    },
    "limitations": [
        "Accident events are highly imbalanced.",
        "Validation ROC-AUC and PR-AUC indicate weak predictive signal.",
        "The project target of ROC-AUC 0.75 has not been achieved.",
        "Validation performance is not independent test performance.",
        "Current-window feature availability must be interpreted "
        "under the completed-window prediction assumption.",
        "The PRD explicitly specifies the next-window accident-risk "
        "target for the 30-minute horizon.",
    ],
    "data_usage": {
        "training_split_used": True,
        "validation_split_used": True,
        "test_split_loaded": False,
        "test_split_used": False,
    },
    "artifacts": {
        "model": str(model_path.relative_to(ROOT)),
        "validation_metrics": str(metrics_path.relative_to(ROOT)),
    },
}

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("STAGE 6D — CANDIDATE MODEL FROZEN")
print("=" * 60)

print(f"Model: XGBoost")
print(f"Experiment: all_features_baseline")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")
print(f"Positive prevalence: {prevalence:.4f}")
print(f"Features: {len(FEATURES)}")

print("\nSaved artifacts:")
print(model_path)
print(metrics_path)
print(report_path)

print("\nTest data was not loaded or accessed.")
print("Stage 6D candidate finalization completed.")
