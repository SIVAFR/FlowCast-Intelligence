
from pathlib import Path
import json
import joblib
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "accident_horizon_models_01"
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = ["60min", "90min", "120min"]

FEATURES = [
    "avg_speed", "traffic_volume", "occupancy", "volume_capacity_ratio",
    "signal_timing", "vehicle_share_HCV", "vehicle_share_Car", "travel_time",
    "road_capacity", "rainfall", "visibility", "temperature",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "is_weekend", "public_holiday", "event_flag", "roadwork_flag",
    "accident_count", "road_id", "weather_condition",
    "congestion_level_derived",
]

CATEGORICAL = [
    "road_id",
    "weather_condition",
    "congestion_level_derived",
]

PARAMETERS = dict(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    tree_method="hist",
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)


def train_horizon(horizon):
    folder = ROOT / "data" / "model_ready" / horizon
    train_path = folder / "train.csv"

    if not train_path.is_file():
        raise FileNotFoundError(train_path)

    df = pd.read_csv(train_path, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    target = f"target_accident_risk_{horizon}"

    required = FEATURES + [target]
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"{horizon}: missing columns: {missing}"
        )

    X = df[FEATURES].copy()
    y = pd.to_numeric(df[target], errors="raise").astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{horizon}: target is not binary.")

    if y.nunique() != 2:
        raise ValueError(f"{horizon}: training data has only one class.")

    for col in CATEGORICAL:
        X[col] = X[col].astype(str)

    numeric = [
        col for col in FEATURES
        if col not in CATEGORICAL
    ]

    preprocessor = ColumnTransformer([
        (
            "num",
            SimpleImputer(strategy="median"),
            numeric,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            CATEGORICAL,
        ),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(**PARAMETERS)),
    ])

    pipeline.fit(X, y)

    artifact = {
        "pipeline": pipeline,
        "experiment": "accident_all_horizons_01_base",
        "horizon": horizon,
        "target_column": target,
        "feature_columns": FEATURES,
        "categorical_columns": CATEGORICAL,
        "numeric_columns": numeric,
        "hyperparameters": PARAMETERS,
        "training_rows": len(X),
        "training_positives": int(y.sum()),
        "validation_used_for_fitting": False,
        "test_used": False,
        "score_type": "uncalibrated_ranking_score",
    }

    output_path = OUT / f"accident_risk_{horizon}_xgboost.joblib"
    joblib.dump(artifact, output_path)

    print(f"\nSaved: {output_path}")
    print(f"Rows: {len(X):,}")
    print(f"Positive cases: {int(y.sum()):,}")
    print(f"Features: {len(FEATURES)}")


def main():
    for horizon in HORIZONS:
        print(f"\n{'=' * 55}")
        print(f"Training accident model: {horizon}")
        print(f"{'=' * 55}")
        train_horizon(horizon)

    manifest = {
        "experiment": "accident_all_horizons_01_base",
        "horizons": HORIZONS,
        "features": FEATURES,
        "hyperparameters": PARAMETERS,
        "training_split_only": True,
        "validation_used_for_fitting": False,
        "test_used": False,
    }

    manifest_path = OUT / "model_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nAll three models saved successfully.")
    print(f"Output directory: {OUT}")


if __name__ == "__main__":
    main()
