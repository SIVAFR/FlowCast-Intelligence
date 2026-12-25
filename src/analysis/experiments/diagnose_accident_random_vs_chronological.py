from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "model_ready" / "30min" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "model_ready" / "30min" / "validation.csv"

# New folder only. Nothing frozen is touched. Test data is never loaded.
OUT = ROOT / "outputs" / "diagnostic_accident_random_vs_chronological_01"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "target_accident_risk_30min"
SEED = 42

FEATURES = [
    "avg_speed", "traffic_volume", "occupancy", "volume_capacity_ratio",
    "signal_timing", "vehicle_share_HCV", "vehicle_share_Car", "travel_time",
    "road_capacity", "rainfall", "visibility", "temperature",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "is_weekend", "public_holiday", "event_flag", "roadwork_flag",
    "accident_count", "road_id", "weather_condition",
    "congestion_level_derived",
]
CATEGORICAL = ["road_id", "weather_condition", "congestion_level_derived"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]


def make_pipeline():
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        tree_method="hist", n_jobs=-1, random_state=SEED,
    )
    return Pipeline([("pre", pre), ("model", model)])


def prep(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    return X, y


train = pd.read_csv(TRAIN_PATH)
val = pd.read_csv(VALIDATION_PATH)
Xtr, ytr = prep(train)
Xva, yva = prep(val)

# 1) CHRONOLOGICAL: train on train, score on validation (how the project does it)
pipe = make_pipeline().fit(Xtr, ytr)
p = pipe.predict_proba(Xva)[:, 1]
chrono_auc = roc_auc_score(yva, p)
chrono_ap = average_precision_score(yva, p)

# 2) RANDOM 5-FOLD on train+validation combined (leaky for time series;
#    for diagnosis only, never a reportable result)
Xall = pd.concat([Xtr, Xva], ignore_index=True)
yall = pd.concat([ytr, yva], ignore_index=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_auc, fold_ap = [], []
for i, (a, b) in enumerate(skf.split(Xall, yall), 1):
    m = make_pipeline().fit(Xall.iloc[a], yall.iloc[a])
    q = m.predict_proba(Xall.iloc[b])[:, 1]
    fold_auc.append(roc_auc_score(yall.iloc[b], q))
    fold_ap.append(average_precision_score(yall.iloc[b], q))
    print(f"random fold {i}: AUC {fold_auc[-1]:.4f}  AP {fold_ap[-1]:.4f}")

result = {
    "note": "Diagnostic only. Not a PRD result. Test data not loaded.",
    "rows_train": int(len(Xtr)), "rows_validation": int(len(Xva)),
    "chronological_validation_ROC_AUC": float(chrono_auc),
    "chronological_validation_PR_AUC": float(chrono_ap),
    "random_5fold_ROC_AUC_mean": float(np.mean(fold_auc)),
    "random_5fold_ROC_AUC_std": float(np.std(fold_auc)),
    "random_5fold_PR_AUC_mean": float(np.mean(fold_ap)),
    "random_fold_AUCs": [float(x) for x in fold_auc],
}
(OUT / "diagnostic_report.json").write_text(json.dumps(result, indent=2))

print("\n=== RESULT ===")
print(f"Chronological (train -> validation): AUC {chrono_auc:.4f}  PR-AUC {chrono_ap:.4f}")
print(f"Random 5-fold (leaky, diagnostic):   AUC {np.mean(fold_auc):.4f} +/- {np.std(fold_auc):.4f}")
print(f"Saved: {OUT / 'diagnostic_report.json'}")