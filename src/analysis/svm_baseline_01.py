from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
OUT = ROOT / "outputs" / "svm_baseline_01"   # new folder
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
RBF_ROWS = 15000

CONG_TARGET = "target_congestion_level_derived_30min"
ACC_TARGET = "target_accident_risk_30min"
CAT_ALL = ["road_id", "weather_station_id", "weather_condition",
           "congestion_level_derived"]
CONG_FEATURES = [
    "road_id", "latitude", "longitude", "weather_station_id", "traffic_volume",
    "avg_speed", "occupancy", "travel_time", "accident_count", "signal_timing",
    "road_capacity", "traffic_volume_was_missing", "avg_speed_was_missing",
    "occupancy_was_missing", "weather_condition", "temperature", "rainfall",
    "visibility", "public_holiday", "event_flag", "roadwork_flag",
    "vehicle_share_2W", "vehicle_share_Car", "vehicle_share_LCV",
    "vehicle_share_HCV", "hour", "minute", "day_of_week", "day_of_month",
    "day_of_year", "month", "is_weekend", "hour_sin", "hour_cos",
    "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos",
    "volume_capacity_ratio", "congestion_level_derived",
]
ACC_FEATURES = [
    "avg_speed", "traffic_volume", "occupancy", "volume_capacity_ratio",
    "signal_timing", "vehicle_share_HCV", "vehicle_share_Car", "travel_time",
    "road_capacity", "rainfall", "visibility", "temperature",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "is_weekend", "public_holiday", "event_flag", "roadwork_flag",
    "accident_count", "road_id", "weather_condition", "congestion_level_derived",
]

tr = pd.read_csv(DATA / "train.csv")          # TRAIN + VALIDATION only
va = pd.read_csv(DATA / "validation.csv")
for d in (tr, va):
    d.columns = d.columns.astype(str).str.strip()


def make_pre(feats):
    cat = [c for c in CAT_ALL if c in feats]
    num = [c for c in feats if c not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def prep(df, feats):
    X = df[feats].copy()
    for c in CAT_ALL:
        if c in X.columns:
            X[c] = X[c].fillna("missing").astype(str)
    return X


report = {}
for task, target, feats in (("congestion", CONG_TARGET, CONG_FEATURES),
                            ("accident", ACC_TARGET, ACC_FEATURES)):
    Xtr, Xva = prep(tr, feats), prep(va, feats)
    ytr, yva = tr[target].astype(str if task == "congestion" else int), va[target]
    if task == "accident":
        ytr, yva = ytr.astype(int), yva.astype(int)
    else:
        yva = yva.astype(str)

    sub_idx, _ = train_test_split(np.arange(len(Xtr)), train_size=RBF_ROWS,
                                  stratify=ytr, random_state=SEED)
    models = {
        "LinearSVC_full_train": (LinearSVC(C=1.0, class_weight="balanced",
                                           max_iter=5000, dual="auto",
                                           random_state=SEED), np.arange(len(Xtr))),
        "RBF_SVC_15k_subsample": (SVC(kernel="rbf", C=1.0, gamma="scale",
                                      class_weight="balanced"), sub_idx),
    }
    report[task] = {}
    for name, (clf, idx) in models.items():
        t0 = time.time()
        pipe = Pipeline([("pre", make_pre(feats)), ("svm", clf)])
        pipe.fit(Xtr.iloc[idx], ytr.iloc[idx])
        if task == "congestion":
            pred = pipe.predict(Xva)
            res = {"macro_F1": float(f1_score(yva, pred, average="macro"))}
        else:
            score = pipe.decision_function(Xva)
            res = {"ROC_AUC": float(roc_auc_score(yva, score)),
                   "PR_AUC": float(average_precision_score(yva, score))}
        res["train_rows"] = int(len(idx))
        res["seconds"] = round(time.time() - t0, 1)
        report[task][name] = res
        print(f"{task:10s} {name:22s} {res}")

(OUT / "svm_baseline_report.json").write_text(json.dumps(
    {**report, "split": "validation", "test_data_loaded": False}, indent=2))
print(f"Saved: {OUT / 'svm_baseline_report.json'}")