from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
OUT = ROOT / "outputs" / "accident_corridor_features_01"   # new folder
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "target_accident_risk_30min"
SEEDS = [42, 7, 11]
N_BLOCKS, FOLD_BLOCKS = 6, [2, 3, 4, 5]
PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5)   # frozen settings

FEATURES = [
    "avg_speed", "traffic_volume", "occupancy", "volume_capacity_ratio",
    "signal_timing", "vehicle_share_HCV", "vehicle_share_Car", "travel_time",
    "road_capacity", "rainfall", "visibility", "temperature",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "is_weekend", "public_holiday", "event_flag", "roadwork_flag",
    "accident_count", "road_id", "weather_condition", "congestion_level_derived",
]
CATEGORICAL = ["road_id", "weather_condition", "congestion_level_derived"]
CORRIDOR = ["cor_vcr", "cor_vcr_lag1", "cor_speed", "cor_speed_lag1",
            "own_vcr_minus_cor"]

tr = pd.read_csv(DATA / "train.csv")          # TRAIN + VALIDATION only
va = pd.read_csv(DATA / "validation.csv")
df = pd.concat([tr, va], ignore_index=True)
df.columns = df.columns.astype(str).str.strip()
df["timestamp"] = pd.to_datetime(df["timestamp"])


def other_mean(d, col):
    g = d.groupby("timestamp")[col]
    tot, cnt, own = g.transform("sum"), g.transform("count"), d[col]
    n = cnt - own.notna().astype(int)
    return (tot - own.fillna(0)) / n.where(n > 0)


def lag_corridor(d, col):
    tm = d.groupby("timestamp")[col].mean()
    tm = tm.reindex(pd.date_range(tm.index.min(), tm.index.max(), freq="30min")).shift(1)
    return d["timestamp"].map(tm)


df["cor_vcr"] = other_mean(df, "volume_capacity_ratio")
df["cor_vcr_lag1"] = lag_corridor(df, "volume_capacity_ratio")
df["cor_speed"] = other_mean(df, "avg_speed")
df["cor_speed_lag1"] = lag_corridor(df, "avg_speed")
df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]

y = pd.to_numeric(df[TARGET], errors="raise").astype(int).to_numpy()
block = pd.cut(df["timestamp"].rank(method="dense"), bins=N_BLOCKS, labels=False)
print(f"rows {len(df)}  positives {int(y.sum())}")


def make_pre(cols):
    cat = [c for c in CATEGORICAL if c in cols]
    num = [c for c in cols if c not in cat]
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def run(cols):
    X = df[cols].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    out = []
    for k in FOLD_BLOCKS:
        a, b = np.where(block < k)[0], np.where(block == k)[0]
        pre = make_pre(cols).fit(X.iloc[a])
        Xa, Xb = pre.transform(X.iloc[a]), pre.transform(X.iloc[b])
        aucs = []
        for s in SEEDS:
            m = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=-1,
                              random_state=s, **PARAMS).fit(Xa, y[a])
            aucs.append(roc_auc_score(y[b], m.predict_proba(Xb)[:, 1]))
        out.append(float(np.mean(aucs)))             # mean over seeds, per fold
    return out


base = run(FEATURES)
cor = run(FEATURES + CORRIDOR)
wins = sum(c > b for b, c in zip(base, cor))
gain = float(np.mean(cor) - np.mean(base))

print("\n=== RESULT (time-blocked CV on train+validation; test untouched) ===")
print(f"fold AUCs baseline : {[round(x, 4) for x in base]}  mean {np.mean(base):.4f}")
print(f"fold AUCs +corridor: {[round(x, 4) for x in cor]}  mean {np.mean(cor):.4f}")
print(f"gain {gain:+.4f}   corridor wins {wins}/{len(base)} folds")
print("Real only if gain > 0.01 AND wins >= 3 folds. Otherwise: noise, stop.")

(OUT / "report.json").write_text(json.dumps(
    {"baseline_fold_AUCs": base, "corridor_fold_AUCs": cor, "gain": gain,
     "folds_won": int(wins), "seeds": SEEDS, "test_data_loaded": False}, indent=2))