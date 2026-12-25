from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
OUT = ROOT / "outputs" / "congestion_corridor_features_experiment_02"  # new folder
TARGET = "target_congestion_level_derived_30min"
SEED = 42

# Reference numbers from experiment_01 (seed 42, validation). Valid for SEED = 42 only.
REF = {
    "baseline_40": {"macro": 0.76209, "logloss": 0.3842357,
                    "f1": {"Free-flow": 0.9541, "Heavy": 0.6387, "Moderate": 0.8155, "Severe": 0.6401}},
    "plus_corridor_v1": {"macro": 0.76839, "logloss": 0.3714795,
                         "f1": {"Free-flow": 0.9566, "Heavy": 0.6436, "Moderate": 0.8209, "Severe": 0.6525}},
}

BASE_FEATURES = [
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
CAT = ["road_id", "weather_station_id", "weather_condition",
       "congestion_level_derived"]
V1 = ["cor_vcr", "cor_vcr_lag1", "cor_speed", "cor_speed_lag1", "own_vcr_minus_cor"]
V2_NEW = ["dev_vcr", "dev_speed", "cor_dev_vcr", "cor_dev_vcr_lag1",
          "cor_dev_speed", "cor_vcr_std", "cor_share_hs"]
KEYCOLS = ["road", "dow", "hh", "mm"]

# ---- load TRAIN + VALIDATION only (test is never loaded) ----
tr_raw = pd.read_csv(DATA / "train.csv")
va_raw = pd.read_csv(DATA / "validation.csv")
for d in (tr_raw, va_raw):
    d.columns = d.columns.astype(str).str.strip()
need = BASE_FEATURES + [TARGET, "timestamp"]
for name, d in (("train", tr_raw), ("validation", va_raw)):
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"STOP: {name} missing columns: {miss}")

cong_vals = set(tr_raw["congestion_level_derived"].astype(str).unique())
HAS_SHARE = {"Heavy", "Severe"} <= cong_vals
print("congestion_level_derived values:", sorted(cong_vals))
if not HAS_SHARE:
    print("WARNING: Heavy/Severe labels not found; cor_share_hs will be skipped.")
V2_FEATURES = [c for c in V2_NEW if HAS_SHARE or c != "cor_share_hs"]


def other_mean(df, col):
    g = df.groupby("timestamp")[col]
    tot, cnt, own = g.transform("sum"), g.transform("count"), df[col]
    n = cnt - own.notna().astype(int)
    return (tot - own.fillna(0)) / n.where(n > 0)          # OTHER roads, same time


def lag_corridor(df, col):
    tm = df.groupby("timestamp")[col].mean()
    tm = tm.reindex(pd.date_range(tm.index.min(), tm.index.max(), freq="30min")).shift(1)
    return df["timestamp"].map(tm)                          # corridor, 30 min earlier


def make_keys(df):
    ts = pd.to_datetime(df["timestamp"])
    return pd.DataFrame({"road": df["road_id"].astype(str).values,
                         "dow": ts.dt.day_of_week.values,
                         "hh": ts.dt.hour.values,
                         "mm": ts.dt.minute.values}, index=df.index)


def add_dev(df, train_raw, is_train):
    keys = make_keys(df)
    for col, name in (("volume_capacity_ratio", "dev_vcr"), ("avg_speed", "dev_speed")):
        own = df[col]
        if is_train:    # leave-one-out norm: own row excluded
            grp = [keys[k] for k in KEYCOLS]
            s = own.groupby(grp).transform("sum")
            n = own.groupby(grp).transform("count")
            denom = n - own.notna().astype(int)
            df[name] = own - (s - own.fillna(0)) / denom.where(denom > 0)
        else:           # validation: norm from TRAIN only
            tk = make_keys(train_raw)
            tab = (train_raw[col].groupby([tk[k] for k in KEYCOLS]).mean()
                   .rename("norm").reset_index())
            m = keys.merge(tab, on=KEYCOLS, how="left")
            df[name] = own.to_numpy() - m["norm"].to_numpy()
    return df


def add_features(df, train_raw, is_train):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # v1 (identical to experiment_01)
    df["cor_vcr"] = other_mean(df, "volume_capacity_ratio")
    df["cor_vcr_lag1"] = lag_corridor(df, "volume_capacity_ratio")
    df["cor_speed"] = other_mean(df, "avg_speed")
    df["cor_speed_lag1"] = lag_corridor(df, "avg_speed")
    df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]
    # v2
    df = add_dev(df, train_raw, is_train)
    df["cor_dev_vcr"] = other_mean(df, "dev_vcr")
    df["cor_dev_vcr_lag1"] = lag_corridor(df, "dev_vcr")
    df["cor_dev_speed"] = other_mean(df, "dev_speed")
    df["cor_vcr_std"] = df.groupby("timestamp")["volume_capacity_ratio"].transform("std")
    if HAS_SHARE:
        df["_hs"] = df["congestion_level_derived"].astype(str).isin(["Heavy", "Severe"]).astype(float)
        df["cor_share_hs"] = other_mean(df, "_hs")
    return df


tr = add_features(tr_raw, tr_raw, True)
va = add_features(va_raw, tr_raw, False)

le = LabelEncoder().fit(tr[TARGET].astype(str))
ytr = le.transform(tr[TARGET].astype(str))
yva = le.transform(va[TARGET].astype(str))
print("classes:", list(le.classes_))

cols = BASE_FEATURES + V1 + V2_FEATURES
Xtr, Xva = tr[cols].copy(), va[cols].copy()
for c in CAT:
    Xtr[c] = Xtr[c].fillna("missing").astype(str)
    Xva[c] = Xva[c].fillna("missing").astype(str)
print(f"features: {len(cols)}  (40 base + {len(V1)} v1 + {len(V2_FEATURES)} v2)")

t0 = time.time()
m = CatBoostClassifier(
    iterations=1800, learning_rate=0.03, depth=7, l2_leaf_reg=5,
    random_strength=0.5, bootstrap_type="Bayesian", bagging_temperature=1,
    loss_function="MultiClass", eval_metric="MultiClass",
    auto_class_weights="SqrtBalanced", od_type="Iter", od_wait=150,
    use_best_model=True, random_seed=SEED, thread_count=-1,
    verbose=300, allow_writing_files=False,
)
m.fit(Xtr, ytr, cat_features=CAT, eval_set=(Xva, yva))
pred = np.asarray(m.predict(Xva)).ravel().astype(int)
macro = float(f1_score(yva, pred, average="macro"))
per = dict(zip(le.classes_, [float(x) for x in f1_score(yva, pred, average=None)]))
logloss = float(m.get_best_score()["validation"]["MultiClass"])

v1 = REF["plus_corridor_v1"]
print(f"\n=== RESULT (validation; test untouched) [{time.time()-t0:.0f}s] ===")
print(f"baseline_40       macro-F1 {REF['baseline_40']['macro']:.5f}  logloss {REF['baseline_40']['logloss']:.4f}")
print(f"corridor v1       macro-F1 {v1['macro']:.5f}  logloss {v1['logloss']:.4f}")
print(f"corridor v1 + v2  macro-F1 {macro:.5f}  logloss {logloss:.4f}")
print(f"gain over v1: {macro - v1['macro']:+.5f}   over baseline: {macro - REF['baseline_40']['macro']:+.5f}")
for c in le.classes_:
    print(f"   {c:10s} F1 v1 {v1['f1'][c]:.4f} -> v2 {per[c]:.4f}")
print("Gain over v1 >= 0.005: keep. 0.003-0.005: borderline. < 0.003: noise, stop.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "report.json").write_text(json.dumps(
    {"seed": SEED, "macro_F1": macro, "logloss": logloss, "per_class_F1": per,
     "best_iteration": int(m.get_best_iteration()), "features": cols,
     "reference_experiment_01": REF, "test_data_loaded": False,
     "note": "validation used for early stopping, as in the project's script"},
    indent=2))