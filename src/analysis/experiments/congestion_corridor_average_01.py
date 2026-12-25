from pathlib import Path
import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
MODELS = ROOT / "outputs" / "congestion_corridor_final_test_01"
OUT = ROOT / "outputs" / "congestion_corridor_average_01"      # new folder
OUT.mkdir(parents=True, exist_ok=True)
TEST_REPORT = OUT / "test_report.json"
TARGET = "target_congestion_level_derived_30min"
SEEDS = [42, 7]
MIN_VAL_GAIN = 0.002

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
COLS = BASE_FEATURES + V1

if TEST_REPORT.exists():
    raise SystemExit(f"STOP: {TEST_REPORT} exists. Test already evaluated; not running again.")
paths = [MODELS / f"plus_corridor_v1_seed{s}.cbm" for s in SEEDS]
missing = [p.name for p in paths if not p.exists()]
if missing:
    raise SystemExit(f"STOP: saved models not found in {MODELS}: {missing}")

tr = pd.read_csv(DATA / "train.csv")
va = pd.read_csv(DATA / "validation.csv")
for d in (tr, va):
    d.columns = d.columns.astype(str).str.strip()


def other_mean(df, col):
    g = df.groupby("timestamp")[col]
    tot, cnt, own = g.transform("sum"), g.transform("count"), df[col]
    n = cnt - own.notna().astype(int)
    return (tot - own.fillna(0)) / n.where(n > 0)


def lag_corridor(df, col):
    tm = df.groupby("timestamp")[col].mean()
    tm = tm.reindex(pd.date_range(tm.index.min(), tm.index.max(), freq="30min")).shift(1)
    return df["timestamp"].map(tm)


def add_corridor(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["cor_vcr"] = other_mean(df, "volume_capacity_ratio")
    df["cor_vcr_lag1"] = lag_corridor(df, "volume_capacity_ratio")
    df["cor_speed"] = other_mean(df, "avg_speed")
    df["cor_speed_lag1"] = lag_corridor(df, "avg_speed")
    df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]
    return df


def make_X(df):
    X = df[COLS].copy()
    for c in CAT:
        X[c] = X[c].fillna("missing").astype(str)
    return X


tr, va = add_corridor(tr), add_corridor(va)
le = LabelEncoder().fit(tr[TARGET].astype(str))
yva = le.transform(va[TARGET].astype(str))
models = [CatBoostClassifier().load_model(str(p)) for p in paths]


def probs(df):
    X = make_X(df)
    return [m.predict_proba(X) for m in models]


def macro(P, y):
    return float(f1_score(y, np.argmax(P, axis=1), average="macro"))


pv = probs(va)
singles = [macro(p, yva) for p in pv]
avg_val = macro(np.mean(pv, axis=0), yva)
gain = avg_val - float(np.mean(singles))
print(f"Validation single models: {[round(x, 5) for x in singles]}")
print(f"Validation averaged     : {avg_val:.5f}   gain over mean of singles {gain:+.5f}")

if gain < MIN_VAL_GAIN:
    (OUT / "validation_report.json").write_text(json.dumps(
        {"singles": singles, "averaged": avg_val, "gain": gain,
         "test_evaluated": False}, indent=2))
    raise SystemExit("No reliable gain on validation (< 0.002). Test set NOT evaluated.")

# ---- single test evaluation (only reached if validation gain passed) ----
te = pd.read_csv(DATA / "test.csv")
te.columns = te.columns.astype(str).str.strip()
te = add_corridor(te)
yte = le.transform(te[TARGET].astype(str))
pt = probs(te)
t_singles = [macro(p, yte) for p in pt]
t_avg = macro(np.mean(pt, axis=0), yte)
print("\n=== FINAL TEST RESULT (one-shot) ===")
print(f"Single models : {[round(x, 5) for x in t_singles]} (mean {np.mean(t_singles):.5f})")
print(f"Averaged      : {t_avg:.5f}   ({'MET' if t_avg >= 0.80 else 'NOT MET'} vs 0.80)")
TEST_REPORT.write_text(json.dumps({
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "validation": {"singles": singles, "averaged": avg_val, "gain": gain},
    "test": {"singles": t_singles, "averaged": t_avg},
    "note": "validation-gated; test split previously used for these models",
}, indent=2))
print(f"Saved: {TEST_REPORT}")