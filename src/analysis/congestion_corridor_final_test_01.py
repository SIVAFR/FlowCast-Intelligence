from pathlib import Path
import json
import time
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
OUT = ROOT / "outputs" / "congestion_corridor_final_test_01"   # new folder
REPORT = OUT / "final_test_report.json"
TARGET = "target_congestion_level_derived_30min"
SEEDS = [42, 7]
REF_VAL = {"baseline_40": 0.76209, "plus_corridor_v1": 0.76839}   # seed-42 reference
TOL = 0.003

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

# ---- one-shot guard ----
if REPORT.exists():
    raise SystemExit(f"STOP: {REPORT} exists. Test already evaluated; not running again.")
TEST_FILE = DATA / "test.csv"
if not TEST_FILE.exists():
    raise SystemExit(f"STOP: test file not found: {TEST_FILE}")
OUT.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(DATA / "train.csv")
va = pd.read_csv(DATA / "validation.csv")
te = pd.read_csv(TEST_FILE)          # not used until the validation check passes
for d in (tr, va, te):
    d.columns = d.columns.astype(str).str.strip()
need = BASE_FEATURES + [TARGET, "timestamp"]
for name, d in (("train", tr), ("validation", va), ("test", te)):
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"STOP: {name} missing columns: {miss}")


def other_mean(df, col):
    g = df.groupby("timestamp")[col]
    tot, cnt, own = g.transform("sum"), g.transform("count"), df[col]
    n = cnt - own.notna().astype(int)
    return (tot - own.fillna(0)) / n.where(n > 0)


def lag_corridor(df, col):
    tm = df.groupby("timestamp")[col].mean()
    tm = tm.reindex(pd.date_range(tm.index.min(), tm.index.max(), freq="30min")).shift(1)
    return df["timestamp"].map(tm)


def add_corridor(df):                       # computed within each file separately
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["cor_vcr"] = other_mean(df, "volume_capacity_ratio")
    df["cor_vcr_lag1"] = lag_corridor(df, "volume_capacity_ratio")
    df["cor_speed"] = other_mean(df, "avg_speed")
    df["cor_speed_lag1"] = lag_corridor(df, "avg_speed")
    df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]
    return df


tr, va, te = add_corridor(tr), add_corridor(va), add_corridor(te)
le = LabelEncoder().fit(tr[TARGET].astype(str))
ytr = le.transform(tr[TARGET].astype(str))
yva = le.transform(va[TARGET].astype(str))
yte = le.transform(te[TARGET].astype(str))
print("classes:", list(le.classes_))


def make_X(df, cols):
    X = df[cols].copy()
    for c in CAT:
        X[c] = X[c].fillna("missing").astype(str)
    return X


def train(cols, seed):
    m = CatBoostClassifier(
        iterations=1800, learning_rate=0.03, depth=7, l2_leaf_reg=5,
        random_strength=0.5, bootstrap_type="Bayesian", bagging_temperature=1,
        loss_function="MultiClass", eval_metric="MultiClass",
        auto_class_weights="SqrtBalanced", od_type="Iter", od_wait=150,
        use_best_model=True, random_seed=seed, thread_count=-1,
        verbose=0, allow_writing_files=False)
    m.fit(make_X(tr, cols), ytr, cat_features=CAT,
          eval_set=(make_X(va, cols), yva))
    return m


def macro(m, df, y, cols):
    pred = np.asarray(m.predict(make_X(df, cols))).ravel().astype(int)
    return (float(f1_score(y, pred, average="macro")),
            dict(zip(le.classes_, [float(x) for x in f1_score(y, pred, average=None)])))


ARMS = {"baseline_40": BASE_FEATURES, "plus_corridor_v1": BASE_FEATURES + V1}
models, rows = {}, []
t0 = time.time()
for seed in SEEDS:
    for arm, cols in ARMS.items():
        m = train(cols, seed)
        m.save_model(str(OUT / f"{arm}_seed{seed}.cbm"))
        v, _ = macro(m, va, yva, cols)
        models[(arm, seed)] = (m, cols)
        rows.append({"arm": arm, "seed": seed, "val_macro_F1": v})
        print(f"[{time.time()-t0:5.0f}s] {arm:18s} seed {seed}: validation macro-F1 {v:.5f}")
        if seed == 42 and abs(v - REF_VAL[arm]) > TOL:
            raise SystemExit(f"STOP: seed-42 {arm} validation {v:.5f} differs from the "
                             f"earlier {REF_VAL[arm]:.5f}. Test NOT evaluated.")

# ---- single test evaluation of ALL models (all reported, none selected) ----
print("\nValidation check passed. Scoring test set once...")
for r in rows:
    m, cols = models[(r["arm"], r["seed"])]
    t, per = macro(m, te, yte, cols)
    r["test_macro_F1"], r["test_per_class_F1"] = t, per

df = pd.DataFrame(rows)
print("\n=== FINAL TEST RESULT (one-shot, all models reported) ===")
print(df[["arm", "seed", "val_macro_F1", "test_macro_F1"]].to_string(index=False))
mean = df.groupby("arm")[["val_macro_F1", "test_macro_F1"]].mean()
print("\nMean over seeds:")
print(mean.to_string())
gain = mean.loc["plus_corridor_v1"] - mean.loc["baseline_40"]
print(f"\nCorridor gain (mean over seeds): validation {gain['val_macro_F1']:+.5f}  "
      f"test {gain['test_macro_F1']:+.5f}")
print("PRD target 0.80 -> best test mean:",
      f"{mean['test_macro_F1'].max():.4f} "
      f"({'MET' if mean['test_macro_F1'].max() >= 0.80 else 'NOT MET'})")

REPORT.write_text(json.dumps({
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "models_retrained_after_test": False, "selection_data": "validation only",
    "results": rows, "mean_over_seeds": mean.to_dict(),
    "note": "all seeds and arms reported; test split previously used for older congestion models",
}, indent=2, default=float))
print(f"Saved: {REPORT}")