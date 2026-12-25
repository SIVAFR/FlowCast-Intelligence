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
OUT = ROOT / "outputs" / "congestion_corridor_features_experiment_01"  # new folder
TARGET = "target_congestion_level_derived_30min"
SEEDS = [42]          # add 7 for a second seed if the result is borderline

# The 40 features of the frozen CatBoost model (from its saved provenance)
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
CORRIDOR = ["cor_vcr", "cor_vcr_lag1", "cor_speed", "cor_speed_lag1",
            "own_vcr_minus_cor"]

# ---- load TRAIN + VALIDATION only (test is never loaded) ----
tr = pd.read_csv(DATA / "train.csv")
va = pd.read_csv(DATA / "validation.csv")
for d in (tr, va):
    d.columns = d.columns.astype(str).str.strip()
need = BASE_FEATURES + [TARGET, "timestamp"]
for name, d in (("train", tr), ("validation", va)):
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"STOP: {name} missing columns: {miss}")


def add_corridor(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col, name in (("volume_capacity_ratio", "cor_vcr"),
                      ("avg_speed", "cor_speed")):
        g = df.groupby("timestamp")[col]
        tot = g.transform("sum")
        cnt = g.transform("count")
        own = df[col]
        other_n = cnt - own.notna().astype(int)
        other_sum = tot - own.fillna(0)
        df[name] = other_sum / other_n.where(other_n > 0)   # other roads, same time
        tm = df.groupby("timestamp")[col].mean()
        tm = tm.reindex(pd.date_range(tm.index.min(), tm.index.max(),
                                      freq="30min")).shift(1)
        df[name + "_lag1"] = df["timestamp"].map(tm)         # corridor, 30 min earlier
    df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]
    return df


tr = add_corridor(tr)
va = add_corridor(va)

le = LabelEncoder().fit(tr[TARGET].astype(str))
ytr = le.transform(tr[TARGET].astype(str))
yva = le.transform(va[TARGET].astype(str))
print("classes:", list(le.classes_))


def make_X(df, cols):
    X = df[cols].copy()
    for c in CAT:
        X[c] = X[c].fillna("missing").astype(str)
    return X


def run(cols, seed):
    Xtr, Xva = make_X(tr, cols), make_X(va, cols)
    m = CatBoostClassifier(
        iterations=1800, learning_rate=0.03, depth=7, l2_leaf_reg=5,
        random_strength=0.5, bootstrap_type="Bayesian", bagging_temperature=1,
        loss_function="MultiClass", eval_metric="MultiClass",
        auto_class_weights="SqrtBalanced", od_type="Iter", od_wait=150,
        use_best_model=True, random_seed=seed, thread_count=-1,
        verbose=300, allow_writing_files=False,
    )
    m.fit(Xtr, ytr, cat_features=CAT, eval_set=(Xva, yva))
    pred = np.asarray(m.predict(Xva)).ravel().astype(int)
    return (float(f1_score(yva, pred, average="macro")),
            [float(x) for x in f1_score(yva, pred, average=None)],
            int(m.get_best_iteration()))


results = []
t0 = time.time()
for seed in SEEDS:
    for arm, cols in (("baseline_40", BASE_FEATURES),
                      ("plus_corridor", BASE_FEATURES + CORRIDOR)):
        print(f"\n--- {arm}  seed {seed} ---")
        macro, per, best_it = run(cols, seed)
        results.append({"arm": arm, "seed": seed, "macro_F1": macro,
                        "per_class_F1": dict(zip(le.classes_, per)),
                        "best_iteration": best_it})
        print(f"{arm} seed {seed}: macro-F1 {macro:.5f}  [{time.time()-t0:.0f}s]")

print("\n=== RESULT (validation; test untouched) ===")
for seed in SEEDS:
    a = next(r for r in results if r["arm"] == "baseline_40" and r["seed"] == seed)
    b = next(r for r in results if r["arm"] == "plus_corridor" and r["seed"] == seed)
    print(f"seed {seed}: baseline {a['macro_F1']:.5f} | +corridor {b['macro_F1']:.5f} "
          f"| gain {b['macro_F1'] - a['macro_F1']:+.5f}")
    for c in le.classes_:
        print(f"   {c:10s} F1 {a['per_class_F1'][c]:.4f} -> {b['per_class_F1'][c]:.4f}")
print("Gain >= 0.01: meaningful. 0.005-0.01: borderline, add seed 7. < 0.005: noise, stop.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "report.json").write_text(json.dumps(
    {"results": results, "test_data_loaded": False,
     "note": "validation used for early stopping, as in the project's script"},
    indent=2))