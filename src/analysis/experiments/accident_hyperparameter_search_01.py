from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
OUT = ROOT / "outputs" / "accident_hyperparameter_search_01"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "target_accident_risk_30min"
SEED = 42
N_CONFIGS = 30          # lower this if it runs too slowly
N_BLOCKS = 6            # time blocks; folds train on blocks < k, score block k
FOLD_BLOCKS = [2, 3, 4, 5]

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

# Frozen candidate settings, scored in the SAME folds as the reference
BASELINE = dict(n_estimators=400, max_depth=3, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                reg_lambda=1.0, reg_alpha=0.0, gamma=0.0, scale_pos_weight=1.0)

SPACE = dict(
    max_depth=[2, 3, 4, 5, 6],
    learning_rate=[0.01, 0.02, 0.03, 0.05],
    n_estimators=[200, 400, 600, 800],
    min_child_weight=[1, 5, 10, 20, 50],
    subsample=[0.6, 0.7, 0.8, 0.9, 1.0],
    colsample_bytree=[0.5, 0.7, 0.8, 1.0],
    reg_lambda=[1.0, 5.0, 10.0, 30.0],
    reg_alpha=[0.0, 0.1, 1.0, 5.0],
    gamma=[0.0, 0.5, 1.0, 5.0],
    scale_pos_weight=[1.0, 3.0, 10.0, 30.0],
)

# ---------------- load (TRAIN + VALIDATION only; test is never loaded) ----
tr = pd.read_csv(DATA / "train.csv")
va = pd.read_csv(DATA / "validation.csv")
df = pd.concat([tr, va], ignore_index=True)
df.columns = df.columns.astype(str).str.strip()

ts_col = next((c for c in ("timestamp", "datetime", "date_time", "time")
               if c in df.columns), None)
if ts_col is None:
    raise SystemExit(f"STOP: no timestamp column found. Columns: {list(df.columns)}")

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise SystemExit(f"STOP: missing columns: {missing}")

ts = pd.to_datetime(df[ts_col])
rank = ts.rank(method="dense")                     # same timestamp -> same block
block = pd.cut(rank, bins=N_BLOCKS, labels=False)

X = df[FEATURES].copy()
for c in CATEGORICAL:
    X[c] = X[c].astype(str)
y = pd.to_numeric(df[TARGET], errors="raise").astype(int).to_numpy()

print(f"Rows: {len(df)}  positives: {int(y.sum())}  timestamp column: {ts_col}")


def make_pre():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]),
         CATEGORICAL),
    ])


# ---------------- build time-ordered folds, preprocess once per fold ------
folds = []
for k in FOLD_BLOCKS:
    tr_idx = np.where(block < k)[0]
    te_idx = np.where(block == k)[0]
    if y[te_idx].sum() < 30 or y[tr_idx].sum() < 100:
        print(f"skip fold block {k}: too few positives")
        continue
    pre = make_pre().fit(X.iloc[tr_idx])
    folds.append((k, pre.transform(X.iloc[tr_idx]), y[tr_idx],
                  pre.transform(X.iloc[te_idx]), y[te_idx]))
    print(f"fold block {k}: train {len(tr_idx)} (pos {int(y[tr_idx].sum())}), "
          f"score {len(te_idx)} (pos {int(y[te_idx].sum())})")

if len(folds) < 3:
    raise SystemExit("STOP: fewer than 3 usable folds.")


def evaluate(params):
    aucs, aps = [], []
    for k, Xa, ya, Xb, yb in folds:
        m = XGBClassifier(tree_method="hist", eval_metric="logloss",
                          n_jobs=-1, random_state=SEED, **params)
        m.fit(Xa, ya)
        p = m.predict_proba(Xb)[:, 1]
        aucs.append(roc_auc_score(yb, p))
        aps.append(average_precision_score(yb, p))
    return aucs, aps


rng = np.random.default_rng(SEED)
configs = [("baseline_frozen", dict(BASELINE))]
for i in range(N_CONFIGS):
    configs.append((f"cfg_{i:02d}",
                    {k: v[int(rng.integers(len(v)))].item()
                     if hasattr(v[int(rng.integers(len(v)))], "item")
                     else v[int(rng.integers(len(v)))] for k, v in SPACE.items()}))

# re-sample cleanly (one draw per parameter)
rng = np.random.default_rng(SEED)
configs = [("baseline_frozen", dict(BASELINE))]
for i in range(N_CONFIGS):
    p = {}
    for k, v in SPACE.items():
        val = v[int(rng.integers(len(v)))]
        p[k] = int(val) if isinstance(val, (int, np.integer)) else float(val)
    configs.append((f"cfg_{i:02d}", p))

rows = []
t0 = time.time()
for name, params in configs:
    aucs, aps = evaluate(params)
    rows.append({"config": name, **params,
                 "mean_AUC": float(np.mean(aucs)), "std_AUC": float(np.std(aucs)),
                 "mean_PR_AUC": float(np.mean(aps)),
                 "fold_AUCs": [round(float(a), 4) for a in aucs]})
    print(f"{name}: mean AUC {np.mean(aucs):.4f} (+/-{np.std(aucs):.4f})  "
          f"[{time.time() - t0:.0f}s]")
    if len(rows) % 10 == 0:
        pd.DataFrame(rows).to_csv(OUT / "search_results.csv", index=False)

res = pd.DataFrame(rows)
res.to_csv(OUT / "search_results.csv", index=False)

base = res[res["config"] == "baseline_frozen"].iloc[0]
cand = res[res["config"] != "baseline_frozen"].sort_values("mean_AUC", ascending=False)
best = cand.iloc[0]
wins = sum(b > a for a, b in zip(base["fold_AUCs"], best["fold_AUCs"]))

print("\n=== RESULT (time-blocked CV on train+validation; test untouched) ===")
print(f"Frozen settings baseline : mean AUC {base['mean_AUC']:.4f} (+/-{base['std_AUC']:.4f})")
print("Top 5 searched configs:")
print(cand[["config", "mean_AUC", "std_AUC", "mean_PR_AUC"]].head(5).to_string(index=False))
print(f"Best beats baseline in {wins}/{len(folds)} folds; "
      f"gain {best['mean_AUC'] - base['mean_AUC']:+.4f}")
print("Treat as real only if gain > 0.01 AND wins in at least 3 folds.")

best_params = {k: best[k] for k in SPACE}
(OUT / "best_config.json").write_text(json.dumps({
    "best_config": best["config"],
    "params": {k: (int(v) if float(v).is_integer() and k in
                   ("max_depth", "n_estimators") else float(v))
               for k, v in best_params.items()},
    "baseline_mean_AUC": float(base["mean_AUC"]),
    "best_mean_AUC": float(best["mean_AUC"]),
    "folds_won_vs_baseline": int(wins),
    "test_data_loaded": False,
}, indent=2))
print(f"Saved: {OUT}")