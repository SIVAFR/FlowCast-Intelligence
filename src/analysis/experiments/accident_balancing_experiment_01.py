from pathlib import Path
import json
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
OUT = ROOT / "outputs" / "accident_balancing_experiment_01"     # new folder
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "target_accident_risk_30min"
SEEDS = [42, 7]
N_BLOCKS, FOLD_BLOCKS = 6, [2, 3, 4, 5]
PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5)          # frozen settings

FEATURES = [
    "avg_speed", "traffic_volume", "occupancy", "volume_capacity_ratio",
    "signal_timing", "vehicle_share_HCV", "vehicle_share_Car", "travel_time",
    "road_capacity", "rainfall", "visibility", "temperature",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "is_weekend", "public_holiday", "event_flag", "roadwork_flag",
    "accident_count", "road_id", "weather_condition", "congestion_level_derived",
]
CATEGORICAL = ["road_id", "weather_condition", "congestion_level_derived"]

tr = pd.read_csv(DATA / "train.csv")           # TRAIN + VALIDATION only
va = pd.read_csv(DATA / "validation.csv")
df = pd.concat([tr, va], ignore_index=True)
df.columns = df.columns.astype(str).str.strip()
df["timestamp"] = pd.to_datetime(df["timestamp"])
y = pd.to_numeric(df[TARGET], errors="raise").astype(int).to_numpy()
block = pd.cut(df["timestamp"].rank(method="dense"), bins=N_BLOCKS, labels=False)
X = df[FEATURES].copy()
for c in CATEGORICAL:
    X[c] = X[c].astype(str)


def make_pre():
    num = [c for c in FEATURES if c not in CATEGORICAL]
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])


def resample(Xa, ya, mode, rng):
    pos, neg = np.where(ya == 1)[0], np.where(ya == 0)[0]
    if mode == "oversample":                  # duplicate positives up to 1:1
        extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
        idx = np.concatenate([neg, pos, extra])
    elif mode == "undersample":               # keep all positives, equal negatives
        idx = np.concatenate([pos, rng.choice(neg, size=len(pos), replace=False)])
    else:
        idx = np.arange(len(ya))
    rng.shuffle(idx)
    return Xa[idx], ya[idx]


ARMS = ["none", "class_weight", "oversample", "undersample"]
rows = []
for arm in ARMS:
    fold_metrics = []
    for k in FOLD_BLOCKS:
        a, b = np.where(block < k)[0], np.where(block == k)[0]
        pre = make_pre().fit(X.iloc[a])
        Xa, Xb = pre.transform(X.iloc[a]), pre.transform(X.iloc[b])
        ya, yb = y[a], y[b]
        seed_m = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Xt, yt = resample(Xa, ya, arm if arm in ("oversample", "undersample") else "none", rng)
            spw = (ya == 0).sum() / max((ya == 1).sum(), 1) if arm == "class_weight" else 1.0
            m = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=-1,
                              random_state=s, scale_pos_weight=spw, **PARAMS).fit(Xt, yt)
            p = m.predict_proba(Xb)[:, 1]
            pred = (p >= 0.5).astype(int)
            tp = int(((pred == 1) & (yb == 1)).sum())
            fn = int(((pred == 0) & (yb == 1)).sum())
            tn = int(((pred == 0) & (yb == 0)).sum())
            fp = int(((pred == 1) & (yb == 0)).sum())
            rec = tp / max(tp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            seed_m.append({"AUC": roc_auc_score(yb, p), "PR_AUC": average_precision_score(yb, p),
                           "recall@0.5": rec, "accuracy@0.5": (tp + tn) / len(yb),
                           "balanced_acc@0.5": (rec + tnr) / 2,
                           "flagged@0.5": float(pred.mean())})
        fold_metrics.append({k_: float(np.mean([m_[k_] for m_ in seed_m])) for k_ in seed_m[0]})
    mean = {k_: float(np.mean([f[k_] for f in fold_metrics])) for k_ in fold_metrics[0]}
    mean["fold_AUCs"] = [round(f["AUC"], 4) for f in fold_metrics]
    rows.append({"arm": arm, **mean})
    print(f"{arm:13s} AUC {mean['AUC']:.4f}  PR-AUC {mean['PR_AUC']:.4f}  "
          f"recall@0.5 {mean['recall@0.5']:.3f}  acc@0.5 {mean['accuracy@0.5']:.3f}  "
          f"bal-acc@0.5 {mean['balanced_acc@0.5']:.3f}  flagged {mean['flagged@0.5']:.1%}")

res = pd.DataFrame(rows)
res.to_csv(OUT / "balancing_results.csv", index=False)
base = res[res["arm"] == "none"].iloc[0]
print("\n=== RESULT (time-blocked CV on train+validation; test untouched) ===")
for _, r in res.iterrows():
    wins = sum(x > y_ for x, y_ in zip(r["fold_AUCs"], base["fold_AUCs"]))
    print(f"{r['arm']:13s} AUC gain vs none {r['AUC'] - base['AUC']:+.4f}  folds won {wins}/4")
print("Real ROC-AUC gain only if > 0.01 AND wins >= 3 folds. Threshold metrics @0.5 move with balancing by design.")
(OUT / "report.json").write_text(json.dumps({"results": rows, "test_data_loaded": False}, indent=2))