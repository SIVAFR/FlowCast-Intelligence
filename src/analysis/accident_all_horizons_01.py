"""Accident risk at ALL horizons (30/60/90/120), validation-only.

Arms per horizon (same time-blocked CV as accident_hyperparameter_search_01.py):
  base      : frozen XGBoost settings, original features
  corridor  : base + corridor features (other roads' mean vcr/speed, lag, own-minus)
  history   : base + past-only accident history per road
  both      : corridor + history
READS : data/model_ready/{30,60,90,120}min/{train,validation}.csv   (test NEVER loaded)
WRITES: outputs/accident_all_horizons_01/   (new folder only)
Run from project root:  python src\\analysis\\accident_all_horizons_01.py
"""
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
OUT = ROOT / "outputs" / "accident_all_horizons_01"
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = ["30min", "60min", "90min", "120min"]
SEED = 42
N_BLOCKS = 6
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
FROZEN = dict(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5)


def add_corridor(df):
    """Other roads' mean at the same timestamp; lag = same road's previous row."""
    g = df.groupby("_ts")
    new = {}
    for src, name in (("volume_capacity_ratio", "cor_vcr"), ("avg_speed", "cor_speed")):
        s, n = g[src].transform("sum"), g[src].transform("count")
        new[name] = ((s - df[src]) / (n - 1).clip(lower=1)).where(n > 1)
    for k, v in new.items():
        df[k] = v
    for name in ("cor_vcr", "cor_speed"):
        df[name + "_lag1"] = df.groupby("road_id")[name].shift(1)
    df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]
    return ["cor_vcr", "cor_vcr_lag1", "cor_speed", "cor_speed_lag1", "own_vcr_minus_cor"]


def add_history(df):
    """Past-only accident history per road (current row included = known at time t)."""
    a = (pd.to_numeric(df["accident_count"], errors="coerce").fillna(0) > 0).astype(float)
    df["_a"] = a
    g = df.groupby("road_id")["_a"]
    df["acc_prev1"] = g.shift(1)
    df["acc_sum6"] = g.transform(lambda s: s.rolling(6, min_periods=1).sum())
    df["acc_sum48"] = g.transform(lambda s: s.rolling(48, min_periods=1).sum())
    return ["acc_prev1", "acc_sum6", "acc_sum48"]


def make_pre(num, cat):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


rows, extras, t0 = [], [], time.time()
for hz in HORIZONS:
    d = ROOT / "data" / "model_ready" / hz
    if not (d / "train.csv").exists():
        print(f"skip {hz}: folder missing")
        continue
    target = f"target_accident_risk_{hz}"
    df = pd.concat([pd.read_csv(d / "train.csv"), pd.read_csv(d / "validation.csv")],
                   ignore_index=True)
    df.columns = df.columns.astype(str).str.strip()
    miss = [c for c in FEATURES + [target, "timestamp"] if c not in df.columns]
    if miss:
        print(f"skip {hz}: missing columns {miss}")
        continue
    df["_ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["road_id", "_ts"]).reset_index(drop=True)
    cor_cols = add_corridor(df)
    hist_cols = add_history(df)
    df = df.sort_values("_ts", kind="stable").reset_index(drop=True)
    block = pd.cut(df["_ts"].rank(method="dense"), bins=N_BLOCKS, labels=False)
    y = pd.to_numeric(df[target], errors="raise").astype(int).to_numpy()
    print(f"\n== {hz}: rows {len(df)}, positives {int(y.sum())}")

    arms = {"base": FEATURES,
            "corridor": FEATURES + cor_cols,
            "history": FEATURES + hist_cols,
            "both": FEATURES + cor_cols + hist_cols}
    res = {}
    for arm, feats in arms.items():
        X = df[feats].copy()
        for c in CATEGORICAL:
            X[c] = X[c].astype(str)
        num = [c for c in feats if c not in CATEGORICAL]
        aucs, aps, keep = [], [], []
        for k in FOLD_BLOCKS:
            tr, te = np.where(block < k)[0], np.where(block == k)[0]
            if y[te].sum() < 30 or y[tr].sum() < 100:
                continue
            pre = make_pre(num, CATEGORICAL).fit(X.iloc[tr])
            m = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=-1,
                              random_state=SEED, **FROZEN)
            m.fit(pre.transform(X.iloc[tr]), y[tr])
            p = m.predict_proba(pre.transform(X.iloc[te]))[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            aps.append(average_precision_score(y[te], p))
            keep.append((y[te], p))
        if arm == "base":
            base_keep = keep
        res[arm] = aucs
        rows.append({"horizon": hz, "arm": arm, "n_folds": len(aucs),
                     "mean_AUC": float(np.mean(aucs)), "std_AUC": float(np.std(aucs)),
                     "mean_PR_AUC": float(np.mean(aps)),
                     "fold_AUCs": [round(float(a), 4) for a in aucs]})
        print(f"  {arm:9s} mean AUC {np.mean(aucs):.4f} (+/-{np.std(aucs):.4f}) "
              f"folds {[round(float(a), 3) for a in aucs]}  [{time.time() - t0:.0f}s]")
    for arm in ("corridor", "history", "both"):
        wins = sum(b > a for a, b in zip(res["base"], res[arm]))
        gain = np.mean(res[arm]) - np.mean(res["base"])
        print(f"  {arm:9s} vs base: gain {gain:+.4f}, wins {wins}/{len(res['base'])}")

    # ---------- PRD-supported extras (base arm, same frozen settings) ----------
    # (1) noise band: mean-of-folds AUC when labels are shuffled (pure chance)
    rng = np.random.default_rng(SEED)
    null = [np.mean([roc_auc_score(rng.permutation(yb), p) for yb, p in base_keep])
            for _ in range(200)]
    lo, hi = np.percentile(null, [1, 99])
    print(f"  noise band (shuffled labels): 1-99% = {lo:.3f}-{hi:.3f}; "
          f"real base = {np.mean(res['base']):.4f}")
    # (2) stability over 3 seeds
    Xb = df[FEATURES].copy()
    for c in CATEGORICAL:
        Xb[c] = Xb[c].astype(str)
    numb = [c for c in FEATURES if c not in CATEGORICAL]
    seed_means = []
    for sd in (7, 42, 43):
        a = []
        for k in FOLD_BLOCKS:
            tr, te = np.where(block < k)[0], np.where(block == k)[0]
            if y[te].sum() < 30 or y[tr].sum() < 100:
                continue
            pre = make_pre(numb, CATEGORICAL).fit(Xb.iloc[tr])
            m = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=-1,
                              random_state=sd, **FROZEN)
            m.fit(pre.transform(Xb.iloc[tr]), y[tr])
            a.append(roc_auc_score(y[te], m.predict_proba(pre.transform(Xb.iloc[te]))[:, 1]))
        seed_means.append(float(np.mean(a)))
    print(f"  seed stability (7/42/43): {[round(s, 4) for s in seed_means]}")
    # (3) PRD 12.4: recall / precision at alert budgets (top x% of windows flagged)
    for frac in (0.05, 0.10, 0.20):
        rec, prec = [], []
        for yb, p in base_keep:
            thr = np.quantile(p, 1 - frac)
            f = p >= thr
            rec.append(yb[f].sum() / max(yb.sum(), 1))
            prec.append(yb[f].mean() if f.sum() else 0.0)
        print(f"  flag top {int(frac*100):2d}%: recall {np.mean(rec):.3f}, "
              f"precision {np.mean(prec):.4f} (base rate {y.mean():.4f})")
        extras.append({"horizon": hz, "flag_top_frac": frac,
                       "recall": float(np.mean(rec)), "precision": float(np.mean(prec))})
    extras.append({"horizon": hz, "noise_band_1_99": [float(lo), float(hi)],
                   "seed_means": seed_means})

pd.DataFrame(rows).to_csv(OUT / "all_horizons_results.csv", index=False)
(OUT / "prd_extras.json").write_text(json.dumps(extras, indent=2))
(OUT / "note.json").write_text(json.dumps({
    "test_data_loaded": False,
    "model": "frozen XGBoost settings (400, depth 3, lr 0.03)",
    "cv": "time-blocked expanding window, 6 blocks, folds on blocks 2-5",
    "real_gain_rule": "gain > 0.01 AND wins in >= 3 folds",
}, indent=2))
print("\nSaved:", OUT)
print("Treat an arm as real only if gain > 0.01 AND it wins in at least 3 folds.")
