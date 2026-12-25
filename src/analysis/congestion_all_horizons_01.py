"""Congestion at ALL horizons (30/60/90/120), validation-only.

Arms per horizon (time-blocked expanding-window CV on train+validation):
  base      : original model-ready features
  corridor  : base + corridor features (other roads' mean vcr/speed, lag, own-minus)
Model: CatBoost multiclass (depth 7, SqrtBalanced, Bayesian bootstrap), early
stopping on the LAST 15% (in time) of each training fold - the scored fold is never
used for stopping.
READS : data/model_ready/{30,60,90,120}min/{train,validation}.csv  (test NEVER loaded)
WRITES: outputs/congestion_all_horizons_01/  (new folder only)
Run from project root:  python src\\analysis\\congestion_all_horizons_01.py
"""
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "congestion_all_horizons_01"
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = ["30min", "60min", "90min", "120min"]
SEED = 42
N_BLOCKS = 6
FOLD_BLOCKS = [3, 4, 5]
PARAMS = dict(loss_function="MultiClass", depth=7, learning_rate=0.06, iterations=800,
              l2_leaf_reg=5, auto_class_weights="SqrtBalanced",
              bootstrap_type="Bayesian", od_type="Iter", od_wait=50,
              random_seed=SEED, verbose=False, thread_count=-1)


def add_corridor(df):
    g = df.groupby("_ts")
    for src, name in (("volume_capacity_ratio", "cor_vcr"), ("avg_speed", "cor_speed")):
        s, n = g[src].transform("sum"), g[src].transform("count")
        df[name] = ((s - df[src]) / (n - 1).clip(lower=1)).where(n > 1)
    for name in ("cor_vcr", "cor_speed"):
        df[name + "_lag1"] = df.groupby("road_id")[name].shift(1)
    df["own_vcr_minus_cor"] = df["volume_capacity_ratio"] - df["cor_vcr"]
    return ["cor_vcr", "cor_vcr_lag1", "cor_speed", "cor_speed_lag1", "own_vcr_minus_cor"]


rows, t0 = [], time.time()
for hz in HORIZONS:
    d = ROOT / "data" / "model_ready" / hz
    if not (d / "train.csv").exists():
        print(f"skip {hz}: folder missing")
        continue
    target = f"target_congestion_level_derived_{hz}"
    df = pd.concat([pd.read_csv(d / "train.csv"), pd.read_csv(d / "validation.csv")],
                   ignore_index=True)
    df.columns = df.columns.astype(str).str.strip()
    need = [target, "timestamp", "road_id", "volume_capacity_ratio", "avg_speed"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        print(f"skip {hz}: missing {miss}")
        continue
    df["_ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["road_id", "_ts"]).reset_index(drop=True)
    cor_cols = add_corridor(df)
    df = df.sort_values("_ts", kind="stable").reset_index(drop=True)
    drop = {"timestamp", "_ts"} | {c for c in df.columns if c.startswith("target_")}
    base_cols = [c for c in df.columns if c not in drop and c not in cor_cols]
    cats = [c for c in base_cols
            if not pd.api.types.is_numeric_dtype(df[c])
            or pd.api.types.is_bool_dtype(df[c])]
    print(f"  categorical columns: {cats}")
    rank = df["_ts"].rank(method="dense")
    block = pd.cut(rank, bins=N_BLOCKS, labels=False).to_numpy()
    y = df[target].astype(str).to_numpy()
    print(f"\n== {hz}: rows {len(df)}, base features {len(base_cols)}, classes {sorted(set(y))}")

    res = {}
    for arm, feats in (("base", base_cols), ("corridor", base_cols + cor_cols)):
        X = df[feats].copy()
        for c in cats:
            X[c] = X[c].astype(str)
        f1s = []
        for k in FOLD_BLOCKS:
            tr, te = np.where(block < k)[0], np.where(block == k)[0]
            cut = np.quantile(rank.to_numpy()[tr], 0.85)
            fit = tr[rank.to_numpy()[tr] <= cut]
            es = tr[rank.to_numpy()[tr] > cut]
            m = CatBoostClassifier(**PARAMS)
            m.fit(X.iloc[fit], y[fit], cat_features=cats,
                  eval_set=(X.iloc[es], y[es]), use_best_model=True)
            pred = m.predict(X.iloc[te]).ravel().astype(str)
            f1s.append(f1_score(y[te], pred, average="macro"))
            print(f"    {arm} fold {k}: macro-F1 {f1s[-1]:.4f} [{time.time() - t0:.0f}s]")
        res[arm] = f1s
        rows.append({"horizon": hz, "arm": arm, "n_features": len(feats),
                     "mean_macroF1": float(np.mean(f1s)), "std": float(np.std(f1s)),
                     "fold_F1s": [round(float(a), 4) for a in f1s]})
        print(f"  {arm:9s} mean macro-F1 {np.mean(f1s):.4f} (+/-{np.std(f1s):.4f})")
    wins = sum(b > a for a, b in zip(res["base"], res["corridor"]))
    gain = np.mean(res["corridor"]) - np.mean(res["base"])
    print(f"  corridor vs base: gain {gain:+.4f}, wins {wins}/{len(res['base'])}")
    pd.DataFrame(rows).to_csv(OUT / "all_horizons_results.csv", index=False)

pd.DataFrame(rows).to_csv(OUT / "all_horizons_results.csv", index=False)
(OUT / "note.json").write_text(json.dumps({
    "test_data_loaded": False,
    "model": "CatBoost multiclass depth 7, lr 0.06, 800 iters max, early stop on last 15% of train fold",
    "cv": "time-blocked expanding window, 6 blocks, folds on blocks 3-5",
    "real_gain_rule": "gain > 0.005 AND corridor wins in at least 2 of 3 folds",
}, indent=2))
print("\nSaved:", OUT)
print("Treat corridor as real only if gain > 0.005 AND it wins in at least 2 of 3 folds.")
