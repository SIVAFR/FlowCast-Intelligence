from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "model_ready" / "30min" / "train.csv"
OUT = ROOT / "outputs" / "diagnostic_neighbour_information_01"   # new folder
TARGET = "target_traffic_volume_30min"
K = 3
FIT_FRAC = 0.7
SEED = 42

df = pd.read_csv(TRAIN)          # TRAIN ONLY. Validation/test never loaded.
df.columns = df.columns.astype(str).str.strip()
need = ["road_id", "timestamp", "latitude", "longitude", "traffic_volume", TARGET]
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"STOP: missing columns: {missing}")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["road_id"] = df["road_id"].astype(str)

# ---- neighbour sets ----
coords = df.groupby("road_id")[["latitude", "longitude"]].median()
roads = list(coords.index)
la = np.radians(coords["latitude"].to_numpy())[:, None]
lo = np.radians(coords["longitude"].to_numpy())[:, None]
a = (np.sin((la - la.T) / 2) ** 2
     + np.cos(la) * np.cos(la.T) * np.sin((lo - lo.T) / 2) ** 2)
D = 2 * 6371.0 * np.arcsin(np.sqrt(a))
np.fill_diagonal(D, np.inf)
near = {r: [roads[j] for j in np.argsort(D[i])[:K]] for i, r in enumerate(roads)}
rng = np.random.default_rng(SEED)
rand = {r: [str(x) for x in rng.choice([y for y in roads if y != r], K, replace=False)]
        for r in roads}

# ---- wide volume grid on a regular 30-minute index ----
vol = df.pivot_table(index="timestamp", columns="road_id",
                     values="traffic_volume", aggfunc="mean")
vol = vol.reindex(pd.date_range(vol.index.min(), vol.index.max(), freq="30min"))
lag1 = vol.shift(1)


def long(wide, name):
    w = wide.copy()
    w.index.name = "timestamp"
    return w.reset_index().melt(id_vars="timestamp", var_name="road_id",
                                value_name=name)


def neigh_frames(neigh, tag):
    cur = pd.DataFrame({r: vol[neigh[r]].mean(axis=1) for r in roads})
    lg = pd.DataFrame({r: lag1[neigh[r]].mean(axis=1) for r in roads})
    return long(cur, f"nb_cur_{tag}"), long(lg, f"nb_lag1_{tag}")


base = df[["road_id", "timestamp", "traffic_volume", TARGET]].dropna().copy()
base = base.merge(long(lag1, "own_lag1"), on=["timestamp", "road_id"], how="left")
for neigh, tag in ((near, "near"), (rand, "rand")):
    c, l = neigh_frames(neigh, tag)
    base = base.merge(c, on=["timestamp", "road_id"], how="left")
    base = base.merge(l, on=["timestamp", "road_id"], how="left")

# ---- chronological split INSIDE train; cut taken from sorted timestamps ----
ts_unique = np.sort(base["timestamp"].unique())
cut = pd.Timestamp(ts_unique[int(FIT_FRAC * len(ts_unique))])
print(f"time range {base['timestamp'].min()} -> {base['timestamp'].max()}   cut {cut}")
fit_mask = base["timestamp"] <= cut


def key(ts):
    return pd.DataFrame({"dow": ts.dt.day_of_week, "hh": ts.dt.hour,
                         "mm": ts.dt.minute})


fit = base[fit_mask]
norm = (pd.concat([fit[["road_id"]], key(fit["timestamp"]), fit[["traffic_volume"]]],
                  axis=1)
        .groupby(["road_id", "dow", "hh", "mm"])["traffic_volume"].mean()
        .rename("norm").reset_index())
tk = pd.concat([base[["road_id"]],
                key(base["timestamp"] + pd.Timedelta(minutes=30))], axis=1)
base["norm"] = tk.merge(norm, on=["road_id", "dow", "hh", "mm"],
                        how="left")["norm"].to_numpy()

OWN = ["traffic_volume", "own_lag1", "norm"]
SETS = {
    "own_only": OWN,
    "own_plus_nearest3": OWN + ["nb_cur_near", "nb_lag1_near"],
    "own_plus_RANDOM3": OWN + ["nb_cur_rand", "nb_lag1_rand"],
}
used = sorted(set(sum(SETS.values(), [])) | {TARGET})
d = base.dropna(subset=used)
tr = d[d["timestamp"] <= cut]
te = d[d["timestamp"] > cut]
print(f"fit rows {len(tr)}  holdout rows {len(te)}  (inside train, chronological)")
if len(tr) == 0 or len(te) == 0:
    print("NaN count per column (rows before dropna):")
    print(base[used].isna().sum())
    raise SystemExit("STOP: empty split; paste the table above.")

res = {}
for name, cols in SETS.items():
    m = LinearRegression().fit(tr[cols], tr[TARGET])
    res[name] = float(np.sqrt(np.mean((m.predict(te[cols]) - te[TARGET]) ** 2)))
    print(f"{name:20s} RMSE {res[name]:.3f}")

b = res["own_only"]
print("\n=== RESULT (train only, linear baseline, no project model) ===")
print(f"nearest-3 neighbours vs own only : {100*(res['own_plus_nearest3']-b)/b:+.2f}% RMSE")
print(f"random-3 roads      vs own only : {100*(res['own_plus_RANDOM3']-b)/b:+.2f}% RMSE")
print("Worth pursuing only if nearest-3 improves by > 3% AND clearly beats random-3.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "report.json").write_text(json.dumps(
    {"rmse": res, "validation_test_loaded": False}, indent=2))