"""
FlowCast - READ-ONLY feature-engineering audit checks.

Reads the master dataset, the engineered feature file and (optionally) the
model-ready train/validation CSVs. Writes ONLY a JSON report into a NEW folder.
It never modifies, regenerates or overwrites any project file, never fits a
model, and never reads test labels (the test CSV, if present, is read with
usecols=[timestamp, target_timestamp] only).

Run from the FlowCast folder:
  .\\.venv\\Scripts\\python.exe flowcast_feature_audit.py --out outputs\\audit_feature_engineering
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = Path(a.root)
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"Refusing to write into non-empty folder: {out}")

MASTER = root / "data/interim/flowcast_master_dataset.csv"
FEATS = root / "data/processed/flowcast_features.csv"
MR = root / "data/model_ready"
R = {}            # results
NOTES = []        # things that could not be checked


def note(msg):
    NOTES.append(msg)
    print("NOT CHECKED:", msg)


def tscol(df):
    for c in ("timestamp",):
        if c in df.columns:
            return pd.to_datetime(df[c], errors="coerce")
    if {"date", "time"} <= set(df.columns):
        return pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), errors="coerce")
    return None


# ---------------------------------------------------------------- 1 integrity
m = pd.read_csv(MASTER) if MASTER.exists() else None
f = pd.read_csv(FEATS) if FEATS.exists() else None
if m is None: note(f"missing {MASTER}")
if f is None: note(f"missing {FEATS}")
if f is None:
    sys.exit("Cannot continue without the feature file.")
f = f.loc[:, ~f.columns.duplicated()]
f["ts"] = pd.to_datetime(f["timestamp"], errors="coerce")

R["rows"] = {"master": None if m is None else int(len(m)), "features": int(len(f))}
R["roads"] = int(f.road_id.nunique())
R["invalid_timestamps"] = int(f.ts.isna().sum())
R["duplicate_road_timestamp_features"] = int(f.duplicated(["road_id", "ts"]).sum())
if m is not None:
    mt = tscol(m)
    if mt is not None and "road_id" in m.columns:
        R["duplicate_road_timestamp_master"] = int(pd.DataFrame({"r": m.road_id, "t": mt}).duplicated().sum())
fs = f.sort_values(["road_id", "ts"])
dt = fs.groupby("road_id").ts.diff().dropna()
R["interval_minutes_counts"] = {str(k): int(v) for k, v in (dt.dt.total_seconds() / 60).value_counts().head(8).items()}
full_grid = f.road_id.nunique() * len(pd.date_range(f.ts.min(), f.ts.max(), freq="30min"))
R["grid_completeness"] = {"expected_rows": int(full_grid), "actual_rows": int(len(f)), "share": round(len(f) / full_grid, 4)}
R["nan_by_column"] = {c: int(v) for c, v in f.isna().sum().items() if v}
inv = {}
for col, cond in {"traffic_volume<0": f.traffic_volume < 0, "avg_speed>200": f.avg_speed > 200,
                  "occupancy>100": f.occupancy > 100, "road_capacity<=0": f.road_capacity <= 0}.items():
    inv[col] = int(cond.sum())
R["invalid_values"] = inv
vs = [c for c in f.columns if c.startswith("vehicle_share_")]
if vs:
    s = f[vs].sum(axis=1)
    R["vehicle_share_sum"] = {"min": float(s.min()), "max": float(s.max()),
                              "share_exactly_1_within_0.001": float((s.sub(1).abs() < 1e-3).mean()),
                              "share_within_0.011": float((s.sub(1).abs() <= 0.0111).mean())}

# ------------------------------------------------- 2 capacity / congestion
cap_const = f.groupby("road_id").road_capacity.nunique().max()
R["road_capacity_constant_per_road"] = bool(cap_const == 1)
vc = f.traffic_volume / (f.road_capacity / 2.0)
if "volume_capacity_ratio" in f.columns:
    R["vc_recompute_max_abs_diff"] = float((vc - f.volume_capacity_ratio).abs().max())
R["vc_quantiles"] = {str(q): float(vc.quantile(q)) for q in (0.5, 0.9, 0.99, 0.999)}
R["share_vc_ge_1"] = float((vc >= 1).mean())
R["vc_exactly_on_threshold"] = {str(t): int((vc.round(12) == t).sum()) for t in (0.5, 0.8, 1.0)}
lab = np.select([vc < .5, vc < .8, vc < 1.0], ["Free-flow", "Moderate", "Heavy"], default="Severe")
if "congestion_level_derived" in f.columns:
    ok = f.traffic_volume.notna() & f.road_capacity.notna()
    R["derived_label_vs_rule_disagreements"] = int((f.congestion_level_derived[ok] != pd.Series(lab, index=f.index)[ok]).sum())
if m is not None and "congestion_level" in m.columns and "traffic_volume" in m.columns:
    mm = m.copy(); mc = mm.congestion_level.notna() & mm.traffic_volume.notna() & (mm.traffic_volume >= 0)
    mvc = mm.traffic_volume / (mm.road_capacity / 2.0)
    mlab = np.select([mvc < .5, mvc < .8, mvc < 1.0], ["Free-flow", "Moderate", "Heavy"], default="Severe")
    R["original_label_vs_rule_on_valid_volume"] = {"rows": int(mc.sum()),
        "disagreements": int((mm.congestion_level[mc].astype(str).str.strip() != pd.Series(mlab, index=mm.index)[mc]).sum())}

# ----------------------------------------------------------- 3 leakage
for col in ("traffic_volume", "avg_speed", "occupancy"):
    flag = f"{col}_was_missing"
    if flag not in f.columns:
        continue
    g = fs.groupby("road_id")[col]
    prev, nxt = g.shift(1), g.shift(-1)
    mid = (prev + nxt) / 2
    tol = (fs[col].abs() * 0.002).clip(lower=0.06)
    imp = fs[flag] == 1
    med = f[col].median()
    R[f"imputation_pattern_{col}"] = {
        "imputed_rows": int(imp.sum()),
        "imputed_share_equal_midpoint_prev_next": float(((fs[col] - mid).abs() <= tol)[imp & mid.notna()].mean()),
        "observed_share_equal_midpoint_prev_next": float(((fs[col] - mid).abs() <= tol)[~imp & mid.notna()].mean()),
        "imputed_share_equal_global_median": float((fs[col][imp] == med).mean()),
    }
# are imputed inputs adjacent to their own 30-min target row?  (input at t uses t+30)
if "traffic_volume_was_missing" in f.columns:
    R["input_imputed_share"] = float(f.traffic_volume_was_missing.mean())
R["forbidden_columns_present_in_features"] = [c for c in f.columns if c.startswith("target_")]

# ----------------------------------------------------- 4 feature quality
if {"hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos"} <= set(f.columns):
    h = f.ts.dt.hour; dw = f.ts.dt.dayofweek
    R["cyclical_recompute_max_abs_diff"] = {
        "hour_sin": float((np.sin(2 * np.pi * h / 24) - f.hour_sin).abs().max()),
        "dow_sin": float((np.sin(2 * np.pi * dw / 7) - f.day_of_week_sin).abs().max())}
R["lag_or_rolling_columns"] = [c for c in f.columns if any(k in c.lower() for k in ("lag", "roll", "prev", "delta"))]
R["calendar_columns_that_cannot_extrapolate"] = [c for c in ("month", "day_of_year", "day_of_month", "month_sin", "month_cos") if c in f.columns]

# ------------------------------------------------ 5 split / target integrity
stamps = np.array(sorted(f.ts.unique()))
tr_end = pd.Timestamp(stamps[int(len(stamps) * 0.70) - 1]); va_end = pd.Timestamp(stamps[int(len(stamps) * 0.85) - 1])
R["split_boundaries"] = {"train_end": str(tr_end), "validation_end": str(va_end), "test_end": str(f.ts.max())}
for name, mask in {"train": f.ts <= tr_end, "validation": (f.ts > tr_end) & (f.ts <= va_end), "test": f.ts > va_end}.items():
    sub = f[mask]
    R.setdefault("calendar_range_by_split", {})[name] = {
        "months": sorted(int(x) for x in sub.ts.dt.month.unique()),
        "day_of_year": [int(sub.ts.dt.dayofyear.min()), int(sub.ts.dt.dayofyear.max())]}

lk = f.set_index(["road_id", "ts"]).traffic_volume
for hz in (30, 60, 90, 120):
    d = MR / f"{hz}min"
    if not d.exists():
        note(f"missing {d}"); continue
    res = {}
    for part in ("train", "validation"):
        p = d / f"{part}.csv"
        if not p.exists():
            continue
        import csv
        with open(p, newline="", encoding="utf-8-sig") as fh:
            raw_header = next(csv.reader(fh))
        res[f"{part}_duplicate_header_names"] = sorted({c for c in raw_header if raw_header.count(c) > 1})
        x = pd.read_csv(p).loc[:, lambda t: ~t.columns.duplicated()]
        x["ts"] = pd.to_datetime(x.timestamp); x["tt"] = pd.to_datetime(x.target_timestamp)
        res[f"{part}_rows"] = int(len(x))
        res[f"{part}_target_minus_input_minutes_unique"] = sorted(((x.tt - x.ts).dt.total_seconds() / 60).unique().tolist())
        # independent re-derivation of the target from the feature file
        samp = x.sample(min(5000, len(x)), random_state=0)
        look = lk.reindex(pd.MultiIndex.from_arrays([samp.road_id, samp.tt]))
        col = f"target_traffic_volume_{hz}min"
        res[f"{part}_target_volume_mismatch_in_sample"] = int((np.abs(look.to_numpy() - samp[col].to_numpy()) > 1e-6).sum())
        lim = (tr_end if part == "train" else va_end)
        res[f"{part}_target_time_within_partition"] = bool(x.tt.max() <= lim and (part == "train" or x.tt.min() > tr_end))
    tp = d / "test.csv"
    if tp.exists():   # timestamps ONLY - no labels, no features
        t = pd.read_csv(tp, usecols=["timestamp", "target_timestamp"], parse_dates=["timestamp", "target_timestamp"])
        res["test_input_after_validation_end"] = bool(t.timestamp.min() > va_end)
        res["test_target_after_validation_end"] = bool(t.target_timestamp.min() > va_end)
    R[f"model_ready_{hz}min"] = res

R["not_checked"] = NOTES
out.mkdir(parents=True, exist_ok=True)
(out / "audit_results.json").write_text(json.dumps(R, indent=2, default=str))
print(json.dumps(R, indent=2, default=str))
print("\nSaved:", out / "audit_results.json")
