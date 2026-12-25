from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
MODEL_PATH = ROOT / "outputs" / "accident_risk_final" / "accident_risk_30min_xgboost.joblib"
OUT = ROOT / "outputs" / "accident_metric_operating_points_01"   # new folder
TARGET = "target_accident_risk_30min"
FROZEN_VAL_AUC = 0.5764576403834867

FEATURES = [
    "avg_speed", "traffic_volume", "occupancy", "volume_capacity_ratio",
    "signal_timing", "vehicle_share_HCV", "vehicle_share_Car", "travel_time",
    "road_capacity", "rainfall", "visibility", "temperature",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
    "is_weekend", "public_holiday", "event_flag", "roadwork_flag",
    "accident_count", "road_id", "weather_condition", "congestion_level_derived",
]
CATEGORICAL = ["road_id", "weather_condition", "congestion_level_derived"]

obj = joblib.load(MODEL_PATH)
model = obj
if isinstance(obj, dict):
    for key in ("pipeline", "model", "estimator"):
        if key in obj and hasattr(obj[key], "predict_proba"):
            model = obj[key]
            break
if not hasattr(model, "predict_proba"):
    raise SystemExit(f"STOP: loaded object has no predict_proba: {type(obj)}")

va = pd.read_csv(DATA / "validation.csv")      # VALIDATION ONLY. Test not loaded.
va.columns = va.columns.astype(str).str.strip()
X = va[FEATURES].copy()
y = pd.to_numeric(va[TARGET], errors="raise").astype(int).to_numpy()
try:
    p = model.predict_proba(X)[:, 1]
except Exception:
    X2 = X.copy()
    for c in CATEGORICAL:
        X2[c] = X2[c].astype(str)
    p = model.predict_proba(X2)[:, 1]

auc = roc_auc_score(y, p)
print(f"Validation ROC-AUC reproduced: {auc:.8f} (frozen {FROZEN_VAL_AUC:.8f})")
if abs(auc - FROZEN_VAL_AUC) > 1e-6:
    raise SystemExit("STOP: does not reproduce the frozen validation AUC.")

n, pos = len(y), int(y.sum())
order = np.argsort(-p, kind="stable")
rows = []
for f in (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
    k = int(round(f * n))
    pred = np.zeros(n, dtype=int)
    pred[order[:k]] = 1
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / pos
    prec = tp / max(tp + fp, 1)
    tnr = tn / (tn + fp)
    rows.append({
        "flag_%_of_windows": int(f * 100),
        "recall": round(rec, 3),
        "precision": round(prec, 4),
        "accuracy": round((tp + tn) / n, 3),
        "balanced_acc": round((rec + tnr) / 2, 3),
        "F1": round(2 * prec * rec / max(prec + rec, 1e-12), 4),
        "lift_vs_random": round(rec / f, 2),
    })

df = pd.DataFrame(rows)
print(f"\nValidation: {n} windows, {pos} accidents ({pos / n:.2%})")
print(df.to_string(index=False))
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "operating_points.csv", index=False)
(OUT / "report.json").write_text(json.dumps(
    {"validation_ROC_AUC": float(auc), "test_data_loaded": False}, indent=2))
print(f"\nSaved: {OUT}")