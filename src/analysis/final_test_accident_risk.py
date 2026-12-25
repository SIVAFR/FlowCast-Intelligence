from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, log_loss,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
VALIDATION_PATH = DATA / "validation.csv"
TEST_PATH = DATA / "test.csv"
MODEL_PATH = ROOT / "outputs" / "accident_risk_final" / "accident_risk_30min_xgboost.joblib"

# New folder. The frozen accident_risk_final folder is only READ.
OUT = ROOT / "outputs" / "accident_risk_final_test_evaluation_01"
REPORT = OUT / "final_test_report.json"

TARGET = "target_accident_risk_30min"
FROZEN_VALIDATION_AUC = 0.5764576403834867
FROZEN_THRESHOLD = 0.014853  # chosen on validation in the frozen analysis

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

# ---- one-shot guard: the test set is evaluated exactly once ----
if REPORT.exists():
    raise SystemExit(
        f"STOP: {REPORT} already exists. The test set was already evaluated; "
        "not running again."
    )
if not TEST_PATH.exists():
    raise SystemExit(f"STOP: test file not found: {TEST_PATH}")
if not MODEL_PATH.exists():
    raise SystemExit(f"STOP: frozen model not found: {MODEL_PATH}")

# ---- load frozen model (read only) ----
obj = joblib.load(MODEL_PATH)
model = obj
if isinstance(obj, dict):
    for key in ("pipeline", "model", "estimator"):
        if key in obj and hasattr(obj[key], "predict_proba"):
            model = obj[key]
            break
if not hasattr(model, "predict_proba"):
    raise SystemExit(
        f"STOP: loaded object has no predict_proba. Type: {type(obj)}. "
        f"Dict keys: {list(obj.keys()) if isinstance(obj, dict) else 'n/a'}"
    )


def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"STOP: missing columns in {path.name}: {missing}")
    X = df[FEATURES].copy()
    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    return X, y


def score(X):
    try:
        return model.predict_proba(X)[:, 1]
    except Exception:
        X2 = X.copy()
        for c in CATEGORICAL:
            X2[c] = X2[c].astype(str)
        return model.predict_proba(X2)[:, 1]


# ---- sanity check on VALIDATION (allowed): must reproduce frozen AUC ----
Xv, yv = load(VALIDATION_PATH)
auc_v = roc_auc_score(yv, score(Xv))
print(f"Validation AUC reproduced: {auc_v:.10f}  (frozen: {FROZEN_VALIDATION_AUC:.10f})")
if abs(auc_v - FROZEN_VALIDATION_AUC) > 1e-6:
    raise SystemExit(
        "STOP: validation AUC does not match the frozen value. "
        "Model/feature handling differs from the frozen pipeline. "
        "Test set NOT evaluated."
    )

# ---- single test evaluation ----
Xt, yt = load(TEST_PATH)
if yt.nunique() != 2:
    raise SystemExit("STOP: test target has only one class; AUC undefined.")
p = score(Xt)

auc_t = roc_auc_score(yt, p)
ap_t = average_precision_score(yt, p)
prev = float(yt.mean())
pred = (p >= FROZEN_THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()

result = {
    "evaluation": "Final test evaluation of frozen accident-risk candidate (one-shot)",
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "model_file": str(MODEL_PATH),
    "models_retrained": False,
    "threshold_selected_on": "validation (frozen)",
    "frozen_threshold": FROZEN_THRESHOLD,
    "validation_ROC_AUC_reproduced": float(auc_v),
    "test_rows": int(len(yt)),
    "test_positives": int(yt.sum()),
    "test_prevalence": prev,
    "test_ROC_AUC": float(auc_t),
    "test_PR_AUC": float(ap_t),
    "test_PR_AUC_over_prevalence": float(ap_t / prev),
    "test_brier_score": float(brier_score_loss(yt, p)),
    "test_log_loss": float(log_loss(yt, np.clip(p, 1e-15, 1 - 1e-15))),
    "at_frozen_threshold": {
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "precision": float(tp / (tp + fp)) if (tp + fp) else None,
        "recall": float(tp / (tp + fn)) if (tp + fn) else None,
    },
    "PRD_target_ROC_AUC": 0.75,
    "PRD_target_met": bool(auc_t >= 0.75),
}

OUT.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(result, indent=2))

print("\n=== FINAL TEST RESULT (one-shot) ===")
print(f"Rows: {len(yt)}   Positives: {int(yt.sum())}   Prevalence: {prev:.4%}")
print(f"ROC-AUC: {auc_t:.6f}   (target 0.75 -> {'MET' if auc_t >= 0.75 else 'NOT MET'})")
print(f"PR-AUC:  {ap_t:.6f}   ({ap_t / prev:.2f}x prevalence)")
print(f"At frozen threshold {FROZEN_THRESHOLD}: TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"Saved: {REPORT}")