from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "model_ready" / "30min"
OUT = ROOT / "outputs" / "linear_regression_from_scratch_01"   # new folder
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "target_traffic_volume_30min"
EPOCHS, LR = 3000, 0.1

tr = pd.read_csv(DATA / "train.csv")           # TRAIN + VALIDATION only
va = pd.read_csv(DATA / "validation.csv")
for d in (tr, va):
    d.columns = d.columns.astype(str).str.strip()

CAT = {"road_id", "weather_station_id", "weather_condition", "congestion_level_derived"}
FEATS = ["latitude", "longitude", "traffic_volume", "avg_speed", "occupancy",
         "travel_time", "accident_count", "signal_timing", "road_capacity",
         "temperature", "rainfall", "visibility", "public_holiday", "event_flag",
         "roadwork_flag", "vehicle_share_2W", "vehicle_share_Car",
         "vehicle_share_LCV", "vehicle_share_HCV", "hour", "minute",
         "day_of_week", "is_weekend", "hour_sin", "hour_cos", "day_of_week_sin",
         "day_of_week_cos", "volume_capacity_ratio"]
FEATS = [f for f in FEATS if f in tr.columns and f not in CAT]

Xtr = tr[FEATS].astype(float)
Xva = va[FEATS].astype(float)
med = Xtr.median()
Xtr, Xva = Xtr.fillna(med), Xva.fillna(med)          # train statistics only
mu, sd = Xtr.mean(), Xtr.std().replace(0, 1.0)
Xtr_s = ((Xtr - mu) / sd).to_numpy()
Xva_s = ((Xva - mu) / sd).to_numpy()
ytr, yva = tr[TARGET].to_numpy(float), va[TARGET].to_numpy(float)
ym, ys = ytr.mean(), ytr.std()
ytr_s = (ytr - ym) / ys

# ---- gradient descent written directly in NumPy ----
n = len(Xtr_s)
A = np.hstack([np.ones((n, 1)), Xtr_s])                # bias column
Av = np.hstack([np.ones((len(Xva_s), 1)), Xva_s])
w = np.zeros(A.shape[1])
curve = []
for epoch in range(1, EPOCHS + 1):
    err = A @ w - ytr_s
    loss = float(np.mean(err ** 2))                     # MSE loss
    grad = (2.0 / n) * (A.T @ err)                      # d loss / d w
    w -= LR * grad
    if epoch == 1 or epoch % 250 == 0:
        curve.append({"epoch": epoch, "mse_scaled": loss})
        print(f"epoch {epoch:5d}  loss {loss:.6f}")


def rmse(w_, M):
    p = (M @ w_) * ys + ym
    return float(np.sqrt(np.mean((p - yva) ** 2)))


w_closed = np.linalg.lstsq(A, ytr_s, rcond=None)[0]
sk = LinearRegression().fit(Xtr_s, ytr_s)
p_sk = sk.predict(Xva_s) * ys + ym

res = {
    "features_used": FEATS,
    "validation_RMSE_gradient_descent": rmse(w, Av),
    "validation_RMSE_closed_form_lstsq": rmse(w_closed, Av),
    "validation_RMSE_sklearn": float(np.sqrt(np.mean((p_sk - yva) ** 2))),
    "max_weight_diff_gd_vs_closed_form": float(np.max(np.abs(w - w_closed))),
    "epochs": EPOCHS, "learning_rate": LR, "test_data_loaded": False,
}
pd.DataFrame(curve).to_csv(OUT / "loss_curve.csv", index=False)
(OUT / "report.json").write_text(json.dumps(res, indent=2))
print("\n=== RESULT (validation) ===")
for k in ("validation_RMSE_gradient_descent", "validation_RMSE_closed_form_lstsq",
          "validation_RMSE_sklearn", "max_weight_diff_gd_vs_closed_form"):
    print(f"{k}: {res[k]:.6f}")