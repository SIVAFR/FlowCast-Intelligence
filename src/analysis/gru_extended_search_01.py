from pathlib import Path
import gc
import json
import random
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

import tune_sequence_models as T   # import-safe: its main() is guarded

warnings.filterwarnings("ignore")

OUT = T.ROOT / "outputs" / "gru_extended_search_01"   # new folder
OUT.mkdir(parents=True, exist_ok=True)

L = 12                  # sequence length (best in the earlier search)
N_RANDOM = 8            # lower for a faster run
EPOCHS = 30
SEARCH_SEED = 42
EXTRA_SEEDS = [43, 44]
SPACE = dict(layers=[1, 2], units=[64, 128, 256], dropout=[0.1, 0.2, 0.3],
             lr=[0.0005, 0.001, 0.002], batch=[128, 256, 512])
EXPECTED_CLASSICAL_RMSE = 54.5321   # aligned validation RMSE from the earlier run


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)


def build_gru(input_shape, units, layers, dropout, lr):
    inp = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.GRU(units, return_sequences=(layers == 2))(inp)
    if layers == 2:
        x = tf.keras.layers.Dropout(dropout)(x)
        x = tf.keras.layers.GRU(units)(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    out = tf.keras.layers.Dense(1)(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return m


# ---------------- data: TRAIN + VALIDATION only (test never loaded) ----------
train = (pd.read_csv(T.TRAIN_FILE, parse_dates=["timestamp"])
         .sort_values(["road_id", "timestamp"]).reset_index(drop=True))
val = (pd.read_csv(T.VAL_FILE, parse_dates=["timestamp"])
       .sort_values(["road_id", "timestamp"]).reset_index(drop=True))
benchmark = joblib.load(T.BENCHMARK_FILE)
feature_columns = list(benchmark.feature_names_in_)

pre = T.build_preprocessor(feature_columns)
Xtr_rows = T.to_dense_float32(pre.fit_transform(train[feature_columns]))
Xva_rows = T.to_dense_float32(pre.transform(val[feature_columns]))

X_train, y_train, _ = T.make_sequences(train, Xtr_rows, L)
X_val, y_val, endpoints = T.make_sequences(val, Xva_rows, L)

classical_pred = benchmark.predict(val.iloc[endpoints][feature_columns])
classical_rmse = float(T.calculate_metrics(y_val, classical_pred)["RMSE"])
print(f"train seq {len(X_train)}  val seq {len(X_val)}  "
      f"aligned classical validation RMSE {classical_rmse:.4f}")
if abs(classical_rmse - EXPECTED_CLASSICAL_RMSE) > 0.05:
    raise SystemExit("STOP: aligned classical RMSE differs from the earlier run; "
                     "data preparation does not match. Paste this message.")

scaler = StandardScaler()
y_train_s = scaler.fit_transform(np.asarray(y_train).reshape(-1, 1)).astype(np.float32)
y_val_s = scaler.transform(np.asarray(y_val).reshape(-1, 1)).astype(np.float32)
input_shape = (L, X_train.shape[2])


def train_one(cfg, seed):
    set_seed(seed)
    if cfg["builder"] == "orig":
        T.DROPOUT, T.LEARNING_RATE = cfg["dropout"], cfg["lr"]
        model = T.build_model("GRU", input_shape, cfg["units"])
    else:
        model = build_gru(input_shape, cfg["units"], cfg["layers"],
                          cfg["dropout"], cfg["lr"])
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                            restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                patience=3, min_lr=1e-5)]
    model.fit(X_train, y_train_s, validation_data=(X_val, y_val_s),
              epochs=EPOCHS, batch_size=cfg["batch"], callbacks=cbs, verbose=0)
    pred = scaler.inverse_transform(
        model.predict(X_val, batch_size=1024, verbose=0)).ravel()
    rmse = float(T.calculate_metrics(y_val, pred)["RMSE"])
    return model, pred, rmse


# ---------------- configs ----------------
configs = [
    dict(name="ref_orig_builder", builder="orig", layers=1, units=128,
         dropout=0.2, lr=0.001, batch=256),
    dict(name="ref_my_builder", builder="mine", layers=1, units=128,
         dropout=0.2, lr=0.001, batch=256),
]
rng = np.random.default_rng(7)
seen = {(1, 128, 0.2, 0.001, 256)}
while len(configs) < 2 + N_RANDOM:
    c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
    key = (c["layers"], c["units"], c["dropout"], c["lr"], c["batch"])
    if key in seen:
        continue
    seen.add(key)
    configs.append(dict(name=f"rand_{len(configs) - 2:02d}", builder="mine",
                        layers=int(c["layers"]), units=int(c["units"]),
                        dropout=float(c["dropout"]), lr=float(c["lr"]),
                        batch=int(c["batch"])))

rows, best = [], None
t0 = time.time()
for cfg in configs:
    model, pred, rmse = train_one(cfg, SEARCH_SEED)
    gain = 100 * (classical_rmse - rmse) / classical_rmse
    print(f"{cfg['name']:18s} L{cfg['layers']} u{cfg['units']} d{cfg['dropout']} "
          f"lr{cfg['lr']} b{cfg['batch']}  val RMSE {rmse:.4f} "
          f"({gain:+.2f}% vs classical)  [{time.time()-t0:.0f}s]")
    rows.append({**cfg, "val_RMSE": rmse, "gain_vs_classical_pct": gain})
    if best is None or rmse < best["rmse"]:
        if best is not None:
            del best["model"]
            gc.collect()
        best = dict(cfg=cfg, rmse=rmse, pred=pred, model=model)
    else:
        del model
        gc.collect()
    pd.DataFrame(rows).to_csv(OUT / "search_results.csv", index=False)

# ---------------- seed averaging of the best config ----------------
bc = best["cfg"]
print(f"\nBest single config: {bc['name']}  val RMSE {best['rmse']:.4f}")
models, preds, rmses = [best["model"]], [best["pred"]], [best["rmse"]]
for s in EXTRA_SEEDS:
    m, p, r = train_one(bc, s)
    print(f"  seed {s}: val RMSE {r:.4f}")
    models.append(m); preds.append(p); rmses.append(r)

avg_pred = np.mean(preds, axis=0)
avg_rmse = float(T.calculate_metrics(y_val, avg_pred)["RMSE"])
avg_gain = 100 * (classical_rmse - avg_rmse) / classical_rmse

for i, m in enumerate(models):
    m.save(OUT / f"best_gru_seed{[SEARCH_SEED] + EXTRA_SEEDS}[{i}].keras".replace(
        "[", "_").replace("]", "").replace(", ", "-"))
joblib.dump(pre, OUT / "preprocessor.joblib")
joblib.dump(scaler, OUT / "target_scaler.joblib")

print("\n=== RESULT (validation only; test untouched) ===")
print(f"Classical aligned validation RMSE : {classical_rmse:.4f}")
print(f"Previous tuned GRU (1 layer)       : 54.2152  (+0.58% vs classical)")
print(f"Best single seed                   : {min(rmses):.4f}  seeds: {[round(r, 3) for r in rmses]}")
print(f"3-seed average GRU                 : {avg_rmse:.4f}  ({avg_gain:+.2f}% vs classical)")
print("Previous GRU lost 0.73 points between validation and test (relative to classical).")
print("Go to a one-shot test evaluation only if the 3-seed average beats classical by >= 1.0%.")

(OUT / "search_report.json").write_text(json.dumps({
    "classical_validation_RMSE": classical_rmse, "best_config": bc,
    "seed_RMSEs": rmses, "avg_3seed_RMSE": avg_rmse,
    "avg_3seed_gain_vs_classical_pct": avg_gain,
    "test_data_loaded": False,
    "note": "callbacks: EarlyStopping(patience 6), ReduceLROnPlateau(0.5, patience 3)"},
    indent=2))