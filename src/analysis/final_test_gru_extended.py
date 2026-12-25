from pathlib import Path
import json
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import tune_sequence_models as T   # import-safe: its main() is guarded

warnings.filterwarnings("ignore")

OUT = T.ROOT / "outputs" / "gru_extended_search_01"
REPORT = OUT / "final_test_report.json"
TEST_FILE = T.ROOT / "data" / "model_ready" / "30min" / "test.csv"
L = 12
EXPECTED_VAL_AVG = 52.4116
EXPECTED_TEST_N = 19147
EXPECTED_CLASSICAL_TEST_RMSE = 56.829362

# ---- one-shot guard ----
if REPORT.exists():
    raise SystemExit(f"STOP: {REPORT} exists. Test already evaluated; not running again.")
model_files = sorted(OUT.glob("best_gru_seed*.keras"))
if len(model_files) != 3:
    raise SystemExit(f"STOP: expected 3 saved models in {OUT}, found {len(model_files)}: "
                     f"{[f.name for f in model_files]}")
if not TEST_FILE.exists():
    raise SystemExit(f"STOP: test file not found: {TEST_FILE}")

models = [tf.keras.models.load_model(f, compile=False) for f in model_files]
pre = joblib.load(OUT / "preprocessor.joblib")
scaler = joblib.load(OUT / "target_scaler.joblib")
benchmark = joblib.load(T.BENCHMARK_FILE)
feature_columns = list(benchmark.feature_names_in_)


def prep(path):
    df = (pd.read_csv(path, parse_dates=["timestamp"])
          .sort_values(["road_id", "timestamp"]).reset_index(drop=True))
    rows = T.to_dense_float32(pre.transform(df[feature_columns]))
    X, y, ends = T.make_sequences(df, rows, L)
    return df, X, np.asarray(y), ends


def gru_preds(X):
    return [scaler.inverse_transform(m.predict(X, batch_size=1024, verbose=0)).ravel()
            for m in models]


def rmse(y, p):
    return float(T.calculate_metrics(y, p)["RMSE"])


# ---- sanity on VALIDATION (allowed): loaded models must reproduce 52.41 ----
vdf, Xv, yv, _ = prep(T.VAL_FILE)
pv = gru_preds(Xv)
val_avg = rmse(yv, np.mean(pv, axis=0))
print(f"Validation 3-seed average reproduced: {val_avg:.4f} (expected {EXPECTED_VAL_AVG})")
if abs(val_avg - EXPECTED_VAL_AVG) > 0.05:
    raise SystemExit("STOP: loaded models do not reproduce validation. Test NOT evaluated.")

# ---- single test evaluation ----
tdf, Xt, yt, ends = prep(TEST_FILE)
print(f"Test sequences: {len(Xt)} (expected {EXPECTED_TEST_N})")
if len(Xt) != EXPECTED_TEST_N:
    raise SystemExit("STOP: test sequence count differs from the earlier comparison. "
                     "Test NOT evaluated.")
classical = benchmark.predict(tdf.iloc[ends][feature_columns])
c_rmse = rmse(yt, classical)
print(f"Classical test RMSE: {c_rmse:.6f} (expected {EXPECTED_CLASSICAL_TEST_RMSE})")
if abs(c_rmse - EXPECTED_CLASSICAL_TEST_RMSE) > 0.01:
    raise SystemExit("STOP: classical test RMSE differs from the earlier comparison. "
                     "Test NOT evaluated.")

pt = gru_preds(Xt)
seed_rmse = [rmse(yt, p) for p in pt]
avg_pred = np.mean(pt, axis=0)
avg_metrics = T.calculate_metrics(yt, avg_pred)
avg_rmse = float(avg_metrics["RMSE"])


def pct(r):
    return 100 * (c_rmse - r) / c_rmse


result = {
    "evaluation": "One-shot final test evaluation, extended GRU (3 seeds)",
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "models_retrained": False,
    "selection_data": "validation only",
    "test_sequences": int(len(Xt)),
    "classical_test_RMSE": c_rmse,
    "gru_seed_RMSEs_test": dict(zip(["seed42", "seed43", "seed44"], seed_rmse)),
    "gru_seed42_gain_vs_classical_pct": pct(seed_rmse[0]),
    "gru_3seed_avg_metrics": {k: float(v) for k, v in avg_metrics.items()},
    "gru_3seed_avg_gain_vs_classical_pct": pct(avg_rmse),
    "avg_beats_classical": bool(avg_rmse < c_rmse),
    "seed42_beats_classical": bool(seed_rmse[0] < c_rmse),
    "validation_3seed_avg_RMSE": val_avg,
    "note": ("Test split was already used for earlier baseline/tuned GRU, LSTM and "
             "ensemble comparisons; this is a new candidate evaluated once, not selected from."),
}
OUT.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(result, indent=2))

print("\n=== FINAL TEST RESULT (one-shot) ===")
print(f"Classical            : {c_rmse:.4f}")
for s, r in zip((42, 43, 44), seed_rmse):
    print(f"GRU seed {s}          : {r:.4f}  ({pct(r):+.2f}% vs classical)")
print(f"GRU 3-seed average   : {avg_rmse:.4f}  ({pct(avg_rmse):+.2f}% vs classical)")
print(f"Saved: {REPORT}")