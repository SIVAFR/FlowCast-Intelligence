
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "outputs/congestion_gru_classifier_oof_recovery_01/"
    "aligned_hybrid_gru_predictions.csv"
)

OUTPUT = ROOT / "outputs/gru_probability_audit_01"

def normalize(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)

def score(y, p):
    return f1_score(
        y, p.argmax(axis=1),
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )

def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    OUTPUT.mkdir(parents=True)

    df = pd.read_csv(INPUT)
    y = df["actual"].to_numpy(dtype=int)

    hybrid = df[
        [f"hybrid_p{i}" for i in range(4)]
    ].to_numpy(float)

    gru = df[
        [f"gru_p{i}" for i in range(4)]
    ].to_numpy(float)

    print("PROBABILITY SUM AUDIT")
    rows = []

    for fold in sorted(df["fold"].unique()):
        mask = df["fold"].to_numpy() == fold

        for name, p in [("hybrid", hybrid), ("gru", gru)]:
            sums = p[mask].sum(axis=1)

            rows.append({
                "fold": int(fold),
                "model": name,
                "mean_sum": sums.mean(),
                "min_sum": sums.min(),
                "max_sum": sums.max(),
                "rows_outside_1e-5": int(
                    np.sum(np.abs(sums - 1) > 1e-5)
                ),
            })

    sums_df = pd.DataFrame(rows)
    print(sums_df.to_string(index=False))
    sums_df.to_csv(OUTPUT / "probability_sums.csv", index=False)

    # Compare raw and normalized probability blending.
    h_norm = normalize(hybrid)
    g_norm = normalize(gru)

    results = []

    for fold in sorted(df["fold"].unique()):
        mask = df["fold"].to_numpy() == fold
        actual = y[mask]

        candidates = {
            "raw_hybrid": hybrid[mask],
            "normalized_hybrid": h_norm[mask],
            "raw_gru": gru[mask],
            "normalized_gru": g_norm[mask],
        }

        for weight in [0.10, 0.15, 0.20, 0.25, 0.30]:
            candidates[f"normalized_blend_{weight:.2f}"] = (
                (1 - weight) * h_norm[mask]
                + weight * g_norm[mask]
            )

        for name, p in candidates.items():
            p = normalize(p)

            results.append({
                "fold": int(fold),
                "model": name,
                "macro_f1": score(actual, p),
                "log_loss": log_loss(
                    actual, p, labels=[0, 1, 2, 3]
                ),
            })

    # Pooled results
    candidates = {
        "raw_hybrid": hybrid,
        "normalized_hybrid": h_norm,
        "normalized_gru": g_norm,
    }

    for weight in [0.10, 0.15, 0.20, 0.25, 0.30]:
        candidates[f"normalized_blend_{weight:.2f}"] = (
            (1 - weight) * h_norm + weight * g_norm
        )

    for name, p in candidates.items():
        p = normalize(p)

        results.append({
            "fold": "POOLED",
            "model": name,
            "macro_f1": score(y, p),
            "log_loss": log_loss(
                y, p, labels=[0, 1, 2, 3]
            ),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT / "normalized_blend_metrics.csv",
        index=False,
    )

    print("\nNORMALIZED RESULTS")
    print(results_df.to_string(index=False))
    print("\nOutput:", OUTPUT)

if __name__ == "__main__":
    main()
