from pathlib import Path
import sys
import hashlib
import json
import math

import numpy as np
import pandas as pd

# Add the FlowCast project root to Python's import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.model_service import (
    _regression_model_path,
    _prepare_pipeline_input,
    load_joblib_model,
)

OUTPUT = ROOT / "outputs" / "uncertainty_calibration_01"

HORIZONS = (30, 60, 90, 120)
TARGETS = ("traffic_volume", "avg_speed", "travel_time")
COVERAGES = (0.90, 0.95)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def conformal_quantile(scores, coverage):
    scores = np.sort(np.asarray(scores, dtype=float))

    n = len(scores)
    rank = math.ceil((n + 1) * coverage)
    rank = min(max(rank, 1), n)

    return float(scores[rank - 1])


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Nothing was overwritten."
        )

    OUTPUT.mkdir(parents=True)

    results = []

    for horizon in HORIZONS:

        validation_path = (
            ROOT
            / "data"
            / "model_ready"
            / f"{horizon}min"
            / "validation.csv"
        )

        data = pd.read_csv(validation_path)

        for target in TARGETS:

            target_column = f"target_{target}_{horizon}min"

            if target_column not in data.columns:
                raise ValueError(
                    f"Missing target column: {target_column}"
                )

            model_path = _regression_model_path(
                target,
                horizon
            )

            if not model_path.exists():
                raise FileNotFoundError(model_path)

            model = load_joblib_model(str(model_path))

            # Use the exact preprocessing from the backend.
            X = _prepare_pipeline_input(model, data)

            predictions = np.asarray(
                model.predict(X)
            ).reshape(-1)

            actual = pd.to_numeric(
                data[target_column],
                errors="coerce"
            ).to_numpy(dtype=float)

            if len(predictions) != len(actual):
                raise ValueError(
                    "Prediction and target counts differ."
                )

            valid = (
                np.isfinite(predictions)
                & np.isfinite(actual)
            )

            residuals = actual[valid] - predictions[valid]

            if len(residuals) == 0:
                raise ValueError(
                    f"No valid residuals for {target}, {horizon}."
                )

            absolute_residuals = np.abs(residuals)

            row = {
                "horizon_minutes": horizon,
                "target": target,
                "model_file": model_path.name,
                "validation_file": str(
                    validation_path.relative_to(ROOT)
                ),
                "validation_rows": int(len(data)),
                "calibration_rows": int(len(residuals)),
                "mae": float(
                    np.mean(absolute_residuals)
                ),
                "rmse": float(
                    np.sqrt(np.mean(residuals ** 2))
                ),
                "q90": conformal_quantile(
                    absolute_residuals,
                    0.90
                ),
                "q95": conformal_quantile(
                    absolute_residuals,
                    0.95
                ),
                "model_sha256": sha256(model_path),
                "validation_sha256": sha256(validation_path),
            }

            results.append(row)

            print(
                f"OK: {horizon}min | {target} | "
                f"rows={len(residuals)} | "
                f"q90={row['q90']:.4f} | "
                f"q95={row['q95']:.4f}"
            )

    csv_path = OUTPUT / "calibration_summary.csv"
    json_path = OUTPUT / "calibration_summary.json"

    summary = {
        "method": "Absolute validation residual quantiles",
        "intervals": ["90%", "95%"],
        "calibration_data": "Validation splits only",
        "test_data_used": False,
        "models_retrained": False,
        "results": results,
    }

    pd.DataFrame(results).to_csv(
        csv_path,
        index=False
    )

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nCalibration completed.")
    print(f"Results: {OUTPUT}")
    print(f"CSV: {csv_path.name}")
    print(f"JSON: {json_path.name}")


if __name__ == "__main__":
    main()