from pathlib import Path
import sys
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.model_service import (
    _regression_model_path,
    _prepare_pipeline_input,
    load_joblib_model,
)

CALIBRATION_DIR = ROOT / "outputs" / "uncertainty_calibration_01"
CALIBRATION_FILE = CALIBRATION_DIR / "calibration_summary.json"

OUTPUT = ROOT / "outputs" / "uncertainty_test_evaluation_01"

HORIZONS = (30, 60, 90, 120)
TARGETS = ("traffic_volume", "avg_speed", "travel_time")


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Nothing was overwritten."
        )

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(CALIBRATION_FILE)

    calibration = json.loads(
        CALIBRATION_FILE.read_text(encoding="utf-8")
    )

    calibration_lookup = {
        (row["horizon_minutes"], row["target"]): row
        for row in calibration["results"]
    }

    results = []

    for horizon in HORIZONS:
        test_path = (
            ROOT
            / "data"
            / "model_ready"
            / f"{horizon}min"
            / "test.csv"
        )

        if not test_path.exists():
            raise FileNotFoundError(test_path)

        data = pd.read_csv(test_path)

        for target in TARGETS:
            key = (horizon, target)

            if key not in calibration_lookup:
                raise ValueError(
                    f"Missing frozen calibration for {key}"
                )

            calibration_row = calibration_lookup[key]

            target_column = f"target_{target}_{horizon}min"

            if target_column not in data.columns:
                raise ValueError(
                    f"Missing target column: {target_column}"
                )

            model_path = _regression_model_path(target, horizon)

            if not model_path.exists():
                raise FileNotFoundError(model_path)

            model = load_joblib_model(str(model_path))

            # Match the deployed backend preprocessing exactly.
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

            predictions = predictions[valid]
            actual = actual[valid]

            if len(actual) == 0:
                raise ValueError(
                    f"No valid test rows for {target}, {horizon}."
                )

            row = {
                "horizon_minutes": horizon,
                "target": target,
                "model_file": model_path.name,
                "test_rows": int(len(actual)),
                "test_file": str(test_path.relative_to(ROOT)),
                "q90": calibration_row["q90"],
                "q95": calibration_row["q95"],
                "coverage_90_actual": float(
                    np.mean(
                        (actual >= predictions - calibration_row["q90"])
                        & (actual <= predictions + calibration_row["q90"])
                    )
                ),
                "coverage_95_actual": float(
                    np.mean(
                        (actual >= predictions - calibration_row["q95"])
                        & (actual <= predictions + calibration_row["q95"])
                    )
                ),
                "width_90_average": float(
                    2 * calibration_row["q90"]
                ),
                "width_95_average": float(
                    2 * calibration_row["q95"]
                ),
                "model_sha256": sha256(model_path),
                "test_sha256": sha256(test_path),
            }

            results.append(row)

            print(
                f"{horizon}min | {target} | "
                f"90% coverage={row['coverage_90_actual']:.2%} | "
                f"95% coverage={row['coverage_95_actual']:.2%}"
            )

    OUTPUT.mkdir(parents=True)

    csv_path = OUTPUT / "test_interval_evaluation.csv"
    json_path = OUTPUT / "test_interval_evaluation.json"

    summary = {
        "evaluation_data": "Held-out test splits",
        "calibration_source": "Frozen validation residual quantiles",
        "calibration_modified": False,
        "models_retrained": False,
        "results": results,
    }

    pd.DataFrame(results).to_csv(csv_path, index=False)

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nTest interval evaluation completed.")
    print(f"Results: {OUTPUT}")
    print(f"CSV: {csv_path.name}")
    print(f"JSON: {json_path.name}")


if __name__ == "__main__":
    main()