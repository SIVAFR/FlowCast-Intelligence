from pathlib import Path
from datetime import datetime, timezone
import sys
import platform
import hashlib
import json
import importlib.metadata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.model_service import _regression_model_path

OUTPUT = ROOT / "outputs" / "reproducibility_audit_01"

HORIZONS = (30, 60, 90, 120)
TARGETS = ("traffic_volume", "avg_speed", "travel_time")


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def file_record(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return {
        "path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Nothing was overwritten."
        )

    files = []

    # Deployed regression models.
    for horizon in HORIZONS:
        for target in TARGETS:
            model_path = _regression_model_path(target, horizon)
            files.append(file_record(model_path))

    # All chronological dataset splits.
    for horizon in HORIZONS:
        for split in ("train", "validation", "test"):
            path = (
                ROOT / "data" / "model_ready"
                / f"{horizon}min" / f"{split}.csv"
            )
            files.append(file_record(path))

    # Backend and experiment scripts.
    important_files = [
        ROOT / "backend" / "model_service.py",
        ROOT / "backend" / "service.py",
        ROOT / "requirements.txt",
        ROOT / "scripts" / "calibrate_regression_intervals.py",
        ROOT / "scripts" / "evaluate_regression_intervals.py",
    ]

    for path in important_files:
        files.append(file_record(path))

    # Calibration and evaluation outputs.
    output_files = [
        ROOT / "outputs" / "uncertainty_calibration_01"
        / "calibration_summary.csv",
        ROOT / "outputs" / "uncertainty_calibration_01"
        / "calibration_summary.json",
        ROOT / "outputs" / "uncertainty_test_evaluation_01"
        / "test_interval_evaluation.csv",
        ROOT / "outputs" / "uncertainty_test_evaluation_01"
        / "test_interval_evaluation.json",
    ]

    for path in output_files:
        files.append(file_record(path))

    packages = {}

    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")

        if name:
            packages[name] = distribution.version

    manifest = {
        "project": "FlowCast",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "installed_packages": dict(sorted(packages.items())),
        "experiment": {
            "horizons_minutes": list(HORIZONS),
            "regression_targets": list(TARGETS),
            "calibration_source": "Validation splits",
            "evaluation_source": "Held-out test splits",
            "models_retrained": False,
        },
        "file_count": len(files),
        "files": files,
    }

    OUTPUT.mkdir(parents=True)

    manifest_path = OUTPUT / "reproducibility_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Reproducibility manifest created.")
    print(f"Files recorded: {len(files)}")
    print(f"Packages recorded: {len(packages)}")
    print(f"Python: {platform.python_version()}")
    print(f"Output: {manifest_path}")


if __name__ == "__main__":
    main()