"""Package the saved FlowCast congestion + accident models into one ZIP.

SAFE: only READS existing files and WRITES one new zip in the project root.
No retraining, nothing overwritten, nothing deleted.
Run from the project root:   python package_models.py
"""
import datetime as dt
import json
import sys
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
LIMIT = 80 * 1024 * 1024  # skip any single file above 80 MB
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
ZIP = ROOT / f"FlowCast_model_artifacts_{stamp}.zip"
log = []

CONG_DIR = OUT / "congestion_corridor_final_test_01"
CONG_EXP = [OUT / "congestion_corridor_features_experiment_01",
            OUT / "congestion_corridor_features_experiment_02"]
ACC_DIR = OUT / "accident_risk_final"
ACC_TEST = OUT / "accident_risk_final_test_evaluation_01"
SCRIPTS = ROOT / "src" / "analysis"


def add(zf, src: Path, arc: str):
    if not src.exists():
        log.append(f"MISSING  {src}")
        return False
    if src.stat().st_size > LIMIT:
        log.append(f"TOO BIG  {src} ({src.stat().st_size/1e6:.0f} MB) skipped")
        return False
    zf.write(src, arc)
    log.append(f"added    {arc}  <-  {src.relative_to(ROOT)}")
    return True


def add_dir(zf, d: Path, arc_root: str, patterns=("*.json", "*.csv", "*.md", "*.txt")):
    if not d.exists():
        log.append(f"MISSING  {d}")
        return
    for p in patterns:
        for f in sorted(d.glob(p)):
            if f.is_file() and f.stat().st_size <= 5 * 1024 * 1024:
                add(zf, f, f"{arc_root}/{f.name}")


def catboost_info(path: Path):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier()
    m.load_model(str(path))
    return {
        "file": path.name,
        "feature_names_in_order": list(m.feature_names_),
        "n_features": len(m.feature_names_),
        "categorical_feature_indices": list(m.get_cat_feature_indices()),
        "classes": [int(c) if str(c).lstrip("-").isdigit() else str(c) for c in m.classes_],
        "params": {k: str(v) for k, v in m.get_params().items()},
    }


def joblib_info(path: Path):
    import joblib
    obj = joblib.load(path)
    info = {"file": path.name, "python_type": str(type(obj))}
    cur = obj
    if isinstance(obj, dict):
        info["dict_keys"] = list(obj.keys())
        for k in ("model", "pipeline", "estimator", "clf"):
            if k in obj:
                cur = obj[k]
                break
        for k in ("features", "feature_names", "feature_columns", "columns"):
            if k in obj:
                info["feature_list_from_dict"] = list(obj[k])
    if hasattr(cur, "steps"):
        info["pipeline_steps"] = [(n, str(type(s))) for n, s in cur.steps]
        cur = cur.steps[-1][1]
    for attr in ("feature_names_in_",):
        if hasattr(cur, attr):
            info["feature_names_in_order"] = [str(x) for x in getattr(cur, attr)]
    if "feature_names_in_order" not in info and hasattr(cur, "get_booster"):
        try:
            fn = cur.get_booster().feature_names
            if fn:
                info["feature_names_in_order"] = list(fn)
        except Exception as e:
            info["booster_error"] = str(e)
    try:
        info["params"] = {k: str(v) for k, v in cur.get_params().items()}
    except Exception:
        pass
    return info


def versions():
    out = {"python": sys.version.split()[0]}
    for pkg in ("catboost", "xgboost", "scikit-learn", "joblib", "pandas", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = "not installed"
    return out


def header_cols():
    p = ROOT / "data" / "model_ready" / "30min" / "train.csv"
    if p.exists():
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[0].split(",")
    return None


README = """# FlowCast model artifacts

Two separate models. Nothing here was retrained for this package; these are the
exact files saved by the original experiments.

## congestion/  (4-class: Free-flow, Moderate, Heavy, Severe)
- `models/*.cbm`  CatBoost multiclass models saved by `congestion_corridor_final_test_01.py`
  (one file per arm/seed; the 2-seed mean of the corridor arm gave test Macro-F1 0.774).
- `feature_info.json`  exact feature names IN ORDER, classes, params (read from the model files).
- `reports/`  experiment + final test reports that say which run produced which file.
- `code/`  the scripts that built the corridor features and trained/evaluated the model.
  The corridor features (cor_vcr, cor_vcr_lag1, cor_speed, cor_speed_lag1, own_vcr_minus_cor)
  are computed in these scripts, not stored in the model: recompute them the same way.

Load:
    from catboost import CatBoostClassifier
    import pandas as pd, json
    m = CatBoostClassifier(); m.load_model("congestion/models/<file>.cbm")
    feats = json.load(open("congestion/feature_info.json"))["models"][0]["feature_names_in_order"]
    proba = m.predict_proba(df[feats])          # df must hold these columns, same order
    pred = proba.argmax(axis=1)                 # map to class labels via m.classes_

## accident/  (binary: accident in next 30 min on the same road)
- `models/accident_risk_30min_xgboost.joblib`  frozen XGBoost. Final one-shot test ROC-AUC 0.602055.
- `feature_info.json`  feature names in order when stored in the file; see notes.
- `reports/`  final test report and finalisation reports.
- `code/`  finalize_accident_risk.py / final_test_accident_risk.py (how inputs were built).

Load:
    import joblib
    obj = joblib.load("accident/models/accident_risk_30min_xgboost.joblib")
    # may be a bare estimator, a Pipeline, or a dict - see feature_info.json "python_type"
    p = obj.predict_proba(X)[:, 1]              # ROC-AUC ranking score

## Honest notes
- The accident model is the FROZEN original. No improved version was selected: the
  tuned/corridor/balancing variants did not give a reliable gain.
- Chronological data only: train < validation < test. Never random-split.
- Environment versions: see `environment.json`.
"""


def main():
    info = {"congestion": {"models": []}, "accident": {"models": []}}
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        # ---- congestion
        cbms = sorted(CONG_DIR.glob("*.cbm")) if CONG_DIR.exists() else []
        if not cbms:
            log.append(f"NO .cbm FILES in {CONG_DIR}")
        for f in cbms:
            if add(zf, f, f"congestion/models/{f.name}"):
                try:
                    info["congestion"]["models"].append(catboost_info(f))
                except Exception as e:
                    info["congestion"]["models"].append({"file": f.name, "error": str(e)})
        add_dir(zf, CONG_DIR, "congestion/reports")
        for d in CONG_EXP:
            add_dir(zf, d, f"congestion/reports/{d.name}")
        for s in ("congestion_corridor_final_test_01.py",
                  "congestion_corridor_features_experiment_01.py",
                  "congestion_corridor_features_experiment_02.py",
                  "catboost_final_congestion_attempt.py"):
            add(zf, SCRIPTS / s, f"congestion/code/{s}")

        # ---- accident
        jl = sorted(ACC_DIR.glob("*.joblib")) if ACC_DIR.exists() else []
        if not jl:
            log.append(f"NO .joblib FILES in {ACC_DIR}")
        for f in jl:
            if add(zf, f, f"accident/models/{f.name}"):
                try:
                    info["accident"]["models"].append(joblib_info(f))
                except Exception as e:
                    info["accident"]["models"].append({"file": f.name, "error": str(e)})
        add_dir(zf, ACC_DIR, "accident/reports")
        add_dir(zf, ACC_TEST, "accident/reports/final_test")
        for s in ("finalize_accident_risk.py", "final_test_accident_risk.py",
                  "accident_risk_competition.py"):
            add(zf, SCRIPTS / s, f"accident/code/{s}")

        cols = header_cols()
        info["model_ready_columns"] = cols
        zf.writestr("congestion/feature_info.json", json.dumps(info["congestion"], indent=2))
        zf.writestr("accident/feature_info.json", json.dumps(info["accident"], indent=2))
        zf.writestr("model_ready_columns.json", json.dumps(cols, indent=2))
        zf.writestr("environment.json", json.dumps(versions(), indent=2))
        zf.writestr("README.md", README)
        zf.writestr("PACKAGING_LOG.txt", "\n".join(log))

    print("\n".join(log))
    print(f"\nCreated: {ZIP}  ({ZIP.stat().st_size/1e6:.1f} MB)")
    print("Check the lines above for MISSING / TOO BIG / error entries and paste them to Claude.")


if __name__ == "__main__":
    main()
