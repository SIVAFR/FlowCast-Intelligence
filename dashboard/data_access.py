"""
FlowCast - Traffic Intelligence
Strict Data Access, Validation, Model Loading, and Report Discovery Module.

PRD Compliance Rules:
- Reads ONLY actual project datasets, saved models, and evaluation reports.
- NEVER generates mock records, synthetic traffic data, or hardcoded fallback metrics.
- Raises / returns explicit missing-file diagnostics whenever an artifact is absent.
- Preserves original data and frozen model files untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _THIS_DIR.parent if _THIS_DIR.name.lower() == "dashboard" else _THIS_DIR

REQUIRED_FEATURE_COLUMNS = [
    "road_id",
    "traffic_volume",
    "avg_speed",
    "timestamp",
]

CONGESTION_CLASSES = ["Free-flow", "Moderate", "Heavy", "Severe"]

CONGESTION_COLORS = {
    "Free-flow": "#00C896",
    "Moderate": "#F5C542",
    "Heavy": "#FF8A32",
    "Severe": "#F04452",
    "Unknown": "#8B949E",
}

HORIZON_OPTIONS = [30, 60, 90, 120]


def resolve_project_path(relative_path: str) -> Path:
    """Resolves a project-relative path from either dashboard/ or project root."""
    candidate_root = PROJECT_ROOT / relative_path
    if candidate_root.exists():
        return candidate_root
    return _THIS_DIR / relative_path


def locate_feature_dataset() -> Tuple[Optional[Path], List[str]]:
    """
    Locates the actual processed FlowCast feature dataset without creating mock data.
    Returns (resolved_path, list_of_checked_paths).
    """
    rel_candidates = [
        "data/processed/flowcast_features.csv",
        "data/interim/traffic_validated.csv",
        "data/interim/flowcast_master_dataset.csv",
    ]
    checked: List[str] = []
    for rel in rel_candidates:
        for base in (PROJECT_ROOT, _THIS_DIR):
            p = base / rel
            checked.append(str(p))
            if p.exists() and p.is_file():
                return p, checked
    return None, checked


def load_actual_dataset(uploaded_file: Any = None) -> Tuple[Optional[pd.DataFrame], Optional[str], Dict[str, Any]]:
    """
    Loads the real processed FlowCast dataset (or validated user upload).
    Never synthesizes data. Returns (df, error_message, metadata).
    """
    meta: Dict[str, Any] = {"source": None, "checked_paths": []}

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, low_memory=False)
            meta["source"] = getattr(uploaded_file, "name", "uploaded_csv")
        except Exception as exc:
            return None, f"Failed to read uploaded CSV: {exc}", meta
    else:
        path, checked = locate_feature_dataset()
        meta["checked_paths"] = checked
        if path is None:
            checked_str = "\n- ".join(checked)
            return (
                None,
                "Processed FlowCast dataset not found on disk. Expected one of:\n- "
                + checked_str
                + "\n\nPlace the Streamlit dashboard files inside the FlowCast project folder (e.g. dashboard/) or upload a validated CSV via 'Data, Training & Reports'.",
                meta,
            )
        try:
            df = pd.read_csv(path, low_memory=False)
            meta["source"] = str(path)
        except Exception as exc:
            return None, f"Failed to read dataset '{path}': {exc}", meta

    df = df.loc[:, ~df.columns.duplicated()].copy()

    if "timestamp" not in df.columns and {"date", "time"} <= set(df.columns):
        df["timestamp"] = df["date"].astype(str) + " " + df["time"].astype(str)

    validation = validate_schema(df)
    if not validation["valid"]:
        return (
            None,
            f"Dataset schema validation failed for '{meta['source']}'. Missing required columns: "
            + ", ".join(validation["missing_columns"]),
            meta,
        )

    df = prepare_data(df)
    return df, None, meta


def validate_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Validates presence of required columns in the dataset."""
    missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    return {"valid": len(missing) == 0, "missing_columns": missing}


def validate_and_quarantine_upload(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Audits an uploaded CSV against FlowCast data-quality rules without silently
    discarding invalid records:
      - Missing required columns
      - Invalid timestamps
      - Duplicate (road_id, timestamp) keys
      - Negative traffic_volume, invalid avg_speed (<=0 or >120), invalid occupancy (<0 or >100)
    """
    df = raw_df.loc[:, ~raw_df.columns.duplicated()].copy()
    if "timestamp" not in df.columns and {"date", "time"} <= set(df.columns):
        df["timestamp"] = df["date"].astype(str) + " " + df["time"].astype(str)

    schema = validate_schema(df)
    if not schema["valid"]:
        return {
            "passed": False,
            "error": f"Missing required columns: {', '.join(schema['missing_columns'])}",
            "quarantined_df": pd.DataFrame(),
            "clean_df": pd.DataFrame(),
            "summary": {},
        }

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    vol = pd.to_numeric(df["traffic_volume"], errors="coerce")
    spd = pd.to_numeric(df["avg_speed"], errors="coerce")
    occ = (
        pd.to_numeric(df["occupancy"], errors="coerce")
        if "occupancy" in df.columns
        else pd.Series(0.0, index=df.index)
    )

    reasons = pd.Series("", index=df.index, dtype=object)

    def _flag(mask: pd.Series, label: str) -> None:
        nonlocal reasons
        reasons = np.where(
            mask,
            np.where(reasons == "", label, reasons + "; " + label),
            reasons,
        )

    _flag(ts.isna(), "invalid_timestamp")
    _flag(vol.isna() | (vol < 0), "invalid_traffic_volume")
    _flag(spd.isna() | (spd <= 0) | (spd > 120), "invalid_avg_speed")
    if "occupancy" in df.columns:
        _flag(occ.notna() & ((occ < 0) | (occ > 100)), "invalid_occupancy")

    dup_mask = pd.DataFrame({"road_id": df["road_id"], "ts": ts}).duplicated(keep="first")
    _flag(dup_mask, "duplicate_road_timestamp")

    quarantine_mask = pd.Series(reasons, index=df.index) != ""
    quarantined_df = df.loc[quarantine_mask].copy()
    quarantined_df["quarantine_reason"] = pd.Series(reasons, index=df.index)[quarantine_mask]

    clean_df = prepare_data(df.loc[~quarantine_mask].copy())

    summary = {
        "total_rows": int(len(df)),
        "valid_rows": int((~quarantine_mask).sum()),
        "quarantined_rows": int(quarantine_mask.sum()),
        "duplicate_rows": int(dup_mask.sum()),
        "invalid_timestamp_rows": int(ts.isna().sum()),
        "invalid_volume_rows": int((vol.isna() | (vol < 0)).sum()),
        "invalid_speed_rows": int((spd.isna() | (spd <= 0) | (spd > 120)).sum()),
    }

    return {
        "passed": len(clean_df) > 0,
        "error": None if len(clean_df) > 0 else "All rows failed validation checks.",
        "quarantined_df": quarantined_df,
        "clean_df": clean_df,
        "summary": summary,
    }


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes numeric dtypes, timestamps, and congestion labels strictly from source columns."""
    out = df.loc[:, ~df.columns.duplicated()].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")

    numeric_cols = [
        "traffic_volume",
        "avg_speed",
        "travel_time",
        "occupancy",
        "road_capacity",
        "volume_capacity_ratio",
        "latitude",
        "longitude",
        "visibility",
        "rainfall",
        "precipitation",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "congestion_display" not in out.columns:
        if "congestion_level_derived" in out.columns:
            out["congestion_display"] = out["congestion_level_derived"]
        elif "congestion_level" in out.columns:
            out["congestion_display"] = out["congestion_level"]
        elif {"traffic_volume", "road_capacity"} <= set(out.columns):
            cap_half = out["road_capacity"] / 2.0
            vc = out["traffic_volume"] / cap_half.replace(0, np.nan)
            out["congestion_display"] = np.select(
                [vc < 0.50, vc < 0.80, vc < 1.00, vc >= 1.00],
                ["Free-flow", "Moderate", "Heavy", "Severe"],
                default="Unknown",
            )
        else:
            out["congestion_display"] = "Unknown"

    out["congestion_category"] = out["congestion_display"].apply(get_congestion_category)

    if "road_name" not in out.columns:
        out["road_name"] = out["road_id"].astype(str)

    return out


def get_congestion_category(val: Any) -> str:
    """Maps raw congestion label to one of the 4 PRD categories or Unknown."""
    if pd.isna(val):
        return "Unknown"
    text = str(val).strip()
    mapping = {
        "free-flow": "Free-flow",
        "free flow": "Free-flow",
        "low": "Free-flow",
        "moderate": "Moderate",
        "heavy": "Heavy",
        "severe": "Severe",
    }
    return mapping.get(text.lower(), "Unknown")


def get_congestion_color(category: str) -> str:
    """Returns consistent FlowCast severity colors."""
    return CONGESTION_COLORS.get(category, CONGESTION_COLORS["Unknown"])


def get_latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Returns the latest valid timestamped observation per unique road_id."""
    if df.empty:
        return df.copy()
    valid = df.dropna(subset=["timestamp"]).sort_values("timestamp", ascending=True)
    if valid.empty:
        return valid
    return (
        valid.groupby("road_id", as_index=False)
        .last()
        .sort_values("road_id")
        .reset_index(drop=True)
    )



def find_model_artifact(filename: str) -> Tuple[Optional[Path], List[str]]:
    """Finds a saved model artifact (.joblib or .cbm) without creating placeholders."""
    rel_dirs = [
        "outputs/advanced_models/models",
        "outputs/advanced_models_extended/models",
        "outputs/accident_risk_final",
        "outputs/congestion_corridor_final_test_01",
        "outputs/gru_extended_search_01",
        "models",
    ]

    checked: List[str] = []
    for rel_dir in rel_dirs:
        for base in (PROJECT_ROOT, _THIS_DIR):
            p = base / rel_dir / filename
            checked.append(str(p))
            if p.exists() and p.is_file():
                return p, checked

    return None, checked



def list_saved_models() -> List[Dict[str, str]]:
    """Discovers actual saved model files on disk under outputs/."""
    discovered: List[Dict[str, str]] = []
    search_roots = [
        ("Regression (Advanced)", "outputs/advanced_models/models", "*.joblib"),
        ("Accident Risk (XGBoost)", "outputs/accident_risk_final", "*.joblib"),
        ("Congestion (Corridor CatBoost)", "outputs/congestion_corridor_final_test_01", "*.cbm"),
        ("Congestion (Joblib)", "outputs/congestion_corridor_final_test_01", "*.joblib"),
    ]
    for family, rel_dir, pattern in search_roots:
        d = resolve_project_path(rel_dir)
        if d.exists() and d.is_dir():
            for p in sorted(d.glob(pattern)):
                discovered.append({"family": family, "filename": p.name, "path": str(p)})
    return discovered


def unwrap_model_artifact(raw_obj: Any) -> Tuple[Any, Optional[List[str]]]:
    """
    Extracts estimator/pipeline and expected input columns from saved joblib artifacts
    (matching FlowCast artifact conventions in eval_input_imputation_effect.py and package_models.py).
    """
    features: Optional[List[str]] = None
    obj = raw_obj
    if isinstance(obj, dict):
        raw_feats = (
            obj.get("features")
            or obj.get("feature_names")
            or obj.get("feature_columns")
            or obj.get("columns")
        )
        if raw_feats is not None:
            features = [str(c) for c in raw_feats]
        for key in ("pipeline", "model", "estimator", "regressor", "clf"):
            if key in obj:
                obj = obj[key]
                break

    if features is None:
        if hasattr(obj, "feature_names_in_"):
            features = [str(c) for c in obj.feature_names_in_]
        elif hasattr(obj, "steps"):
            for _, step in obj.steps:
                if hasattr(step, "feature_names_in_"):
                    features = [str(c) for c in step.feature_names_in_]
                    break

    return obj, features


def extract_real_feature_importance(model_path: Path, top_n: int = 25) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Extracts real feature importances from a saved tree-based model (.joblib or .cbm).
    Properly transforms preprocessor output names via ColumnTransformer.get_feature_names_out()
    so sklearn Pipelines never throw 'ValueError: All arrays must be of the same length'.
    Never fabricates importance scores.
    """
    if not model_path.exists():
        return None, f"Saved model file not found: {model_path}"

    suffix = model_path.suffix.lower()
    if suffix == ".cbm":
        try:
            from catboost import CatBoostClassifier  # type: ignore

            model = CatBoostClassifier()
            model.load_model(str(model_path))
            names = [str(x) for x in model.feature_names_]
            vals = np.asarray(model.get_feature_importance(), dtype=float).reshape(-1)
            if len(names) != len(vals):
                return None, f"Feature name count ({len(names)}) does not match importance count ({len(vals)})."
            out = pd.DataFrame({"Feature": names, "Importance": vals})
            out = out.sort_values("Importance", ascending=False).head(top_n)
            return out.sort_values("Importance", ascending=True).reset_index(drop=True), None
        except Exception as exc:
            return None, f"Failed to load CatBoost model '{model_path.name}': {exc}"

    try:
        import joblib  # type: ignore

        raw_obj = joblib.load(model_path)
        pipeline_or_est, input_features = unwrap_model_artifact(raw_obj)
        estimator = pipeline_or_est
        transformed_names: Optional[List[str]] = None

        if hasattr(pipeline_or_est, "named_steps"):
            steps = list(pipeline_or_est.named_steps.items())
            estimator = steps[-1][1]
            for _, step in steps[:-1]:
                if hasattr(step, "get_feature_names_out"):
                    try:
                        transformed_names = [str(x) for x in step.get_feature_names_out()]
                    except Exception:
                        transformed_names = None

        importances: Optional[np.ndarray] = None
        if hasattr(estimator, "feature_importances_"):
            importances = np.asarray(estimator.feature_importances_, dtype=float).reshape(-1)
        elif hasattr(estimator, "get_feature_importance"):
            importances = np.asarray(estimator.get_feature_importance(), dtype=float).reshape(-1)

        if importances is None or len(importances) == 0:
            return None, f"Model '{model_path.name}' does not expose tree-based feature importances."

        n_imp = len(importances)
        candidates: List[Optional[List[str]]] = [
            transformed_names,
            list(getattr(estimator, "feature_names_", [])) or None,
            list(getattr(estimator, "feature_name_", [])) or None,
            list(getattr(estimator, "feature_names_in_", [])) or None,
            input_features,
        ]

        if hasattr(estimator, "get_booster"):
            try:
                b_feats = estimator.get_booster().feature_names
                if b_feats:
                    candidates.insert(1, [str(x) for x in b_feats])
            except Exception:
                pass

        matched: Optional[List[str]] = None
        for cand in candidates:
            if cand is not None and len(cand) == n_imp:
                matched = [str(x) for x in cand]
                break

        if matched is None:
            cand_lengths = [len(c) for c in candidates if c is not None]
            return (
                None,
                f"Cannot safely map feature names for '{model_path.name}': estimator exposes {n_imp} importances, "
                f"available feature lists have lengths {cand_lengths}. Inspect the fitted ColumnTransformer in '{model_path.name}'.",
            )

        out = pd.DataFrame({"Feature": matched, "Importance": importances})
        out = out.sort_values("Importance", ascending=False).head(top_n)
        return out.sort_values("Importance", ascending=True).reset_index(drop=True), None
    except Exception as exc:
        return None, f"Failed to extract feature importance from '{model_path.name}': {exc}"


def discover_evaluation_reports() -> Dict[str, Any]:
    """
    Scans outputs/, data/quarantine/, and model_cards/ for real saved JSON, CSV, and
    Markdown evaluation files on disk. Never returns fabricated metrics.
    """
    report_dirs = [
        "outputs/advanced_models",
        "outputs/gru_extended_search_01",
        "outputs/congestion_corridor_final_test_01",
        "outputs/congestion_corridor_features_experiment_01",
        "outputs/congestion_corridor_features_experiment_02",
        "outputs/accident_risk_final",
        "outputs/accident_risk_final_test_evaluation_01",
        "outputs/audit_feature_engineering",
        "data/quarantine",
    ]

    found_json: List[Dict[str, Any]] = []
    found_csv: List[Dict[str, Any]] = []
    checked_dirs: List[str] = []

    for rel in report_dirs:
        d = resolve_project_path(rel)
        checked_dirs.append(str(d))
        if not d.exists() or not d.is_dir():
            continue
        for jp in sorted(d.glob("*.json")):
            try:
                content = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
                found_json.append({"folder": rel, "filename": jp.name, "path": str(jp), "data": content})
            except Exception as exc:
                found_json.append({"folder": rel, "filename": jp.name, "path": str(jp), "error": str(exc)})
        for cp in sorted(d.glob("*.csv")):
            try:
                cdf = pd.read_csv(cp, nrows=200)
                found_csv.append({"folder": rel, "filename": cp.name, "path": str(cp), "df": cdf})
            except Exception as exc:
                found_csv.append({"folder": rel, "filename": cp.name, "path": str(cp), "error": str(exc)})

    cards_dir = resolve_project_path("model_cards")
    model_cards: List[Dict[str, str]] = []
    if cards_dir.exists() and cards_dir.is_dir():
        for md_path in sorted(cards_dir.glob("*.md")):
            model_cards.append(
                {
                    "filename": md_path.name,
                    "path": str(md_path),
                    "text": md_path.read_text(encoding="utf-8", errors="replace"),
                }
            )

    return {
        "json_reports": found_json,
        "csv_reports": found_csv,
        "model_cards": model_cards,
        "checked_dirs": checked_dirs,
    }