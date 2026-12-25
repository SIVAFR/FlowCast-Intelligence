
from pathlib import Path
import json
import joblib
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[2]

CAT_PATH = ROOT / "outputs/catboost_final_attempt/models/30min/selected_best_model.cbm"
ORD_DIR = ROOT / "outputs/ordinal_congestion_v2/models"
DATA_PATH = ROOT / "data/model_ready/30min/train.csv"

def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)

print("=" * 70)
print("FLOWCAST HYBRID V2 - ARTIFACT INSPECTION")
print("READ ONLY | TRAINING DATA ONLY")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print("\nTRAINING DATA")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Target columns:", [c for c in df.columns if c.startswith("target_")])

print("\nCATBOOST MODEL")
cat = CatBoostClassifier()
cat.load_model(str(CAT_PATH))

print("Features:", cat.feature_names_)
print("Categorical indices:", cat.get_cat_feature_indices())
print("Classes:", clean(cat.classes_))
print("Parameters:")
print(json.dumps(clean(cat.get_all_params()), indent=2))

print("\nORDINAL PREPROCESSOR")
preprocessor_path = ORD_DIR / "ordinal_preprocessor.joblib"
preprocessor = joblib.load(preprocessor_path)

print("Input features:", clean(getattr(preprocessor, "feature_names_in_", [])))
print("Transformers:")
for name, transformer, columns in preprocessor.transformers:
    print(name, "=>", clean(columns))

print("\nORDINAL XGBOOST MODELS")
for threshold in (1, 2, 3):
    path = ORD_DIR / f"ordinal_model_ge_{threshold}.joblib"
    model = joblib.load(path)

    print(f"\nThreshold >= {threshold}")
    print("Type:", type(model).__name__)
    print("Classes:", clean(getattr(model, "classes_", [])))

    if hasattr(model, "get_params"):
        print("Parameters:")
        print(json.dumps(clean(model.get_params()), indent=2))

print("\nORIGINAL ENSEMBLE SCRIPT")
script = ROOT / "src/analysis/congestion_probability_ensemble.py"
print("Path:", script)
print("Exists:", script.exists())

if script.exists():
    print(script.read_text(encoding="utf-8"))

print("\nINSPECTION COMPLETE")
print("No models trained or modified.")
print("No validation or test data accessed.")
