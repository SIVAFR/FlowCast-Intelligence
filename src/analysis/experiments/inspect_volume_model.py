
from pathlib import Path
import joblib

MODEL_PATH = Path(
    r"outputs/advanced_models/models/best_traffic_volume_30min.joblib"
)

def inspect_object(obj, name="model", depth=0):
    indent = "  " * depth

    print(f"\n{indent}{name}")
    print(f"{indent}Type: {type(obj).__module__}.{type(obj).__name__}")

    if hasattr(obj, "n_features_in_"):
        print(f"{indent}Input features: {obj.n_features_in_}")

    if hasattr(obj, "feature_names_in_"):
        print(f"{indent}Feature names:")
        print(list(obj.feature_names_in_))

    if hasattr(obj, "get_params"):
        params = obj.get_params(deep=False)
        print(f"{indent}Parameters:")
        for key, value in params.items():
            print(f"{indent}  {key}: {value}")

    if hasattr(obj, "steps"):
        print(f"{indent}Pipeline steps:")
        for step_name, step_obj in obj.steps:
            inspect_object(step_obj, step_name, depth + 1)

    elif hasattr(obj, "named_steps"):
        for step_name, step_obj in obj.named_steps.items():
            inspect_object(step_obj, step_name, depth + 1)

    elif isinstance(obj, dict):
        for key, value in obj.items():
            inspect_object(value, str(key), depth + 1)

    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            inspect_object(value, f"item_{index}", depth + 1)


if __name__ == "__main__":
    print("Loading existing model...")
    model = joblib.load(MODEL_PATH)
    inspect_object(model)
    print("\nInspection complete. No model files were modified.")
