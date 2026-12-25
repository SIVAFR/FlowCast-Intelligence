
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier

root = Path(".")

for horizon in (30, 60, 90, 120):
    print(f"\n{'=' * 55}\nHORIZON: {horizon} MINUTES")

    model_path = (
        root / "outputs" / "catboost_final_attempt" / "models"
        / f"{horizon}min" / "selected_best_model.cbm"
    )
    data_path = (
        root / "data" / "model_ready"
        / f"{horizon}min" / "test.csv"
    )

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    df = pd.read_csv(data_path, low_memory=False)
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], errors="coerce")

    latest = (
        df.dropna(subset=["_ts"])
        .sort_values("_ts")
        .groupby("road_id", as_index=False)
        .last()
    )

    features = model.feature_names_

    print("\nFeature comparison: full test vs latest rows")
    comparison = pd.DataFrame({
        "test_mean": df[features].select_dtypes(include="number").mean(),
        "latest_mean": latest[features].select_dtypes(include="number").mean(),
    })
    comparison["difference"] = (
        comparison["latest_mean"] - comparison["test_mean"]
    )
    print(comparison.round(3).to_string())

    print("\nLatest input sample:")
    print(latest[features].head(3).to_string(index=False))
