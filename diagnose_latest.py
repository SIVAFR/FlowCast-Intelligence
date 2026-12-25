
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
        .sort_values("_ts", ascending=True)
        .groupby("road_id", as_index=False)
        .last()
        .sort_values("road_id")
        .reset_index(drop=True)
    )

    X = latest[model.feature_names_]
    predictions = model.predict(X).reshape(-1)
    probabilities = model.predict_proba(X)

    print("Selected roads:", len(latest))
    print("\nSelected timestamps:")
    print(latest["_ts"].value_counts().to_string())

    print("\nPrediction distribution:")
    print(pd.Series(predictions).value_counts().sort_index().to_string())

    print("\nIndividual road predictions:")
    print(pd.DataFrame({
        "road_id": latest["road_id"].values,
        "prediction": predictions,
        "max_score": probabilities.max(axis=1).round(5),
    }).to_string(index=False))
