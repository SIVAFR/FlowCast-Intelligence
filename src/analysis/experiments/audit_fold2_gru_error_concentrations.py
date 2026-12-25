
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/model_ready/30min/train.csv"

PREDICTION_FILE = (
    ROOT
    / "outputs/congestion_gru_classifier_oof_recovery_01/"
    / "aligned_hybrid_gru_predictions.csv"
)

# Fresh output folder. Existing experiment folders remain untouched.
OUTPUT_DIR = ROOT / "outputs/fold2_gru_error_concentration_audit_02"

FOLD = 2
MIN_GROUP_ROWS = 100

CLASS_NAMES = {
    0: "Free-flow",
    1: "Moderate",
    2: "Heavy",
    3: "Severe",
}

VOLUME_BINS = [-np.inf, 150, 300, 500, 800, 1200, np.inf]
VOLUME_LABELS = [
    "<=150", "151-300", "301-500",
    "501-800", "801-1200", ">1200"
]

SPEED_BINS = [-np.inf, 20, 30, 40, 50, 60, np.inf]
SPEED_LABELS = [
    "<=20", "21-30", "31-40",
    "41-50", "51-60", ">60"
]


def load_and_align():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(PREDICTION_FILE)

    train = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["timestamp", "target_timestamp"],
    )

    predictions = pd.read_csv(
        PREDICTION_FILE,
        parse_dates=["timestamp", "target_timestamp"],
    )

    required_prediction_columns = [
        "source_row_index",
        "timestamp",
        "target_timestamp",
        "road_id",
        "hour",
        "fold",
        "actual",
        "hybrid_prediction",
        "gru_prediction",
        "hybrid_p0",
        "hybrid_p1",
        "hybrid_p2",
        "hybrid_p3",
        "gru_p0",
        "gru_p1",
        "gru_p2",
        "gru_p3",
    ]

    missing = [
        col for col in required_prediction_columns
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    predictions = predictions[
        predictions["fold"] == FOLD
    ].copy()

    if predictions.empty:
        raise ValueError("No Fold 2 predictions found.")

    positions = predictions[
        "source_row_index"
    ].to_numpy(dtype=int)

    if positions.min() < 0 or positions.max() >= len(train):
        raise ValueError(
            "Prediction source_row_index is outside training data."
        )

    context_columns = [
        "road_id",
        "timestamp",
        "weather_condition",
        "traffic_volume",
        "avg_speed",
        "occupancy",
        "temperature",
        "rainfall",
        "visibility",
        "road_capacity",
        "volume_capacity_ratio",
        "event_flag",
        "roadwork_flag",
        "public_holiday",
    ]

    missing_context = [
        col for col in context_columns
        if col not in train.columns
    ]

    if missing_context:
        raise ValueError(
            f"Missing training context columns: {missing_context}"
        )

    context = train.iloc[positions][
        context_columns
    ].reset_index(drop=True)

    predictions = predictions.reset_index(drop=True)

    # Strict row alignment checks.
    if not np.array_equal(
        context["timestamp"].to_numpy(),
        predictions["timestamp"].to_numpy(),
    ):
        raise RuntimeError(
            "Timestamp mismatch between predictions and training rows."
        )

    if not np.array_equal(
        context["road_id"].astype(str).to_numpy(),
        predictions["road_id"].astype(str).to_numpy(),
    ):
        raise RuntimeError(
            "Road ID mismatch between predictions and training rows."
        )

    original_target_timestamps = train.iloc[
        positions
    ]["target_timestamp"].reset_index(drop=True)

    if not np.array_equal(
        original_target_timestamps.to_numpy(),
        predictions["target_timestamp"].to_numpy(),
    ):
        raise RuntimeError(
            "Target timestamp mismatch."
        )

    data = predictions.copy()

    for col in context.columns:
        if col not in data.columns:
            data[col] = context[col].to_numpy()

    data["actual"] = data["actual"].astype(int)
    data["hybrid_prediction"] = data[
        "hybrid_prediction"
    ].astype(int)

    data["gru_prediction"] = data[
        "gru_prediction"
    ].astype(int)

    # Reconstruct the 80:20 probability blend.
    for class_index in range(4):
        data[f"blend_p{class_index}"] = (
            0.80 * data[f"hybrid_p{class_index}"]
            + 0.20 * data[f"gru_p{class_index}"]
        )

    blend_columns = [
        f"blend_p{i}" for i in range(4)
    ]

    data["blend_prediction"] = (
        data[blend_columns].to_numpy().argmax(axis=1)
    )

    data["volume_band"] = pd.cut(
        data["traffic_volume"],
        bins=VOLUME_BINS,
        labels=VOLUME_LABELS,
    ).astype("object")

    data["speed_band"] = pd.cut(
        data["avg_speed"],
        bins=SPEED_BINS,
        labels=SPEED_LABELS,
    ).astype("object")

    data["hour"] = data["hour"].astype(int)
    data["actual_name"] = data["actual"].map(CLASS_NAMES)

    return data


def calculate_metrics(group, model_name, prediction_column):
    actual = group["actual"].to_numpy(dtype=int)
    predicted = group[prediction_column].to_numpy(dtype=int)

    errors = predicted != actual
    upward_errors = errors & (predicted > actual)
    downward_errors = errors & (predicted < actual)

    return {
        "model": model_name,
        "rows": len(group),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(
            actual,
            predicted,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0,
        ),
        "error_count": int(errors.sum()),
        "error_rate": float(errors.mean()),
        "upward_error_count": int(upward_errors.sum()),
        "upward_error_rate_all_rows": float(
            upward_errors.mean()
        ),
        "downward_error_count": int(downward_errors.sum()),
        "downward_error_rate_all_rows": float(
            downward_errors.mean()
        ),
        "upward_share_of_errors": (
            float(upward_errors.sum() / errors.sum())
            if errors.sum() else 0.0
        ),
    }


def build_context_metrics(data):
    dimensions = [
        "road_id",
        "hour",
        "weather_condition",
        "volume_band",
        "speed_band",
    ]

    models = {
        "hybrid": "hybrid_prediction",
        "gru": "gru_prediction",
        "hybrid_gru_20pct": "blend_prediction",
    }

    rows = []

    for dimension in dimensions:
        for value, group in data.groupby(
            dimension,
            dropna=False,
            observed=True,
        ):
            if len(group) < MIN_GROUP_ROWS:
                continue

            for model_name, prediction_column in models.items():
                result = calculate_metrics(
                    group,
                    model_name,
                    prediction_column,
                )

                result["dimension"] = dimension
                result["segment"] = str(value)

                rows.append(result)

    return pd.DataFrame(rows)


def build_class_metrics(data):
    dimensions = [
        "road_id",
        "hour",
        "weather_condition",
        "volume_band",
        "speed_band",
    ]

    models = {
        "hybrid": "hybrid_prediction",
        "gru": "gru_prediction",
        "hybrid_gru_20pct": "blend_prediction",
    }

    rows = []

    for dimension in dimensions:
        for value, group in data.groupby(
            dimension,
            dropna=False,
            observed=True,
        ):
            if len(group) < MIN_GROUP_ROWS:
                continue

            for actual_class in range(4):
                class_group = group[
                    group["actual"] == actual_class
                ]

                if class_group.empty:
                    continue

                for model_name, prediction_column in models.items():
                    actual = class_group["actual"].to_numpy()
                    predicted = class_group[
                        prediction_column
                    ].to_numpy(dtype=int)

                    rows.append({
                        "dimension": dimension,
                        "segment": str(value),
                        "model": model_name,
                        "actual_class": actual_class,
                        "actual_class_name": CLASS_NAMES[actual_class],
                        "support": len(class_group),
                        "correct": int(
                            (actual == predicted).sum()
                        ),
                        "recall": float(
                            (actual == predicted).mean()
                        ),
                        "predicted_higher": int(
                            (predicted > actual).sum()
                        ),
                        "predicted_lower": int(
                            (predicted < actual).sum()
                        ),
                    })

    return pd.DataFrame(rows)


def build_error_transitions(data):
    models = {
        "hybrid": "hybrid_prediction",
        "gru": "gru_prediction",
        "hybrid_gru_20pct": "blend_prediction",
    }

    dimensions = [
        "road_id",
        "hour",
        "weather_condition",
        "volume_band",
        "speed_band",
    ]

    rows = []

    for dimension in dimensions:
        for value, group in data.groupby(
            dimension,
            dropna=False,
            observed=True,
        ):
            if len(group) < MIN_GROUP_ROWS:
                continue

            for model_name, prediction_column in models.items():
                errors = group[
                    group[prediction_column] != group["actual"]
                ]

                transitions = (
                    errors.groupby(
                        ["actual", prediction_column],
                        dropna=False,
                    )
                    .size()
                    .reset_index(name="count")
                )

                for _, row in transitions.iterrows():
                    actual_class = int(row["actual"])
                    predicted_class = int(row[prediction_column])

                    rows.append({
                        "dimension": dimension,
                        "segment": str(value),
                        "model": model_name,
                        "actual_class": actual_class,
                        "actual_class_name": CLASS_NAMES[actual_class],
                        "predicted_class": predicted_class,
                        "predicted_class_name": CLASS_NAMES[predicted_class],
                        "count": int(row["count"]),
                    })

    return pd.DataFrame(rows)


def main():
    # Create output only after checking input files and folder safety.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    data = load_and_align()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    print("=" * 72)
    print("FOLD 2 - GRU ERROR CONCENTRATION AUDIT")
    print("=" * 72)

    overall_rows = []

    models = {
        "hybrid": "hybrid_prediction",
        "gru": "gru_prediction",
        "hybrid_gru_20pct": "blend_prediction",
    }

    for model_name, prediction_column in models.items():
        result = calculate_metrics(
            data,
            model_name,
            prediction_column,
        )
        overall_rows.append(result)

    overall = pd.DataFrame(overall_rows)

    overall.to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False,
    )

    context_metrics = build_context_metrics(data)

    context_metrics.to_csv(
        OUTPUT_DIR / "context_metrics.csv",
        index=False,
    )

    class_metrics = build_class_metrics(data)

    class_metrics.to_csv(
        OUTPUT_DIR / "context_class_metrics.csv",
        index=False,
    )

    transitions = build_error_transitions(data)

    transitions.to_csv(
        OUTPUT_DIR / "error_transitions.csv",
        index=False,
    )

    comparison = context_metrics.pivot_table(
        index=["dimension", "segment", "rows"],
        columns="model",
        values=[
            "macro_f1",
            "error_rate",
            "upward_error_rate_all_rows",
        ],
    )

    comparison.columns = [
        f"{metric}_{model}"
        for metric, model in comparison.columns
    ]

    comparison = comparison.reset_index()

    comparison["gru_macro_f1_delta"] = (
        comparison["macro_f1_gru"]
        - comparison["macro_f1_hybrid"]
    )

    comparison["blend_macro_f1_delta"] = (
        comparison["macro_f1_hybrid_gru_20pct"]
        - comparison["macro_f1_hybrid"]
    )

    comparison["gru_error_rate_delta"] = (
        comparison["error_rate_gru"]
        - comparison["error_rate_hybrid"]
    )

    comparison["blend_error_rate_delta"] = (
        comparison["error_rate_hybrid_gru_20pct"]
        - comparison["error_rate_hybrid"]
    )

    comparison.to_csv(
        OUTPUT_DIR / "segment_model_comparison.csv",
        index=False,
    )

    worst = comparison.sort_values(
        "gru_macro_f1_delta"
    ).head(30)

    best = comparison.sort_values(
        "gru_macro_f1_delta",
        ascending=False,
    ).head(30)

    worst.to_csv(
        OUTPUT_DIR / "worst_gru_segments.csv",
        index=False,
    )

    best.to_csv(
        OUTPUT_DIR / "best_gru_segments.csv",
        index=False,
    )

    summary = {
        "experiment": "fold2_gru_error_concentration",
        "fold": FOLD,
        "rows": len(data),
        "training_data_only": True,
        "validation_accessed": False,
        "test_accessed": False,
        "models_trained": False,
        "models_modified": False,
        "blend_reconstructed": "80% hybrid + 20% GRU",
        "minimum_segment_rows": MIN_GROUP_ROWS,
        "dimensions": [
            "road_id",
            "hour",
            "weather_condition",
            "volume_band",
            "speed_band",
        ],
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nOVERALL MODEL COMPARISON")
    print(overall.to_string(index=False))

    print("\nWORST GRU SEGMENTS")
    print(worst.to_string(index=False))

    print("\nBEST GRU SEGMENTS")
    print(best.to_string(index=False))

    print("\nOutput:", OUTPUT_DIR)
    print("Validation accessed: NO")
    print("Test accessed: NO")
    print("Models trained: NO")
    print("Models modified: NO")


if __name__ == "__main__":
    main()
