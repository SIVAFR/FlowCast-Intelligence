
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/flowcast_features.csv"
OUTPUT_DIR = ROOT / "outputs/eda"
FIGURE_DIR = OUTPUT_DIR / "figures"

REPORT_FILE = OUTPUT_DIR / "eda_report.json"

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


def load_data():
    print("\nLOADING FEATURE DATASET")

    df = pd.read_csv(INPUT_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="raise"
    )

    print(f"Records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Road segments: {df['road_id'].nunique()}")

    return df


def analyze_hourly_patterns(df, report):
    print("\n1. HOURLY TRAFFIC PATTERNS")

    hourly = df.groupby("hour").agg(
        average_traffic_volume=("traffic_volume", "mean"),
        average_speed=("avg_speed", "mean"),
        average_occupancy=("occupancy", "mean")
    ).reset_index()

    hourly.to_csv(
        OUTPUT_DIR / "hourly_traffic_summary.csv",
        index=False
    )

    fig, ax1 = plt.subplots()

    ax1.plot(
        hourly["hour"],
        hourly["average_traffic_volume"],
        marker="o",
        label="Average traffic volume"
    )

    ax1.set_xlabel("Hour of day")
    ax1.set_ylabel("Average traffic volume")
    ax1.set_xticks(range(0, 24))
    ax1.set_title("Average Traffic Volume by Hour")

    ax2 = ax1.twinx()

    ax2.plot(
        hourly["hour"],
        hourly["average_speed"],
        marker="s",
        linestyle="--",
        label="Average speed"
    )

    ax2.set_ylabel("Average speed")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "hourly_traffic_patterns.png",
        dpi=200
    )
    plt.close(fig)

    report["hourly_patterns"] = hourly.to_dict(
        orient="records"
    )

    print("Saved hourly traffic graph.")


def analyze_congestion_patterns(df, report):
    print("\n2. CONGESTION PATTERNS")

    congestion_order = [
        "Free-flow",
        "Moderate",
        "Heavy",
        "Severe"
    ]

    congestion_counts = (
        df["congestion_level_derived"]
        .value_counts()
        .reindex(congestion_order, fill_value=0)
    )

    congestion_counts.to_csv(
        OUTPUT_DIR / "congestion_distribution.csv"
    )

    fig, ax = plt.subplots()

    congestion_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Overall Derived Congestion Distribution")
    ax.set_xlabel("Congestion category")
    ax.set_ylabel("Number of records")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "congestion_distribution.png",
        dpi=200
    )
    plt.close(fig)

    hourly_congestion = pd.crosstab(
        df["hour"],
        df["congestion_level_derived"],
        normalize="index"
    ) * 100

    hourly_congestion = hourly_congestion.reindex(
        columns=congestion_order,
        fill_value=0
    )

    hourly_congestion.to_csv(
        OUTPUT_DIR / "hourly_congestion_percentage.csv"
    )

    ax = hourly_congestion.plot(
        kind="area",
        stacked=True,
        figsize=(12, 6)
    )

    ax.set_title("Congestion Composition by Hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Percentage of records")
    ax.set_xticks(range(0, 24))
    ax.legend(title="Congestion level", loc="upper left")

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "hourly_congestion_patterns.png",
        dpi=200
    )
    plt.close()

    report["congestion_distribution"] = {
        str(key): int(value)
        for key, value in congestion_counts.items()
    }

    report["hourly_congestion_percentage"] = (
        hourly_congestion.round(2).to_dict(orient="index")
    )

    print("Saved congestion graphs.")


def analyze_roads(df, report):
    print("\n3. ROAD-WISE ANALYSIS")

    road_summary = df.groupby(
        ["road_id", "road_name"]
    ).agg(
        average_traffic_volume=("traffic_volume", "mean"),
        average_speed=("avg_speed", "mean"),
        average_occupancy=("occupancy", "mean"),
        total_accidents=("accident_count", "sum"),
        severe_congestion_records=(
            "congestion_level_derived",
            lambda x: (x == "Severe").sum()
        )
    ).reset_index()

    road_summary = road_summary.sort_values(
        "average_traffic_volume",
        ascending=False
    )

    road_summary.to_csv(
        OUTPUT_DIR / "road_wise_summary.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    road_summary.sort_values(
        "average_traffic_volume"
    ).plot(
        kind="barh",
        x="road_id",
        y="average_traffic_volume",
        ax=ax,
        legend=False
    )

    ax.set_title("Average Traffic Volume by Road Segment")
    ax.set_xlabel("Average traffic volume")
    ax.set_ylabel("Road segment")

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "road_wise_traffic.png",
        dpi=200
    )
    plt.close()

    report["top_5_traffic_roads"] = (
        road_summary.head(5).to_dict(orient="records")
    )

    report["top_5_accident_roads"] = (
        road_summary.sort_values(
            "total_accidents",
            ascending=False
        ).head(5).to_dict(orient="records")
    )

    print("Saved road-wise graph and summary.")


def analyze_weather(df, report):
    print("\n4. WEATHER AND TRAFFIC ANALYSIS")

    weather_summary = df.groupby(
        "weather_condition"
    ).agg(
        records=("traffic_volume", "size"),
        average_traffic_volume=("traffic_volume", "mean"),
        average_speed=("avg_speed", "mean"),
        average_occupancy=("occupancy", "mean"),
        total_accidents=("accident_count", "sum")
    ).reset_index()

    weather_summary.to_csv(
        OUTPUT_DIR / "weather_traffic_summary.csv",
        index=False
    )

    fig, ax = plt.subplots()

    weather_summary.plot(
        kind="bar",
        x="weather_condition",
        y="average_traffic_volume",
        ax=ax,
        legend=False
    )

    ax.set_title("Average Traffic Volume by Weather Condition")
    ax.set_xlabel("Weather condition")
    ax.set_ylabel("Average traffic volume")
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "weather_vs_traffic.png",
        dpi=200
    )
    plt.close()

    report["weather_summary"] = (
        weather_summary.to_dict(orient="records")
    )

    print("Saved weather analysis graph.")


def analyze_accidents(df, report):
    print("\n5. ACCIDENT ANALYSIS")

    accident_summary = df.groupby("hour").agg(
        total_accidents=("accident_count", "sum"),
        records=("accident_count", "size")
    ).reset_index()

    accident_summary.to_csv(
        OUTPUT_DIR / "hourly_accident_summary.csv",
        index=False
    )

    fig, ax = plt.subplots()

    ax.bar(
        accident_summary["hour"],
        accident_summary["total_accidents"]
    )

    ax.set_title("Total Recorded Accidents by Hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Total accident count")
    ax.set_xticks(range(0, 24))

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "accidents_by_hour.png",
        dpi=200
    )
    plt.close()

    report["accident_summary"] = (
        accident_summary.to_dict(orient="records")
    )

    report["total_accidents"] = int(
        df["accident_count"].sum()
    )

    print(
        f"Total recorded accident count: "
        f"{report['total_accidents']:,}"
    )

    print("Saved accident analysis graph.")


def analyze_congestion_disagreements(df, report):
    print("\n6. CONGESTION LABEL INVESTIGATION")

    original = df["congestion_level"]
    derived = df["congestion_level_derived"]

    comparison = df[
        original.notna() & derived.notna()
    ].copy()

    comparison["labels_match"] = (
        comparison["congestion_level"].astype(str)
        == comparison["congestion_level_derived"].astype(str)
    )

    disagreements = comparison[
        ~comparison["labels_match"]
    ]

    confusion = pd.crosstab(
        comparison["congestion_level"],
        comparison["congestion_level_derived"],
        rownames=["Original label"],
        colnames=["Derived label"]
    )

    confusion.to_csv(
        OUTPUT_DIR / "congestion_label_comparison.csv"
    )

    disagreements.to_csv(
        OUTPUT_DIR / "congestion_disagreements.csv",
        index=False
    )

    report["congestion_comparison"] = {
        "records_compared": int(len(comparison)),
        "matching_records": int(
            comparison["labels_match"].sum()
        ),
        "disagreement_records": int(len(disagreements)),
        "agreement_percentage": round(
            comparison["labels_match"].mean() * 100, 2
        ),
        "confusion_matrix": confusion.to_dict()
    }

    print(f"Records compared: {len(comparison):,}")
    print(f"Matching labels: {comparison['labels_match'].sum():,}")
    print(f"Disagreements: {len(disagreements):,}")
    print(
        "Agreement: "
        f"{comparison['labels_match'].mean() * 100:.2f}%"
    )

    print("\nLabel comparison matrix:")
    print(confusion)


def analyze_correlations(df, report):
    print("\n7. NUMERICAL FEATURE CORRELATIONS")

    numeric_columns = [
        "traffic_volume",
        "vehicle_count",
        "avg_speed",
        "occupancy",
        "travel_time",
        "accident_count",
        "signal_timing",
        "road_capacity",
        "temperature",
        "rainfall",
        "visibility",
        "volume_capacity_ratio"
    ]

    correlation = df[numeric_columns].corr()

    correlation.to_csv(
        OUTPUT_DIR / "feature_correlations.csv"
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(numeric_columns)))
    ax.set_yticks(range(len(numeric_columns)))

    ax.set_xticklabels(
        numeric_columns,
        rotation=45,
        ha="right",
        fontsize=8
    )

    ax.set_yticklabels(
        numeric_columns,
        fontsize=8
    )

    ax.set_title("Numerical Feature Correlation Matrix")

    fig.colorbar(image, ax=ax, label="Correlation")

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "correlation_matrix.png",
        dpi=200
    )
    plt.close()

    report["correlation_matrix"] = (
        correlation.round(3).to_dict()
    )

    print("Saved correlation matrix.")


def save_report(report):
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print(f"\nEDA report saved: {REPORT_FILE}")


def main():
    print("=" * 60)
    print("FLOWCAST - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    report = {
        "dataset_rows": int(len(df)),
        "dataset_columns": int(len(df.columns)),
        "road_segments": int(df["road_id"].nunique())
    }

    analyze_hourly_patterns(df, report)
    analyze_congestion_patterns(df, report)
    analyze_roads(df, report)
    analyze_weather(df, report)
    analyze_accidents(df, report)
    analyze_congestion_disagreements(df, report)
    analyze_correlations(df, report)

    save_report(report)

    print("\n" + "=" * 60)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Graphs saved in: {FIGURE_DIR}")
    print(f"Reports saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
