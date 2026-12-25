from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "model_ready"

HORIZONS = ["30min", "60min", "90min", "120min"]

EXCLUDED_COLUMNS = {
    "timestamp",
    "target_timestamp",
    "road_name",
    "road_id.1",
    "road_name.1",
    "vehicle_count",
}

def main():
    print("=" * 70)
    print("FLOWCAST - MODEL FEATURE AUDIT")
    print("=" * 70)

    for horizon in HORIZONS:
        print(f"\n{'=' * 60}")
        print(f"HORIZON: {horizon}")
        print("=" * 60)

        folder = DATA_DIR / horizon

        train = pd.read_csv(folder / "train.csv")
        validation = pd.read_csv(folder / "validation.csv")

        features = [
            col for col in train.columns
            if col not in EXCLUDED_COLUMNS
            and not col.startswith("target_")
        ]

        print("Training rows:", len(train))
        print("Validation rows:", len(validation))
        print("Total columns:", len(train.columns))
        print("Selected features:", len(features))

        missing = [
            col for col in features
            if col not in validation.columns
        ]

        print("Missing validation features:", missing)

        print("\nExcluded columns found:")
        for col in sorted(EXCLUDED_COLUMNS):
            if col in train.columns:
                print(" -", col)

        print("\nPotential duplicate numeric features:")

        numeric = train[features].select_dtypes(
            include=[np.number]
        )

        duplicates_found = False

        columns = numeric.columns.tolist()

        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                first = columns[i]
                second = columns[j]

                if numeric[first].equals(numeric[second]):
                    print(f" - {first} == {second}")
                    duplicates_found = True

        if not duplicates_found:
            print(" - No exact numeric duplicates found.")

        print("\nFeature data types:")
        print(train[features].dtypes.value_counts().to_string())

        print("\nTarget columns:")
        for col in train.columns:
            if col.startswith("target_"):
                print(" -", col)

    print("\n" + "=" * 70)
    print("FEATURE AUDIT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()