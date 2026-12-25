import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "model_ready"

HORIZONS = {
    "30min": 30,
    "60min": 60,
    "90min": 90,
    "120min": 120,
}

TRAIN_END = pd.Timestamp("2025-04-16 16:00:00")
VALIDATION_END = pd.Timestamp("2025-05-09 07:30:00")

def validate():

    print("=" * 60)
    print("FLOWCAST - MODEL DATA VALIDATION")
    print("=" * 60)

    overall_pass = True

    for horizon, minutes in HORIZONS.items():

        print(f"\nVALIDATING {horizon.upper()}")

        for split in ["train", "validation", "test"]:

            file_path = DATA_DIR / horizon / f"{split}.csv"

            if not file_path.exists():
                print(f"{split}: FAIL - File missing")
                overall_pass = False
                continue

            df = pd.read_csv(file_path)

            input_time = pd.to_datetime(df["timestamp"])
            target_time = pd.to_datetime(df["target_timestamp"])

            # Check exact future timestamp difference.
            time_difference = (
                target_time - input_time
            ).dt.total_seconds() / 60

            exact_horizon = (time_difference == minutes).all()

            # Check target values are present.
            target_columns = [
                column for column in df.columns
                if column.startswith("target_")
            ]

            targets_complete = (
                not df[target_columns].isna().any().any()
            )

            # Check split boundaries.
            if split == "train":
                boundary_valid = (
                    (input_time <= TRAIN_END).all()
                    and (target_time <= TRAIN_END).all()
                )

            elif split == "validation":
                boundary_valid = (
                    (input_time > TRAIN_END).all()
                    and (input_time <= VALIDATION_END).all()
                    and (target_time > TRAIN_END).all()
                    and (target_time <= VALIDATION_END).all()
                )

            else:
                boundary_valid = (
                    (input_time > VALIDATION_END).all()
                    and (target_time > VALIDATION_END).all()
                )

            passed = (
                exact_horizon
                and targets_complete
                and boundary_valid
            )

            if not passed:
                overall_pass = False

            print(
                f"{split.upper():12} "
                f"{'PASS' if passed else 'FAIL'} "
                f"| Rows: {len(df):,} "
                f"| Exact horizon: {exact_horizon} "
                f"| Targets complete: {targets_complete} "
                f"| Boundaries: {boundary_valid}"
            )

    print("\n" + "=" * 60)

    if overall_pass:
        print("OVERALL VALIDATION: PASS")
    else:
        print("OVERALL VALIDATION: FAIL")

    print("=" * 60)


if __name__ == "__main__":
    validate()