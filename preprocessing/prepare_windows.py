"""Consolidated preprocessing: prepare_windows.py."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def run_split():
    BASE_DIR = Path(__file__).resolve().parent.parent

    INPUT_FILE = BASE_DIR / "data/processed/energy_features.parquet"

    OUTPUT_DIR = BASE_DIR / "data/splits"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load feature dataset
    df = pd.read_parquet(INPUT_FILE)

    df = df.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    print("DATASET SPLITTING REPORT")
    print("=" * 60)

    # Chronological splitting
    train = df[(df["timestamp"] >= "2013-01-01") & (df["timestamp"] < "2013-09-14")].copy()

    validation = df[(df["timestamp"] >= "2013-09-14") & (df["timestamp"] < "2013-11-08")].copy()

    test = df[(df["timestamp"] >= "2013-11-08") & (df["timestamp"] < "2014-01-01")].copy()

    # Validate dataset sizes
    selected_households = pd.read_csv(BASE_DIR / "data/processed/selected_households.csv")

    number_of_households = len(selected_households)
    household_ids = set(selected_households["household_id"])

    INTERVALS_PER_DAY = 48

    train_days = (pd.Timestamp("2013-09-14") - pd.Timestamp("2013-01-01")).days

    validation_days = (pd.Timestamp("2013-11-08") - pd.Timestamp("2013-09-14")).days

    test_days = (pd.Timestamp("2014-01-01") - pd.Timestamp("2013-11-08")).days

    assert len(train) == (number_of_households * train_days * INTERVALS_PER_DAY)

    assert len(validation) == (number_of_households * validation_days * INTERVALS_PER_DAY)

    assert len(test) == (number_of_households * test_days * INTERVALS_PER_DAY)

    assert len(train) + len(validation) + len(test) == len(df)

    # Verify chronological separation
    assert train["timestamp"].max() < validation["timestamp"].min()

    assert validation["timestamp"].max() < test["timestamp"].min()

    # Export and summarise each dataset
    datasets = {"train": train, "validation": validation, "test": test}

    for name, dataset in datasets.items():
        assert dataset["household_id"].nunique() == number_of_households

        assert set(dataset["household_id"]) == household_ids

        output_file = OUTPUT_DIR / f"{name}.parquet"

        dataset.to_parquet(output_file, index=False)

        print(f"\n{name.upper()} DATASET")
        print("-" * 40)

        print("Shape:", dataset.shape)

        print("Start date:", dataset["timestamp"].min())

        print("End date:", dataset["timestamp"].max())

        print("Households:", dataset["household_id"].nunique())

        print("Missing consumption:", dataset["consumption_kwh"].isna().sum())

        print("Percentage:", round(len(dataset) / len(df) * 100, 2))

        print("File size:", round(output_file.stat().st_size / 1024**2, 2), "MB")

        print("Saved to:", output_file)

    print("\nDataset splitting completed successfully.")


def run_windows():
    BASE_DIR = Path(__file__).resolve().parent.parent

    SPLIT_DIR = BASE_DIR / "data/splits"
    OUTPUT_DIR = SPLIT_DIR / "forecast_windows"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    INPUT_LENGTH = 48
    OUTPUT_LENGTH = 48
    STRIDE = 48

    split_names = ["train", "validation", "test"]

    # Load all three chronological datasets
    frames = []

    for name in split_names:
        frame = pd.read_parquet(SPLIT_DIR / f"{name}.parquet")
        frame["split"] = name
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)

    df = df.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    # Store forecasting samples separately
    windows = {name: {"X": [], "y": [], "household_id": [], "forecast_start": [], "skipped": 0} for name in split_names}

    print("FORECAST WINDOW PREPARATION")
    print("=" * 60)

    # Process each household independently
    for household_id, group in df.groupby("household_id"):
        group = group.reset_index(drop=True)

        # Verify continuous half-hour intervals
        assert len(group) == 17520

        assert (group["timestamp"].diff().dropna() == pd.Timedelta(minutes=30)).all()

        values = group["consumption_kwh"].to_numpy(dtype=np.float32)

        timestamps = group["timestamp"].to_numpy()
        splits = group["split"].to_numpy()

        # Generate one forecast per household per day
        for i in range(INPUT_LENGTH, len(group) - OUTPUT_LENGTH + 1, STRIDE):
            X = values[i - INPUT_LENGTH : i]
            y = values[i : i + OUTPUT_LENGTH]

            target_splits = splits[i : i + OUTPUT_LENGTH]

            split = target_splits[0]

            # Prevent targets crossing split boundaries
            if not np.all(target_splits == split):
                continue

            # Exclude incomplete forecasting windows
            if not (np.isfinite(X).all() and np.isfinite(y).all()):
                windows[split]["skipped"] += 1
                continue

            windows[split]["X"].append(X)
            windows[split]["y"].append(y)

            windows[split]["household_id"].append(household_id)

            windows[split]["forecast_start"].append(timestamps[i])

    # Save each dataset
    for name, data in windows.items():
        X = np.stack(data["X"])
        y = np.stack(data["y"])

        household_ids = np.array(data["household_id"], dtype=str)

        forecast_starts = np.array(data["forecast_start"], dtype="datetime64[us]")

        assert X.shape == y.shape
        assert X.shape[1] == INPUT_LENGTH

        output_file = OUTPUT_DIR / f"{name}_windows.npz"

        np.savez_compressed(output_file, X=X, y=y, household_id=household_ids, forecast_start=forecast_starts)

        print(f"\n{name.upper()} WINDOWS")
        print("-" * 40)

        print("Input shape:", X.shape)
        print("Target shape:", y.shape)
        print("Valid samples:", len(X))
        print("Excluded samples:", data["skipped"])

        print("File size:", round(output_file.stat().st_size / 1024**2, 2), "MB")

        print("Saved to:", output_file)

    print("\nForecast window preparation completed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["split", "windows", "all"])
    args = parser.parse_args()
    if args.stage in ("split", "all"):
        run_split()
    if args.stage in ("windows", "all"):
        run_windows()


if __name__ == "__main__":
    main()
