from pathlib import Path
import pandas as pd
import numpy as np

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
    frame = pd.read_parquet(
        SPLIT_DIR / f"{name}.parquet"
    )
    frame["split"] = name
    frames.append(frame)

df = pd.concat(frames, ignore_index=True)

df = df.sort_values(
    ["household_id", "timestamp"]
).reset_index(drop=True)

# Store forecasting samples separately
windows = {
    name: {
        "X": [],
        "y": [],
        "household_id": [],
        "forecast_start": [],
        "skipped": 0
    }
    for name in split_names
}

print("FORECAST WINDOW PREPARATION")
print("=" * 60)

# Process each household independently
for household_id, group in df.groupby("household_id"):

    group = group.reset_index(drop=True)

    # Verify continuous half-hour intervals
    assert len(group) == 17520

    assert (
        group["timestamp"].diff().dropna()
        == pd.Timedelta(minutes=30)
    ).all()

    values = group["consumption_kwh"].to_numpy(
        dtype=np.float32
    )

    timestamps = group["timestamp"].to_numpy()
    splits = group["split"].to_numpy()

    # Generate one forecast per household per day
    for i in range(
        INPUT_LENGTH,
        len(group) - OUTPUT_LENGTH + 1,
        STRIDE
    ):

        X = values[i - INPUT_LENGTH:i]
        y = values[i:i + OUTPUT_LENGTH]

        target_splits = splits[i:i + OUTPUT_LENGTH]

        split = target_splits[0]

        # Prevent targets crossing split boundaries
        if not np.all(target_splits == split):
            continue

        # Exclude incomplete forecasting windows
        if not (
            np.isfinite(X).all()
            and np.isfinite(y).all()
        ):
            windows[split]["skipped"] += 1
            continue

        windows[split]["X"].append(X)
        windows[split]["y"].append(y)

        windows[split]["household_id"].append(
            household_id
        )

        windows[split]["forecast_start"].append(
            timestamps[i]
        )

# Save each dataset
for name, data in windows.items():

    X = np.stack(data["X"])
    y = np.stack(data["y"])

    household_ids = np.array(
        data["household_id"],
        dtype=str
    )

    forecast_starts = np.array(
        data["forecast_start"],
        dtype="datetime64[us]"
    )

    assert X.shape == y.shape
    assert X.shape[1] == INPUT_LENGTH

    output_file = OUTPUT_DIR / f"{name}_windows.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        household_id=household_ids,
        forecast_start=forecast_starts
    )

    print(f"\n{name.upper()} WINDOWS")
    print("-" * 40)

    print("Input shape:", X.shape)
    print("Target shape:", y.shape)
    print("Valid samples:", len(X))
    print("Excluded samples:", data["skipped"])

    print(
        "File size:",
        round(output_file.stat().st_size / 1024**2, 2),
        "MB"
    )

    print("Saved to:", output_file)

print("\nForecast window preparation completed.")