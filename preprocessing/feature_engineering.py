from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"

INPUT_FILE = DATA_DIR / "energy_dataset.parquet"
OUTPUT_FILE = DATA_DIR / "energy_features.parquet"

# Load merged dataset
df = pd.read_parquet(INPUT_FILE)

df = df.sort_values(
    ["household_id", "timestamp"]
).reset_index(drop=True)

print("FEATURE ENGINEERING REPORT")
print("=" * 60)

print("Original dataset shape:", df.shape)

# Calendar features
df["hour"] = df["timestamp"].dt.hour
df["minute"] = df["timestamp"].dt.minute
df["day_of_week"] = df["timestamp"].dt.day_of_week
df["month"] = df["timestamp"].dt.month

# Binary features
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype("int8")

df["is_tou"] = (
    df["tariff_type"] == "ToU"
).astype("int8")

# Represent half-hour time as a decimal
decimal_hour = (
    df["hour"] + df["minute"] / 60
)

# Cyclical daily features
df["hour_sin"] = np.sin(
    2 * np.pi * decimal_hour / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * decimal_hour / 24
)

# Cyclical weekly features
df["weekday_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["weekday_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)

# Validate dataset
selected_households = pd.read_csv(
    DATA_DIR / "selected_households.csv"
)

expected_households = len(selected_households)
expected_rows = expected_households * 365 * 48

assert len(df) == expected_rows

assert df["household_id"].nunique() == expected_households

assert set(df["household_id"]) == set(
    selected_households["household_id"]
)

assert not df.duplicated(
    ["household_id", "timestamp"]
).any()

# Export feature dataset
df.to_parquet(OUTPUT_FILE, index=False)

print("\nFinal dataset shape:", df.shape)

print("\nDataset columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isna().sum())

print("\nSample records:")
print(df.head(5).to_string(index=False))

print("\nSaved to:", OUTPUT_FILE)

print("\nFeature engineering completed.")