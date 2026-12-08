from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data/processed/consumption_cleaned.parquet"
)

df = pd.read_parquet(INPUT_FILE)

df = df.sort_values(
    ["household_id", "timestamp"]
).reset_index(drop=True)

# Identify missing readings
df["is_missing"] = df["consumption_kwh"].isna()

print("MISSING INTERVAL ANALYSIS")
print("=" * 60)

# Missing readings per household
summary = df.groupby("household_id").agg(
    total_records=("consumption_kwh", "size"),
    missing_records=("is_missing", "sum")
)

summary["missing_percentage"] = (
    summary["missing_records"]
    / summary["total_records"] * 100
).round(4)

affected = summary[summary["missing_records"] > 0]

print("\nAffected households:", len(affected))

print("\nMissing readings by household:")
print(
    affected.sort_values(
        "missing_records",
        ascending=False
    ).to_string()
)

# Identify consecutive missing intervals
previous_missing = df.groupby(
    "household_id"
)["is_missing"].shift(fill_value=False)

df["gap_start"] = (
    df["is_missing"] & ~previous_missing
)

df["gap_id"] = df["gap_start"].cumsum()

gaps = df[df["is_missing"]].groupby(
    ["household_id", "gap_id"]
).agg(
    start=("timestamp", "min"),
    end=("timestamp", "max"),
    missing_intervals=("timestamp", "size")
)

gaps["duration_hours"] = (
    gaps["missing_intervals"] * 0.5
)

print("\nTotal missing gaps:", len(gaps))

print("\nTop 10 longest gaps:")
print(
    gaps.sort_values(
        "missing_intervals",
        ascending=False
    ).head(10).to_string()
)

# Missing readings across chronological splits
print("\nMissing readings by data split:")

periods = {
    "Training": ("2013-01-01", "2013-09-14"),
    "Validation": ("2013-09-14", "2013-11-08"),
    "Testing": ("2013-11-08", "2014-01-01")
}

for name, (start, end) in periods.items():
    period = df[
        (df["timestamp"] >= start)
        & (df["timestamp"] < end)
    ]

    print(name, ":", period["is_missing"].sum())