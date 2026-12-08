from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/raw/tariffs/Tariffs.xlsx"
OUTPUT_FILE = BASE_DIR / "data/processed/tariffs.parquet"

# Read original tariff dataset
df = pd.read_excel(INPUT_FILE)

# Standardise column names
df = df.rename(columns={
    "TariffDateTime": "timestamp",
    "Tariff": "tariff_level"
})

# Standardise data types and values
df["timestamp"] = pd.to_datetime(df["timestamp"])

df["tariff_level"] = (
    df["tariff_level"].str.strip().str.lower()
)

# Sort chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# Validate data
assert len(df) == 17520
assert df.isnull().sum().sum() == 0
assert df["timestamp"].is_unique
assert set(df["tariff_level"]) == {
    "normal", "low", "high"
}

# Create output directory
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Export processed dataset
df.to_parquet(OUTPUT_FILE, index=False)

print("Tariff cleaning completed successfully.")
print("Total records:", len(df))
print("Saved to:", OUTPUT_FILE)

print("\nCleaned dataset:")
print(df.head(10).to_string(index=False))