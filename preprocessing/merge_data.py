from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"

# Load cleaned datasets
consumption = pd.read_parquet(
    DATA_DIR / "consumption_cleaned.parquet"
)

tariffs = pd.read_parquet(
    DATA_DIR / "tariffs.parquet"
)

print("TARIFF INTEGRATION REPORT")
print("=" * 60)

# Standardise timestamp types
consumption["timestamp"] = pd.to_datetime(
    consumption["timestamp"]
).astype("datetime64[us]")

tariffs["timestamp"] = pd.to_datetime(
    tariffs["timestamp"]
).astype("datetime64[us]")

tariffs = tariffs.sort_values(
    "timestamp"
).reset_index(drop=True)

tariffs["tariff_level"] = (
    tariffs["tariff_level"]
    .str.strip()
    .str.lower()
)

# Validate tariff dataset
assert len(tariffs) == 17520
assert tariffs["timestamp"].is_unique
assert tariffs["tariff_level"].notna().all()

assert set(tariffs["tariff_level"]) == {
    "normal", "low", "high"
}

# Inspect tariff transition times
changes = tariffs[
    tariffs["tariff_level"]
    != tariffs["tariff_level"].shift()
].iloc[1:]

print("\nTariff changes by minute:")
print(
    changes["timestamp"].dt.minute
    .value_counts()
)

print("\nFirst 10 tariff changes:")
print(changes.head(10).to_string(index=False))

# Stop if the start-of-interval assumption
# requires further investigation
if (changes["timestamp"].dt.minute != 0).any():
    raise ValueError(
        "Review tariff transition times before merging."
    )

# Working assumption:
# Tariff timestamps represent interval starts in GMT.

# Merge using timestamp
merged = consumption.merge(
    tariffs,
    on="timestamp",
    how="left",
    validate="many_to_one"
)

assert len(merged) == len(consumption)
assert merged["tariff_level"].notna().all()

# Standard households use a fixed tariff
merged.loc[
    merged["tariff_type"] == "Std",
    "tariff_level"
] = "flat"

# Historical electricity prices (GBP per kWh)
prices = {
    "flat": 0.14228,
    "normal": 0.1176,
    "low": 0.0399,
    "high": 0.6720
}

merged["price_gbp_per_kwh"] = (
    merged["tariff_level"].map(prices)
)

# Calculate electricity consumption cost
merged["cost_gbp"] = (
    merged["consumption_kwh"]
    * merged["price_gbp_per_kwh"]
)

# Final validation
number_of_households = consumption["household_id"].nunique()
expected_rows = number_of_households * len(tariffs)

assert len(merged) == expected_rows
assert merged["household_id"].nunique() == number_of_households

assert merged["price_gbp_per_kwh"].notna().all()

assert not merged.duplicated(
    ["household_id", "timestamp"]
).any()

assert (
    merged["cost_gbp"].isna().sum()
    == merged["consumption_kwh"].isna().sum()
)

# Export merged dataset
OUTPUT_FILE = DATA_DIR / "energy_dataset.parquet"

merged.to_parquet(OUTPUT_FILE, index=False)

print("\nFinal dataset shape:", merged.shape)

print("\nTariff distribution:")
print(merged["tariff_level"].value_counts())

print("\nMissing consumption readings:")
print(merged["consumption_kwh"].isna().sum())

print("\nSample records:")
print(merged.head(10).to_string(index=False))

print("\nSaved to:", OUTPUT_FILE)
print("\nTariff integration completed.")