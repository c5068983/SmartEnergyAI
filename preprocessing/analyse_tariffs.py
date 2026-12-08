from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

TARIFF_FILE = BASE_DIR / "data/raw/tariffs/Tariffs.xlsx"

df = pd.read_excel(TARIFF_FILE)

print("TARIFF DATA QUALITY REPORT")

print("\nTotal records:")
print(len(df))

print("\nStart date:")
print(df["TariffDateTime"].min())

print("\nEnd date:")
print(df["TariffDateTime"].max())

print("\nUnique tariff levels:")
print(df["Tariff"].unique())

print("\nTariff distribution:")
print(df["Tariff"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nDuplicate timestamps:")
print(df["TariffDateTime"].duplicated().sum())

# Check expected half-hour intervals
expected_timestamps = pd.date_range(
    start="2013-01-01 00:00:00",
    end="2013-12-31 23:30:00",
    freq="30min"
)

actual_timestamps = pd.DatetimeIndex(
    df["TariffDateTime"]
)

missing_timestamps = expected_timestamps.difference(
    actual_timestamps
)

print("\nMissing timestamps:")
print(len(missing_timestamps))

print("\nUnexpected timestamps:")
print(len(actual_timestamps.difference(expected_timestamps)))