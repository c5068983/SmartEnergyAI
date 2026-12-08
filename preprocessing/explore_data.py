from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data/processed/energy_dataset.parquet"
)

OUTPUT_DIR = BASE_DIR / "reports/figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load merged dataset
df = pd.read_parquet(INPUT_FILE)

# Use only the training period
df = df[
    (df["timestamp"] >= "2013-01-01")
    & (df["timestamp"] < "2013-09-14")
].copy()

print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nTraining dataset shape:", df.shape)

print("\nConsumption statistics:")
print(df["consumption_kwh"].describe())

print("\nZero consumption readings:")
print((df["consumption_kwh"] == 0).sum())

# Extract time information
df["hour"] = df["timestamp"].dt.hour
df["month"] = df["timestamp"].dt.month

# Average consumption by hour
hourly = df.groupby("hour")[
    "consumption_kwh"
].mean()

print("\nAverage consumption by hour:")
print(hourly)

print("\nPeak consumption hour:", hourly.idxmax())
print("Lowest consumption hour:", hourly.idxmin())

# Consumption by tariff type
print("\nConsumption by tariff type:")
print(
    df.groupby("tariff_type")[
        "consumption_kwh"
    ].agg(["mean", "median", "min", "max"])
)

# Consumption by month
monthly = df.groupby("month")[
    "consumption_kwh"
].mean()

print("\nAverage monthly consumption:")
print(monthly)

# Figure 1: Hourly consumption
plt.figure(figsize=(10, 5))

hourly.plot(marker="o")

plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day (GMT)")
plt.ylabel("Mean Consumption (kWh per half hour)")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "hourly_consumption.png",
    dpi=300
)

plt.close()

# Figure 2: Consumption distribution
plt.figure(figsize=(10, 5))

plt.hist(
    df["consumption_kwh"],
    bins=100
)

plt.title("Electricity Consumption Distribution")
plt.xlabel("Consumption (kWh per half hour)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "consumption_distribution.png",
    dpi=300
)

plt.close()

# Figure 3: Monthly average consumption
plt.figure(figsize=(10, 5))

monthly.plot(kind="bar")

plt.title("Average Monthly Electricity Consumption")
plt.xlabel("Month (September is partial)")
plt.ylabel("Mean Consumption (kWh per half hour)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_consumption.png",
    dpi=300
)

plt.close()

print("\nFigures saved to:", OUTPUT_DIR)
print("\nExploratory data analysis completed.")