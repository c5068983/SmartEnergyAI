from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data/processed/energy_features.parquet"
)

OUTPUT_DIR = BASE_DIR / "data/splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load feature dataset
df = pd.read_parquet(INPUT_FILE)

df = df.sort_values(
    ["household_id", "timestamp"]
).reset_index(drop=True)

print("DATASET SPLITTING REPORT")
print("=" * 60)

# Chronological splitting
train = df[
    (df["timestamp"] >= "2013-01-01")
    & (df["timestamp"] < "2013-09-14")
].copy()

validation = df[
    (df["timestamp"] >= "2013-09-14")
    & (df["timestamp"] < "2013-11-08")
].copy()

test = df[
    (df["timestamp"] >= "2013-11-08")
    & (df["timestamp"] < "2014-01-01")
].copy()

# Validate dataset sizes
selected_households = pd.read_csv(
    BASE_DIR / "data/processed/selected_households.csv"
)

number_of_households = len(selected_households)
household_ids = set(selected_households["household_id"])

INTERVALS_PER_DAY = 48

train_days = (
    pd.Timestamp("2013-09-14") - pd.Timestamp("2013-01-01")
).days

validation_days = (
    pd.Timestamp("2013-11-08") - pd.Timestamp("2013-09-14")
).days

test_days = (
    pd.Timestamp("2014-01-01") - pd.Timestamp("2013-11-08")
).days

assert len(train) == (
    number_of_households * train_days * INTERVALS_PER_DAY
)

assert len(validation) == (
    number_of_households * validation_days * INTERVALS_PER_DAY
)

assert len(test) == (
    number_of_households * test_days * INTERVALS_PER_DAY
)

assert len(train) + len(validation) + len(test) == len(df)

# Verify chronological separation
assert train["timestamp"].max() < validation["timestamp"].min()

assert validation["timestamp"].max() < test["timestamp"].min()

# Export and summarise each dataset
datasets = {
    "train": train,
    "validation": validation,
    "test": test
}

for name, dataset in datasets.items():

    assert dataset["household_id"].nunique() == number_of_households

    assert set(dataset["household_id"]) == household_ids

    output_file = OUTPUT_DIR / f"{name}.parquet"

    dataset.to_parquet(output_file, index=False)

    print(f"\n{name.upper()} DATASET")
    print("-" * 40)

    print("Shape:", dataset.shape)

    print(
        "Start date:",
        dataset["timestamp"].min()
    )

    print(
        "End date:",
        dataset["timestamp"].max()
    )

    print(
        "Households:",
        dataset["household_id"].nunique()
    )

    print(
        "Missing consumption:",
        dataset["consumption_kwh"].isna().sum()
    )

    print(
        "Percentage:",
        round(len(dataset) / len(df) * 100, 2)
    )

    print(
        "File size:",
        round(output_file.stat().st_size / 1024**2, 2),
        "MB"
    )

    print("Saved to:", output_file)

print("\nDataset splitting completed successfully.")