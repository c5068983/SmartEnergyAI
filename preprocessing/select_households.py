from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data/processed/household_summary.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data/processed/selected_households.csv"
)

# Read household quality analysis
df = pd.read_csv(INPUT_FILE)

# Select eligible households
eligible = df[
    (df["completeness_percentage"] == 100)
    & (df["tariff_type_count"] == 1)
].copy()

# Separate tariff groups
standard = eligible[
    eligible["tariff_type"] == "Std"
]

time_of_use = eligible[
    eligible["tariff_type"] == "ToU"
]

print("HOUSEHOLD SELECTION REPORT")
print("=" * 60)

print("Total eligible households:", len(eligible))
print("Eligible standard households:", len(standard))
print("Eligible ToU households:", len(time_of_use))

# Verify sufficient households are available
if len(standard) < 25 or len(time_of_use) < 25:
    raise ValueError("Insufficient eligible households.")

# Randomly select 25 households from each group
selected_standard = standard.sample(
    n=25,
    random_state=42
)

selected_tou = time_of_use.sample(
    n=25,
    random_state=42
)

# Combine selected households
selected = pd.concat(
    [selected_standard, selected_tou],
    ignore_index=True
)

selected = selected[
    ["household_id", "tariff_type"]
]

selected = selected.sort_values(
    ["tariff_type", "household_id"]
).reset_index(drop=True)

# Validate selection
assert len(selected) == 50
assert selected["household_id"].is_unique

# Export selected households
selected.to_csv(OUTPUT_FILE, index=False)

print("\nSelected households:")
print(selected.to_string(index=False))

print("\nTariff distribution:")
print(selected["tariff_type"].value_counts())

print("\nTotal selected:", len(selected))
print("Saved to:", OUTPUT_FILE)

print("\nHousehold selection completed successfully.")