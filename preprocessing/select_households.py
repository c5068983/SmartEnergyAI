import argparse
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/household_summary.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/selected_households.csv"

DEFAULT_STANDARD_HOUSEHOLDS = 250
DEFAULT_TOU_HOUSEHOLDS = 250
DEFAULT_RANDOM_SEED = 42


def select_households(
    standard_count=DEFAULT_STANDARD_HOUSEHOLDS,
    tou_count=DEFAULT_TOU_HOUSEHOLDS,
    random_seed=DEFAULT_RANDOM_SEED,
):
    """
    Select a reproducible household sample from eligible
    Standard and Time-of-Use tariff groups.
    """

    if standard_count <= 0 or tou_count <= 0:
        raise ValueError("Household counts must be positive.")

    df = pd.read_csv(INPUT_FILE)

    eligible = df[
        (df["completeness_percentage"] == 100)
        & (df["tariff_type_count"] == 1)
    ].copy()

    standard = eligible[eligible["tariff_type"] == "Std"]
    time_of_use = eligible[eligible["tariff_type"] == "ToU"]

    print("SMARTENERGYAI HOUSEHOLD SELECTION")
    print("=" * 70)

    print("Total eligible households:", len(eligible))
    print("Eligible standard households:", len(standard))
    print("Eligible ToU households:", len(time_of_use))

    print("\nSELECTION CONFIGURATION")
    print("-" * 70)

    print("Requested standard households:", standard_count)
    print("Requested ToU households:", tou_count)
    print("Total requested households:", standard_count + tou_count)
    print("Random seed:", random_seed)

    if len(standard) < standard_count:
        raise ValueError(
            f"Requested {standard_count} Standard households, "
            f"but only {len(standard)} are eligible."
        )

    if len(time_of_use) < tou_count:
        raise ValueError(
            f"Requested {tou_count} ToU households, "
            f"but only {len(time_of_use)} are eligible."
        )

    selected_standard = standard.sample(
        n=standard_count,
        random_state=random_seed,
    )

    selected_tou = time_of_use.sample(
        n=tou_count,
        random_state=random_seed,
    )

    selected = pd.concat(
        [selected_standard, selected_tou],
        ignore_index=True,
    )

    selected = selected[["household_id", "tariff_type"]]

    selected = selected.sort_values(
        ["tariff_type", "household_id"]
    ).reset_index(drop=True)

    expected_total = standard_count + tou_count

    if len(selected) != expected_total:
        raise RuntimeError("Incorrect number of selected households.")

    if not selected["household_id"].is_unique:
        raise RuntimeError("Duplicate household identifiers detected.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    selected.to_csv(OUTPUT_FILE, index=False)

    print("\nSELECTED HOUSEHOLDS — FIRST 10")
    print("-" * 70)
    print(selected.head(10).to_string(index=False))

    print("\nFINAL TARIFF DISTRIBUTION")
    print("-" * 70)
    print(selected["tariff_type"].value_counts().to_string())

    print("\nTotal selected:", len(selected))
    print("Expected annual intervals:", len(selected) * 365 * 48)
    print("Saved to:", OUTPUT_FILE)

    print("\nHousehold selection completed successfully.")

    return selected


def main():
    parser = argparse.ArgumentParser(
        description="SmartEnergyAI household selection"
    )

    parser.add_argument(
        "--standard",
        type=int,
        default=DEFAULT_STANDARD_HOUSEHOLDS,
    )

    parser.add_argument(
        "--tou",
        type=int,
        default=DEFAULT_TOU_HOUSEHOLDS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
    )

    args = parser.parse_args()

    select_households(
        standard_count=args.standard,
        tou_count=args.tou,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()