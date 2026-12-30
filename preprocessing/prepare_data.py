"""Consolidated preprocessing: prepare_data.py."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def run_select(args):
    BASE_DIR = Path(__file__).resolve().parent.parent

    INPUT_FILE = BASE_DIR / "data/processed/household_summary.csv"
    OUTPUT_FILE = BASE_DIR / "data/processed/selected_households.csv"

    DEFAULT_STANDARD_HOUSEHOLDS = 88
    DEFAULT_TOU_HOUSEHOLDS = 87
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

        eligible = df[(df["completeness_percentage"] == 100) & (df["tariff_type_count"] == 1)].copy()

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
            raise ValueError(f"Requested {standard_count} Standard households, but only {len(standard)} are eligible.")

        if len(time_of_use) < tou_count:
            raise ValueError(f"Requested {tou_count} ToU households, but only {len(time_of_use)} are eligible.")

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

        selected = selected.sort_values(["tariff_type", "household_id"]).reset_index(drop=True)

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
        parser = argparse.ArgumentParser(description="SmartEnergyAI household selection")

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

    select_households(standard_count=args.standard, tou_count=args.tou, random_seed=args.seed)


def run_merge():
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data/processed"

    # Load cleaned datasets
    consumption = pd.read_parquet(DATA_DIR / "consumption_cleaned.parquet")

    tariffs = pd.read_parquet(DATA_DIR / "tariffs.parquet")

    print("TARIFF INTEGRATION REPORT")
    print("=" * 60)

    # Standardise timestamp types
    consumption["timestamp"] = pd.to_datetime(consumption["timestamp"]).astype("datetime64[us]")

    tariffs["timestamp"] = pd.to_datetime(tariffs["timestamp"]).astype("datetime64[us]")

    tariffs = tariffs.sort_values("timestamp").reset_index(drop=True)

    tariffs["tariff_level"] = tariffs["tariff_level"].str.strip().str.lower()

    # Validate tariff dataset
    assert len(tariffs) == 17520
    assert tariffs["timestamp"].is_unique
    assert tariffs["tariff_level"].notna().all()

    assert set(tariffs["tariff_level"]) == {"normal", "low", "high"}

    # Inspect tariff transition times
    changes = tariffs[tariffs["tariff_level"] != tariffs["tariff_level"].shift()].iloc[1:]

    print("\nTariff changes by minute:")
    print(changes["timestamp"].dt.minute.value_counts())

    print("\nFirst 10 tariff changes:")
    print(changes.head(10).to_string(index=False))

    # Stop if the start-of-interval assumption
    # requires further investigation
    if (changes["timestamp"].dt.minute != 0).any():
        raise ValueError("Review tariff transition times before merging.")

    # Working assumption:
    # Tariff timestamps represent interval starts in GMT.

    # Merge using timestamp
    merged = consumption.merge(tariffs, on="timestamp", how="left", validate="many_to_one")

    assert len(merged) == len(consumption)
    assert merged["tariff_level"].notna().all()

    # Standard households use a fixed tariff
    merged.loc[merged["tariff_type"] == "Std", "tariff_level"] = "flat"

    # Historical electricity prices (GBP per kWh)
    prices = {"flat": 0.14228, "normal": 0.1176, "low": 0.0399, "high": 0.6720}

    merged["price_gbp_per_kwh"] = merged["tariff_level"].map(prices)

    # Calculate electricity consumption cost
    merged["cost_gbp"] = merged["consumption_kwh"] * merged["price_gbp_per_kwh"]

    # Final validation
    number_of_households = consumption["household_id"].nunique()
    expected_rows = number_of_households * len(tariffs)

    assert len(merged) == expected_rows
    assert merged["household_id"].nunique() == number_of_households

    assert merged["price_gbp_per_kwh"].notna().all()

    assert not merged.duplicated(["household_id", "timestamp"]).any()

    assert merged["cost_gbp"].isna().sum() == merged["consumption_kwh"].isna().sum()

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


def run_features():
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data/processed"

    INPUT_FILE = DATA_DIR / "energy_dataset.parquet"
    OUTPUT_FILE = DATA_DIR / "energy_features.parquet"

    # Load merged dataset
    df = pd.read_parquet(INPUT_FILE)

    df = df.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    print("FEATURE ENGINEERING REPORT")
    print("=" * 60)

    print("Original dataset shape:", df.shape)

    # Calendar features
    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"] = df["timestamp"].dt.month

    # Binary features
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

    df["is_tou"] = (df["tariff_type"] == "ToU").astype("int8")

    # Represent half-hour time as a decimal
    decimal_hour = df["hour"] + df["minute"] / 60

    # Cyclical daily features
    df["hour_sin"] = np.sin(2 * np.pi * decimal_hour / 24)

    df["hour_cos"] = np.cos(2 * np.pi * decimal_hour / 24)

    # Cyclical weekly features
    df["weekday_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)

    df["weekday_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Validate dataset
    selected_households = pd.read_csv(DATA_DIR / "selected_households.csv")

    expected_households = len(selected_households)
    expected_rows = expected_households * 365 * 48

    assert len(df) == expected_rows

    assert df["household_id"].nunique() == expected_households

    assert set(df["household_id"]) == set(selected_households["household_id"])

    assert not df.duplicated(["household_id", "timestamp"]).any()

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "merge", "features", "all"])
    parser.add_argument("--standard", type=int, default=88)
    parser.add_argument("--tou", type=int, default=87)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage in ("select", "all"):
        run_select(args)
    if args.stage in ("merge", "all"):
        run_merge()
    if args.stage in ("features", "all"):
        run_features()


if __name__ == "__main__":
    main()
