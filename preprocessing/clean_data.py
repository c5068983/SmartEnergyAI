"""Consolidated preprocessing: clean_data.py."""

import argparse
from pathlib import Path
import duckdb
import pandas as pd
import time


def run_consumption():
    BASE_DIR = Path(__file__).resolve().parent.parent

    DATA_DIR = BASE_DIR / "data/raw/consumption"

    SELECTION_FILE = BASE_DIR / "data/processed/selected_households.csv"

    OUTPUT_FILE = BASE_DIR / "data/processed/consumption_cleaned.parquet"

    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    # Load selected households
    selected = pd.read_csv(SELECTION_FILE)

    if selected.empty:
        raise ValueError("No households have been selected.")

    if not selected["household_id"].is_unique:
        raise ValueError("Duplicate household identifiers detected.")

    number_of_households = len(selected)

    print("Selected households:", len(selected))
    print("Processing consumption data...", flush=True)

    start_time = time.time()

    con = duckdb.connect()

    # Make selected households available in DuckDB
    con.register("selected_households", selected)

    query = """
    WITH dataset AS (
        SELECT
            TRIM("LCLid") AS household_id,
            TRIM("stdorToU") AS source_tariff,

            (
                TRY_CAST("DateTime" AS TIMESTAMP)
                - INTERVAL '30 minutes'
            ) AS timestamp,

            TRY_CAST(
                TRIM("KWH/hh (per half hour)") AS DOUBLE
            ) AS consumption_kwh

        FROM read_csv(
            ?,
            header = true,
            all_varchar = true
        )
    ),

    filtered AS (
        SELECT
            d.household_id,
            d.timestamp,

            d.source_tariff IS DISTINCT FROM s.tariff_type
                AS tariff_mismatch,

            CASE
                WHEN d.consumption_kwh >= 0
                 AND ISFINITE(d.consumption_kwh)
                THEN d.consumption_kwh
                ELSE NULL
            END AS valid_consumption

        FROM dataset d

        INNER JOIN selected_households s
            ON d.household_id = s.household_id

        WHERE d.timestamp >= TIMESTAMP '2013-01-01'
          AND d.timestamp < TIMESTAMP '2014-01-01'
    )

    SELECT
        household_id,
        timestamp,

        COUNT(*) AS row_count,

        COUNT(DISTINCT valid_consumption)
            AS distinct_valid_values,

        COUNT(*) FILTER (
            WHERE tariff_mismatch
        ) AS tariff_mismatches,

        CASE
            WHEN COUNT(DISTINCT valid_consumption) = 1
            THEN MIN(valid_consumption)
            ELSE NULL
        END AS consumption_kwh

    FROM filtered

    GROUP BY household_id, timestamp

    ORDER BY household_id, timestamp
    """

    df = con.execute(query, [[str(file) for file in csv_files]]).df()

    con.close()

    # Report duplicate and conflicting readings
    print("\nCONSUMPTION CLEANING REPORT")
    print("=" * 60)

    print("Original selected records:", df["row_count"].sum())

    print("Additional duplicate timestamp rows:", (df["row_count"] - 1).sum())

    print("Conflicting timestamps:", (df["distinct_valid_values"] > 1).sum())

    print("Tariff mismatches:", df["tariff_mismatches"].sum())

    if df["tariff_mismatches"].sum() > 0:
        raise ValueError("Tariff inconsistencies require investigation.")

    # Identify timestamps outside the half-hour grid
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    on_grid = (df["timestamp"].dt.minute % 30 == 0) & (df["timestamp"] == df["timestamp"].dt.floor("min"))

    print("Off-grid timestamps:", (~on_grid).sum())

    df = df.loc[on_grid].copy()

    # Create a complete half-hour timestamp grid
    timestamps = pd.date_range(start="2013-01-01 00:00:00", end="2013-12-31 23:30:00", freq="30min")

    grid = pd.MultiIndex.from_product(
        [selected["household_id"], timestamps], names=["household_id", "timestamp"]
    ).to_frame(index=False)

    # Ensure consistent timestamp types
    grid["timestamp"] = grid["timestamp"].astype("datetime64[us]")
    df["timestamp"] = df["timestamp"].astype("datetime64[us]")

    # Merge actual readings into the complete grid
    cleaned = grid.merge(df, on=["household_id", "timestamp"], how="left", validate="one_to_one")

    # Add household tariff type
    cleaned = cleaned.merge(selected, on="household_id", how="left", validate="many_to_one")

    # Assign data quality flags
    cleaned["quality_flag"] = "valid"

    cleaned.loc[cleaned["row_count"].isna(), "quality_flag"] = "missing_interval"

    cleaned.loc[cleaned["distinct_valid_values"] == 0, "quality_flag"] = "missing_consumption"

    cleaned.loc[cleaned["distinct_valid_values"] > 1, "quality_flag"] = "conflicting_readings"

    # Select final columns
    cleaned = cleaned[["household_id", "tariff_type", "timestamp", "consumption_kwh", "quality_flag"]]

    cleaned = cleaned.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    # Validate the cleaned dataset
    expected_rows = number_of_households * len(timestamps)

    assert len(cleaned) == expected_rows, f"Expected {expected_rows:,} rows, but found {len(cleaned):,}."

    assert cleaned["household_id"].nunique() == number_of_households

    assert not cleaned.duplicated(subset=["household_id", "timestamp"]).any()

    # Export cleaned data
    cleaned.to_parquet(OUTPUT_FILE, index=False)

    print("\nFinal dataset shape:", cleaned.shape)

    print("\nData quality distribution:")
    print(cleaned["quality_flag"].value_counts())

    print("\nMissing consumption values:", cleaned["consumption_kwh"].isna().sum())

    print("\nSample records:")
    print(cleaned.head(10).to_string(index=False))

    print("\nSaved to:", OUTPUT_FILE)

    print("Execution time:", round(time.time() - start_time, 2), "seconds")


def run_tariffs():
    BASE_DIR = Path(__file__).resolve().parent.parent

    INPUT_FILE = BASE_DIR / "data/raw/tariffs/Tariffs.xlsx"
    OUTPUT_FILE = BASE_DIR / "data/processed/tariffs.parquet"

    # Read original tariff dataset
    df = pd.read_excel(INPUT_FILE)

    # Standardise column names
    df = df.rename(columns={"TariffDateTime": "timestamp", "Tariff": "tariff_level"})

    # Standardise data types and values
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["tariff_level"] = df["tariff_level"].str.strip().str.lower()

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Validate data
    assert len(df) == 17520
    assert df.isnull().sum().sum() == 0
    assert df["timestamp"].is_unique
    assert set(df["tariff_level"]) == {"normal", "low", "high"}

    # Create output directory
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Export processed dataset
    df.to_parquet(OUTPUT_FILE, index=False)

    print("Tariff cleaning completed successfully.")
    print("Total records:", len(df))
    print("Saved to:", OUTPUT_FILE)

    print("\nCleaned dataset:")
    print(df.head(10).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["consumption", "tariffs", "all"])
    args = parser.parse_args()
    if args.stage in ("consumption", "all"):
        run_consumption()
    if args.stage in ("tariffs", "all"):
        run_tariffs()


if __name__ == "__main__":
    main()
