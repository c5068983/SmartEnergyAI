"""Dataset quality assessment and exploratory analysis."""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data/raw"
PROCESSED_DIR = BASE_DIR / "data/processed"
FIGURE_DIR = BASE_DIR / "reports/figures"

TRAIN_START = "2013-01-01"
TRAIN_END = "2013-09-14"
EXPECTED_INTERVALS = 256 * 48

# Shared raw consumption schema for DuckDB analysis.
DATASET = """
WITH dataset AS (
    SELECT
        TRIM("LCLid") AS household_id,
        TRIM("stdorToU") AS tariff_type,
        "DateTime" AS original_timestamp,
        TRY_CAST(TRIM("DateTime") AS TIMESTAMP) AS timestamp,
        TRY_CAST(TRIM("KWH/hh (per half hour)") AS DOUBLE)
            AS consumption_kwh
    FROM read_csv(?, header=true, all_varchar=true)
)
"""

TRAINING_PERIOD = """
, training_period AS (
    SELECT * FROM dataset
    WHERE timestamp >= TIMESTAMP '2013-01-01'
      AND timestamp < TIMESTAMP '2013-09-14'
)
"""


def consumption_files():
    """Locate all raw consumption files."""
    files = sorted((RAW_DIR / "consumption").rglob("*.csv"))
    if not files:
        raise FileNotFoundError("No consumption CSV files found.")
    return files


def query_consumption(query):
    """Execute an analysis query across all consumption files."""
    files = [str(path) for path in consumption_files()]
    with duckdb.connect() as connection:
        return connection.execute(query, [files]).df()


def display_summary(title, values):
    print(f"\n{title}")
    for name, value in values.items():
        print(f"{name}: {value}")


def run_quality():
    """Assess completeness and validity of the raw dataset."""
    result = query_consumption(DATASET + """
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT household_id) AS total_households,
            MIN(timestamp) AS start_date,
            MAX(timestamp) AS end_date,
            COUNT(*) FILTER (
                WHERE household_id IS NULL OR household_id = ''
            ) AS missing_household_ids,
            COUNT(*) FILTER (
                WHERE consumption_kwh IS NULL
            ) AS missing_or_invalid_consumption,
            COUNT(*) FILTER (
                WHERE timestamp IS NULL
            ) AS invalid_timestamps,
            COUNT(*) FILTER (
                WHERE consumption_kwh = 0
            ) AS zero_consumption,
            COUNT(*) FILTER (
                WHERE consumption_kwh < 0
            ) AS negative_consumption,
            COUNT(*) FILTER (
                WHERE NOT ISFINITE(consumption_kwh)
            ) AS non_finite_consumption,
            MIN(consumption_kwh) FILTER (
                WHERE ISFINITE(consumption_kwh)
            ) AS minimum_consumption,
            MAX(consumption_kwh) FILTER (
                WHERE ISFINITE(consumption_kwh)
            ) AS maximum_consumption,
            AVG(consumption_kwh) FILTER (
                WHERE ISFINITE(consumption_kwh)
            ) AS average_consumption
        FROM dataset
    """)
    print("CSV files:", len(consumption_files()))
    print(result.T.to_string(header=False))


def run_duplicates():
    """Inspect duplicate timestamps in representative households."""
    df = query_consumption(DATASET + TRAINING_PERIOD + """
        SELECT * FROM training_period
        WHERE household_id IN (
            'MAC000002', 'MAC000006', 'MAC000008'
        )
        QUALIFY COUNT(*) OVER (
            PARTITION BY household_id, timestamp
        ) > 1
        ORDER BY household_id, timestamp, consumption_kwh
    """)
    print("Duplicate-related rows:", len(df))
    print(df.to_string(index=False))


def run_households():
    """Generate household eligibility statistics using training data."""
    df = query_consumption(DATASET + TRAINING_PERIOD + """
        SELECT
            household_id,
            MIN(tariff_type) AS tariff_type,
            COUNT(DISTINCT tariff_type) AS tariff_type_count,
            COUNT(*) AS total_records,
            COUNT(DISTINCT timestamp) AS unique_timestamps,
            COUNT(*) - COUNT(DISTINCT timestamp)
                AS duplicate_timestamp_records,
            COUNT(*) FILTER (
                WHERE consumption_kwh IS NULL
            ) AS missing_records,
            COUNT(*) FILTER (
                WHERE consumption_kwh = 0
            ) AS zero_records,
            COUNT(DISTINCT timestamp) FILTER (
                WHERE consumption_kwh >= 0
                  AND ISFINITE(consumption_kwh)
                  AND MINUTE(timestamp) % 30 = 0
                  AND timestamp = DATE_TRUNC('minute', timestamp)
            ) AS valid_intervals,
            MIN(timestamp) AS first_reading,
            MAX(timestamp) AS last_reading,
            AVG(consumption_kwh) AS average_consumption,
            MAX(consumption_kwh) AS maximum_consumption
        FROM training_period
        GROUP BY household_id
        ORDER BY valid_intervals DESC, household_id
    """)

    # Preserve the household selection input schema.
    df["missing_intervals"] = EXPECTED_INTERVALS - df["valid_intervals"]
    df["completeness_percentage"] = (
        df["valid_intervals"] / EXPECTED_INTERVALS * 100
    ).round(4)
    df["zero_percentage"] = (
        df["zero_records"] / df["total_records"] * 100
    ).round(4)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "household_summary.csv", index=False)

    display_summary("HOUSEHOLD QUALITY", {
        "Households": len(df),
        "Expected intervals": EXPECTED_INTERVALS,
        "Duplicate timestamps": (df["duplicate_timestamp_records"] > 0).sum(),
        "Multiple tariff types": (df["tariff_type_count"] > 1).sum(),
        "Complete households": (df["valid_intervals"] == EXPECTED_INTERVALS).sum(),
    })
    print(df["tariff_type"].value_counts())
    print(df.head(10).to_string(index=False))


def run_missing():
    """Measure missing readings and consecutive missing intervals."""
    df = pd.read_parquet(PROCESSED_DIR / "consumption_cleaned.parquet")
    df = df.sort_values(["household_id", "timestamp"]).reset_index(drop=True)
    df["is_missing"] = df["consumption_kwh"].isna()

    summary = df.groupby("household_id").agg(
        total_records=("consumption_kwh", "size"),
        missing_records=("is_missing", "sum"),
    )
    summary["missing_percentage"] = (
        summary["missing_records"] / summary["total_records"] * 100
    ).round(4)

    affected = summary[summary["missing_records"] > 0]
    print("Affected households:", len(affected))
    print(affected.sort_values("missing_records", ascending=False))

    # Identify contiguous missing intervals within each household.
    previous = df.groupby("household_id")["is_missing"].shift(fill_value=False)
    df["gap_id"] = (df["is_missing"] & ~previous).cumsum()

    gaps = df[df["is_missing"]].groupby(["household_id", "gap_id"]).agg(
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        missing_intervals=("timestamp", "size"),
    )
    gaps["duration_hours"] = gaps["missing_intervals"] * 0.5
    print("Total missing gaps:", len(gaps))
    print(gaps.nlargest(10, "missing_intervals"))

    # Check missing readings separately for chronological splits.
    periods = {
        "Training": (TRAIN_START, TRAIN_END),
        "Validation": (TRAIN_END, "2013-11-08"),
        "Testing": ("2013-11-08", "2014-01-01"),
    }
    for name, (start, end) in periods.items():
        mask = (df["timestamp"] >= start) & (df["timestamp"] < end)
        print(name, ":", df.loc[mask, "is_missing"].sum())


def run_tariffs():
    """Verify completeness of the historical tariff schedule."""
    df = pd.read_excel(RAW_DIR / "tariffs/Tariffs.xlsx")
    timestamps = pd.DatetimeIndex(df["TariffDateTime"])
    expected = pd.date_range(
        "2013-01-01", "2013-12-31 23:30:00", freq="30min"
    )

    display_summary("TARIFF QUALITY", {
        "Records": len(df),
        "Start": timestamps.min(),
        "End": timestamps.max(),
        "Levels": df["Tariff"].unique(),
        "Duplicate rows": df.duplicated().sum(),
        "Duplicate timestamps": timestamps.duplicated().sum(),
        "Missing timestamps": len(expected.difference(timestamps)),
        "Unexpected timestamps": len(timestamps.difference(expected)),
    })
    print(df["Tariff"].value_counts())
    print("Missing values:\n", df.isna().sum())


def save_figure(filename, title, xlabel, ylabel):
    """Save consistent figures for the coursework report."""
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300)
    plt.close()


def run_explore():
    """Analyse consumption patterns using training data only."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_DIR / "energy_dataset.parquet")
    df = df[
        (df["timestamp"] >= TRAIN_START)
        & (df["timestamp"] < TRAIN_END)
    ].copy()

    consumption = df["consumption_kwh"]
    hourly = df.groupby(df["timestamp"].dt.hour)["consumption_kwh"].mean()
    monthly = df.groupby(df["timestamp"].dt.month)["consumption_kwh"].mean()

    print("Training shape:", df.shape)
    print(consumption.describe())
    print("Zero readings:", (consumption == 0).sum())
    print("Hourly consumption:\n", hourly)
    print("Peak hour:", hourly.idxmax())
    print("Lowest hour:", hourly.idxmin())
    print("Monthly consumption:\n", monthly)
    print(df.groupby("tariff_type")["consumption_kwh"].agg(
        ["mean", "median", "min", "max"]
    ))

    # Retain the three existing exploratory analysis figures.
    plt.figure(figsize=(10, 5))
    hourly.plot(marker="o")
    plt.xticks(range(24))
    plt.grid(alpha=0.3)
    save_figure(
        "hourly_consumption.png",
        "Average Electricity Consumption by Hour",
        "Hour of Day (GMT)", "Mean Consumption (kWh per half hour)"
    )

    plt.figure(figsize=(10, 5))
    plt.hist(consumption, bins=100)
    save_figure(
        "consumption_distribution.png",
        "Electricity Consumption Distribution",
        "Consumption (kWh per half hour)", "Frequency"
    )

    plt.figure(figsize=(10, 5))
    monthly.plot(kind="bar")
    plt.xticks(rotation=0)
    save_figure(
        "monthly_consumption.png",
        "Average Monthly Electricity Consumption",
        "Month (September is partial)",
        "Mean Consumption (kWh per half hour)"
    )


def run_inspect():
    """Inspect raw consumption and tariff dataset structures."""
    files = consumption_files()
    tariff_files = sorted((RAW_DIR / "tariffs").rglob("*.xlsx"))

    print("Consumption files:", len(files))
    print("Tariff files:", len(tariff_files))

    with duckdb.connect() as connection:
        sample = connection.execute(
            "SELECT * FROM read_csv(?, header=true, all_varchar=true) LIMIT 10",
            [str(files[0])],
        ).df()
    print(files[0].name)
    print(sample.to_string(index=False))

    if tariff_files:
        with pd.ExcelFile(tariff_files[0], engine="openpyxl") as workbook:
            for sheet in workbook.sheet_names:
                df = pd.read_excel(workbook, sheet_name=sheet)
                print(sheet, df.shape)
                print(df.head(10).to_string(index=False))
                print(df.dtypes)
                print(df.isna().sum())


def main():
    stages = {
        "quality": run_quality,
        "duplicates": run_duplicates,
        "households": run_households,
        "missing": run_missing,
        "tariffs": run_tariffs,
        "explore": run_explore,
        "inspect": run_inspect,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[*stages, "all"])
    stage = parser.parse_args().stage

    for name, function in stages.items():
        if stage in (name, "all"):
            print(f"\nRunning {name} analysis")
            function()


if __name__ == "__main__":
    main()
