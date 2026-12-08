from pathlib import Path
import duckdb
import time

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/raw/consumption"

OUTPUT_FILE = (
    BASE_DIR / "data/processed/household_summary.csv"
)

csv_files = sorted(DATA_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found.")

print("Starting household analysis...", flush=True)

start_time = time.time()

con = duckdb.connect()

query = """
WITH dataset AS (
    SELECT
        TRIM("LCLid") AS household_id,
        TRIM("stdorToU") AS tariff_type,
        TRY_CAST("DateTime" AS TIMESTAMP) AS timestamp,
        TRY_CAST(
            TRIM("KWH/hh (per half hour)") AS DOUBLE
        ) AS consumption_kwh

    FROM read_csv(
        ?,
        header = true,
        all_varchar = true
    )
),

training_period AS (
    SELECT *
    FROM dataset
    WHERE timestamp >= TIMESTAMP '2013-01-01'
      AND timestamp < TIMESTAMP '2013-09-14'
)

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
"""

df = con.execute(
    query,
    [[str(file) for file in csv_files]]
).df()

# Expected half-hour intervals in the training period
EXPECTED_INTERVALS = 256 * 48

df["missing_intervals"] = (
    EXPECTED_INTERVALS - df["valid_intervals"]
)

df["completeness_percentage"] = (
    df["valid_intervals"] / EXPECTED_INTERVALS * 100
).round(4)

df["zero_percentage"] = (
    df["zero_records"] / df["total_records"] * 100
).round(4)

# Export household analysis
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

print("\nHOUSEHOLD DATA QUALITY REPORT")
print("=" * 60)

print("Total households:", len(df))
print("Expected intervals:", EXPECTED_INTERVALS)

print("\nTariff distribution:")
print(df["tariff_type"].value_counts())

print("\nHouseholds with duplicate timestamps:")
print((df["duplicate_timestamp_records"] > 0).sum())

print("\nHouseholds with multiple tariff types:")
print((df["tariff_type_count"] > 1).sum())

print("\nHouseholds with 100% valid interval coverage:")
print((df["valid_intervals"] == EXPECTED_INTERVALS).sum())

print("\nTop 10 households:")
print(df.head(10).to_string(index=False))

print("\nSaved to:", OUTPUT_FILE)

print(
    "Execution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

con.close()