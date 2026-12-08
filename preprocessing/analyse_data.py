from pathlib import Path
import duckdb
import time

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Consumption dataset directory
DATA_DIR = BASE_DIR / "data/raw/consumption"

# Identify all CSV files
csv_files = sorted(DATA_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found.")

print("Total CSV files:", len(csv_files))
print("Starting consumption data analysis...", flush=True)

start_time = time.time()

# Create DuckDB connection
con = duckdb.connect()

# Analyse all CSV files
query = """
WITH dataset AS (
    SELECT
        TRIM("LCLid") AS household_id,

        TRIM("stdorToU") AS tariff_type,

        TRY_CAST(
            TRIM("DateTime") AS TIMESTAMP
        ) AS timestamp,

        TRY_CAST(
            TRIM("KWH/hh (per half hour)") AS DOUBLE
        ) AS consumption_kwh

    FROM read_csv(
        ?,
        header = true,
        all_varchar = true
    )
)

SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT household_id)
        AS total_households,

    MIN(timestamp) AS start_date,

    MAX(timestamp) AS end_date,

    COUNT(*) FILTER (
        WHERE household_id IS NULL
        OR household_id = ''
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
"""

# Execute query across all files
result = con.execute(
    query,
    [[str(file) for file in csv_files]]
).df()

# Display results
print("\nCONSUMPTION DATA QUALITY REPORT")
print("=" * 60)

print(result.T.to_string(header=False))

print("=" * 60)

print(
    "\nExecution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

# Close connection
con.close()