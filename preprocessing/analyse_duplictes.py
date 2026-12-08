from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/raw/consumption"

csv_files = sorted(DATA_DIR.rglob("*.csv"))

con = duckdb.connect()

query = """
WITH dataset AS (
    SELECT
        TRIM("LCLid") AS household_id,
        TRIM("stdorToU") AS tariff_type,
        "DateTime" AS original_timestamp,

        TRY_CAST("DateTime" AS TIMESTAMP)
            AS timestamp,

        TRY_CAST(
            TRIM("KWH/hh (per half hour)") AS DOUBLE
        ) AS consumption_kwh

    FROM read_csv(
        ?,
        header = true,
        all_varchar = true
    )

    WHERE TRIM("LCLid") IN (
        'MAC000002',
        'MAC000006',
        'MAC000008'
    )
),

training_period AS (
    SELECT *
    FROM dataset

    WHERE timestamp >= TIMESTAMP '2013-01-01'
      AND timestamp < TIMESTAMP '2013-09-14'
)

SELECT *
FROM training_period

QUALIFY COUNT(*) OVER (
    PARTITION BY household_id, timestamp
) > 1

ORDER BY household_id, timestamp, consumption_kwh
"""

df = con.execute(
    query,
    [[str(file) for file in csv_files]]
).df()

print("DUPLICATE TIMESTAMP ANALYSIS")
print("=" * 60)

print("\nDuplicate-related rows:", len(df))

print("\nDuplicate records:")
print(df.to_string(index=False))

con.close()