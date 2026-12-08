from pathlib import Path
import duckdb
import pandas as pd

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
CONSUMPTION_DIR = BASE_DIR / "data/raw/consumption"
TARIFF_DIR = BASE_DIR / "data/raw/tariffs"

# Identify CSV files
consumption_files = sorted(CONSUMPTION_DIR.rglob("*.csv"))
tariff_files = sorted(TARIFF_DIR.rglob("*.xlsx"))

print("Consumption files:", len(consumption_files))
print("Tariff files:", len(tariff_files))

# Connect to DuckDB
con = duckdb.connect()

# Inspect consumption data
if consumption_files:
    consumption = con.execute(
        """
        SELECT *
        FROM read_csv(?, header=true, all_varchar=true)
        LIMIT 10
        """,
        [str(consumption_files[0])]
    ).df()

    print("\nCONSUMPTION DATASET")
    print("File:", consumption_files[0].name)
    print("Columns:", consumption.columns.tolist())
    print(consumption.to_string(index=False))

# Inspect tariff Excel dataset
if tariff_files:
    print("\nTARIFF DATASET")
    print("File:", tariff_files[0].name)

    # Identify available Excel worksheets
    excel_file = pd.ExcelFile(
        tariff_files[0],
        engine="openpyxl"
    )

    print("Worksheets:", excel_file.sheet_names)

    # Inspect each worksheet
    for sheet in excel_file.sheet_names:
        tariffs = pd.read_excel(
            excel_file,
            sheet_name=sheet
        )

        print("\nWorksheet:", sheet)
        print("Dataset shape:", tariffs.shape)
        print("Columns:", tariffs.columns.tolist())

        print("\nSample records:")
        print(tariffs.head(10).to_string(index=False))

        print("\nData types:")
        print(tariffs.dtypes)

        print("\nMissing values:")
        print(tariffs.isnull().sum())

    excel_file.close()

con.close()