from pathlib import Path
from functools import lru_cache
from datetime import date

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

SPLIT_DIR = BASE_DIR / "data/splits"

WINDOW_SIZE = 48

SUPPORTED_SPLITS = (
    "train",
    "validation",
    "test"
)


# ==================================================
# 1. LOAD TARIFF DATA
# ==================================================

@lru_cache(maxsize=3)
def load_tariff_data(split="test"):
    """
    Load and cache historical tariff information.
    Only tariff-related columns are loaded.
    """

    if split not in SUPPORTED_SPLITS:

        raise ValueError(
            f"Unsupported dataset split: {split}"
        )

    file_path = SPLIT_DIR / f"{split}.parquet"

    # Support an alternative validation filename
    if split == "validation" and not file_path.exists():

        file_path = SPLIT_DIR / "val.parquet"

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = pd.read_parquet(

        file_path,

        columns=[
            "household_id",
            "timestamp",
            "tariff_type",
            "tariff_level",
            "price_gbp_per_kwh"
        ]

    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"]
    )

    return data


# ==================================================
# 2. VALIDATE FORECAST DATE
# ==================================================

def validate_forecast_date(forecast_date):

    try:

        parsed_date = date.fromisoformat(
            forecast_date
        )

        if parsed_date.isoformat() != forecast_date:

            raise ValueError("Invalid date format.")

    except (TypeError, ValueError) as error:

        raise ValueError(
            "Forecast date must use YYYY-MM-DD format."
        ) from error

    return pd.Timestamp(parsed_date)


# ==================================================
# 3. RETRIEVE DAILY TARIFF SCHEDULE
# ==================================================

def get_daily_tariff_data(
    household_id,
    forecast_date,
    split="test"
):
    """
    Retrieve the 48 electricity prices applicable
    to a household on the selected forecast date.
    """

    data = load_tariff_data(split)

    start = validate_forecast_date(
        forecast_date
    )

    end = start + pd.Timedelta(days=1)

    mask = (

        (data["household_id"] == household_id)

        & (data["timestamp"] >= start)

        & (data["timestamp"] < end)

    )

    daily = data.loc[mask].copy()

    daily = daily.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if len(daily) != WINDOW_SIZE:

        raise ValueError(
            f"Expected 48 tariff intervals, "
            f"but found {len(daily)} for "
            f"{household_id} on {forecast_date}."
        )

    # Verify exact half-hour timestamp alignment
    expected_timestamps = pd.date_range(

        start=start,

        periods=WINDOW_SIZE,

        freq="30min"

    )

    # Verify exact half-hour timestamp alignment.
    actual_timestamps = daily["timestamp"].to_numpy(
        dtype="datetime64[us]"
    )

    expected_values = expected_timestamps.to_numpy(
        dtype="datetime64[us]"
    )

    if not np.array_equal(
            actual_timestamps,
            expected_values
    ):
        raise ValueError(
            "Invalid tariff timestamp alignment. "
            "Duplicate, missing or misaligned "
            "half-hour intervals detected."
        )

    prices = daily[
        "price_gbp_per_kwh"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(prices).all():

        raise ValueError(
            "Invalid electricity tariff prices."
        )

    if np.any(prices < 0):

        raise ValueError(
            "Negative prices are not supported "
            "by this historical tariff service."
        )

    if daily["tariff_type"].isna().any():

        raise ValueError("Missing tariff type.")

    if daily["tariff_type"].nunique() != 1:

        raise ValueError(
            "Inconsistent household tariff type."
        )

    if daily["tariff_level"].isna().any():

        raise ValueError("Missing tariff level.")

    return daily


# ==================================================
# 4. SUMMARISE TARIFF PRICES
# ==================================================

def summarise_tariff(prices):

    minimum_price = float(prices.min())

    maximum_price = float(prices.max())

    cheapest_intervals = np.flatnonzero(

        np.isclose(prices, minimum_price)

    )

    expensive_intervals = np.flatnonzero(

        np.isclose(prices, maximum_price)

    )

    has_price_variation = not np.isclose(

        minimum_price,

        maximum_price

    )

    return {

        "minimum_price_gbp_per_kwh": minimum_price,

        "maximum_price_gbp_per_kwh": maximum_price,

        "average_price_gbp_per_kwh": float(
            prices.mean()
        ),

        "price_difference_gbp_per_kwh": (
            maximum_price - minimum_price
        ),

        "has_price_variation": bool(
            has_price_variation
        ),

        "cheapest_intervals": (
            cheapest_intervals.tolist()
        ),

        "most_expensive_intervals": (
            expensive_intervals.tolist()
            if has_price_variation
            else []
        )

    }


# ==================================================
# 5. COMMON TARIFF SERVICE INTERFACE
# ==================================================

def get_tariff_schedule(
    household_id,
    forecast_date,
    split="test"
):
    """
    Return a JSON-compatible daily electricity
    tariff schedule containing 48 intervals.
    """

    daily = get_daily_tariff_data(

        household_id,

        forecast_date,

        split

    )

    prices = daily[
        "price_gbp_per_kwh"
    ].to_numpy(dtype=np.float64)

    intervals = []

    for index, row in daily.iterrows():

        price = float(
            row["price_gbp_per_kwh"]
        )

        intervals.append({

            "interval": int(index),

            "time": row[
                "timestamp"
            ].strftime("%H:%M"),

            "tariff_level": str(
                row["tariff_level"]
            ),

            "price_gbp_per_kwh": price,

            "price_pence_per_kwh": price * 100

        })

    return {

        "status": "success",

        "household_id": household_id,

        "forecast_date": forecast_date,

        "dataset_split": split,

        "tariff_type": str(
            daily["tariff_type"].iloc[0]
        ),

        "currency": "GBP",

        "time_zone": "GMT",

        "interval_minutes": 30,

        "number_of_intervals": len(intervals),

        "prices": prices.tolist(),

        "intervals": intervals,

        "summary": summarise_tariff(prices)

    }


# ==================================================
# 6. LOCAL TESTING
# ==================================================

if __name__ == "__main__":

    from services.household_service import (
        get_households,
        get_available_dates
    )

    print("SMARTENERGYAI TARIFF SERVICE")
    print("=" * 70)

    split = "test"

    households = get_households(split)

    tested_tariffs = set()

    # Automatically test one household
    # from each available tariff category
    for household in households["households"]:

        household_id = household["household_id"]

        dates = get_available_dates(
            household_id,
            split
        )

        forecast_date = dates[
            "available_dates"
        ][0]

        result = get_tariff_schedule(

            household_id,

            forecast_date,

            split

        )

        tariff_type = result["tariff_type"]

        if tariff_type in tested_tariffs:

            continue

        tested_tariffs.add(tariff_type)

        summary = result["summary"]

        print("\nHOUSEHOLD TARIFF INFORMATION")
        print("-" * 70)

        print("Household:", household_id)
        print("Forecast date:", forecast_date)
        print("Tariff type:", tariff_type)

        print(
            "Tariff intervals:",
            result["number_of_intervals"]
        )

        print(
            "Minimum price:",
            round(
                summary[
                    "minimum_price_gbp_per_kwh"
                ] * 100, 4
            ),
            "p/kWh"
        )

        print(
            "Maximum price:",
            round(
                summary[
                    "maximum_price_gbp_per_kwh"
                ] * 100, 4
            ),
            "p/kWh"
        )

        print(
            "Price variation:",
            summary["has_price_variation"]
        )

        print(
            "Cheapest intervals:",
            len(summary["cheapest_intervals"])
        )

        print("\nFirst five tariff intervals:")

        for interval in result["intervals"][:5]:

            print(

                interval["time"],

                interval["tariff_level"],

                round(
                    interval["price_pence_per_kwh"],
                    4
                ),

                "p/kWh"

            )

        if {"Std", "ToU"}.issubset(tested_tariffs):

            break

    print("\nTariff categories tested:", tested_tariffs)

    print("\nTariff service completed successfully.")