from pathlib import Path
from functools import lru_cache
from datetime import date

import numpy as np

from services.forecasting_service import forecast_consumption


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"

SUPPORTED_SPLITS = (
    "train",
    "validation",
    "test"
)


# ==================================================
# 1. LOAD FORECASTING DATA
# ==================================================

@lru_cache(maxsize=3)
def load_dataset(split="test"):
    """
    Load and cache the selected forecasting dataset.
    """

    if split not in SUPPORTED_SPLITS:

        raise ValueError(
            f"Unsupported dataset split: {split}"
        )

    file_path = DATA_DIR / f"{split}_windows.npz"

    with np.load(file_path) as data:

        dataset = {

            "X": data["X"],

            "y": data["y"],

            "household_ids": data["household_id"],

            "forecast_starts": data["forecast_start"]

        }

    return dataset


# ==================================================
# 2. GET AVAILABLE HOUSEHOLDS
# ==================================================

def get_households(split="test"):
    """
    Return households with valid forecasting samples
    in the selected dataset.
    """

    dataset = load_dataset(split)

    households, counts = np.unique(

        dataset["household_ids"],

        return_counts=True
    )

    return {

        "split": split,

        "total_households": len(households),

        "households": [

            {
                "household_id": str(household),

                "available_days": int(count)
            }

            for household, count in zip(
                households, counts
            )

        ]

    }


# ==================================================
# 3. GET AVAILABLE FORECASTING DATES
# ==================================================

def get_available_dates(household_id, split="test"):
    """
    Return all dates for which a household has
    valid forecasting windows.
    """

    dataset = load_dataset(split)

    mask = (
        dataset["household_ids"] == household_id
    )

    if not mask.any():

        raise ValueError(
            f"Household {household_id} is not "
            f"available in the {split} dataset."
        )

    dates = dataset["forecast_starts"][mask]

    dates = np.unique(
        dates.astype("datetime64[D]")
    )

    return {

        "household_id": household_id,

        "split": split,

        "total_available_days": len(dates),

        "available_dates": [

            str(value) for value in dates

        ]

    }


# ==================================================
# 4. FIND A FORECASTING SAMPLE
# ==================================================

def find_sample(household_id, forecast_date, split="test"):
    """
    Find the exact sample corresponding to a
    household and forecasting date.
    """

    dataset = load_dataset(split)

    try:

        parsed_date = date.fromisoformat(
            forecast_date
        )

        target_date = np.datetime64(
            parsed_date.isoformat(), "D"
        )

    except (TypeError, ValueError) as error:

        raise ValueError(
            "Forecast date must use YYYY-MM-DD format."
        ) from error

    household_mask = (

        dataset["household_ids"] == household_id

    )

    date_mask = (

        dataset["forecast_starts"]
        .astype("datetime64[D]") == target_date

    )

    matches = np.flatnonzero(
        household_mask & date_mask
    )

    if len(matches) == 0:

        raise ValueError(
            f"No valid forecasting window for "
            f"{household_id} on {forecast_date}."
        )

    if len(matches) > 1:

        raise RuntimeError(
            "Duplicate forecasting windows detected."
        )

    return int(matches[0])


# ==================================================
# 5. GET HOUSEHOLD HISTORY
# ==================================================

def get_household_history(
    household_id,
    forecast_date,
    split="test"
):
    """
    Retrieve the previous 48 half-hour readings
    required for forecasting.
    """

    dataset = load_dataset(split)

    index = find_sample(
        household_id,
        forecast_date,
        split
    )

    history = dataset["X"][index]

    forecast_start = dataset[
        "forecast_starts"
    ][index]

    return {

        "household_id": household_id,

        "forecast_date": forecast_date,

        "forecast_start": str(forecast_start),

        "split": split,

        "number_of_readings": len(history),

        "history": history.tolist(),

        "previous_day_consumption_kwh": float(
            history.sum(dtype=np.float64)
        )

    }


# ==================================================
# 6. GET ACTUAL CONSUMPTION
# ==================================================

def get_actual_consumption(
    household_id,
    forecast_date,
    split="test"
):
    """
    Retrieve actual future consumption for
    retrospective evaluation only.

    Actual values must not be supplied to
    forecasting models or recommendation rules.
    """

    dataset = load_dataset(split)

    index = find_sample(
        household_id,
        forecast_date,
        split
    )

    actual = dataset["y"][index]

    return {

        "household_id": household_id,

        "forecast_date": forecast_date,

        "actual_consumption": actual.tolist(),

        "actual_total_kwh": float(
            actual.sum(dtype=np.float64)
        )

    }


# ==================================================
# 7. GENERATE HOUSEHOLD FORECAST
# ==================================================

def forecast_household(
    household_id,
    forecast_date,
    model="cnn",
    split="test"
):
    """
    Connect household data retrieval with the
    common forecasting interface.
    """

    household = get_household_history(
        household_id,
        forecast_date,
        split
    )

    result = forecast_consumption(

        household["history"],

        model=model

    )

    result["household_id"] = household_id

    result["forecast_date"] = forecast_date

    result["forecast_start"] = household[
        "forecast_start"
    ]

    result["dataset_split"] = split

    return result


# ==================================================
# 8. LOCAL TESTING
# ==================================================

if __name__ == "__main__":

    print("SMARTENERGYAI HOUSEHOLD SERVICE")
    print("=" * 70)

    split = "test"

    households = get_households(split)

    print(
        "Available households:",
        households["total_households"]
    )

    print("\nFirst five households:")

    for household in households["households"][:5]:

        print(

            household["household_id"],

            "-",

            household["available_days"],

            "available days"

        )

    selected_household = households[
        "households"
    ][0]["household_id"]

    dates = get_available_dates(
        selected_household,
        split
    )

    selected_date = dates["available_dates"][0]

    print("\nSELECTED HOUSEHOLD")
    print("=" * 70)

    print("Household:", selected_household)

    print(
        "Available forecasting days:",
        dates["total_available_days"]
    )

    print(
        "First available date:",
        dates["available_dates"][0]
    )

    print(
        "Last available date:",
        dates["available_dates"][-1]
    )

    print("Selected date:", selected_date)

    result = forecast_household(

        selected_household,

        selected_date,

        model="both",

        split=split

    )

    actual = get_actual_consumption(

        selected_household,

        selected_date,

        split

    )

    print("\nHOUSEHOLD FORECAST")
    print("=" * 70)

    print(
        "Previous day consumption:",
        round(
            result["previous_day_consumption_kwh"],
            4
        ),
        "kWh"
    )

    print(
        "Actual daily consumption:",
        round(actual["actual_total_kwh"], 4),
        "kWh"
    )

    for forecast in result["forecasts"].values():

        print(

            forecast["model_name"],

            ":",

            round(
                forecast["summary"][
                    "total_consumption_kwh"
                ],
                4
            ),

            "kWh"

        )

    print("\nHousehold service completed successfully.")