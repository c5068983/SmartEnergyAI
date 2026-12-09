import numpy as np

from services.household_service import (
    forecast_household,
    get_actual_consumption,
    get_available_dates
)

from services.tariff_service import get_tariff_schedule


WINDOW_SIZE = 48


# ==================================================
# 1. VALIDATE INPUT VALUES
# ==================================================

def validate_values(values, name):
    """
    Validate 48 consumption readings or tariff prices.
    """

    values = np.asarray(values, dtype=np.float64)

    if values.shape != (WINDOW_SIZE,):

        raise ValueError(
            f"{name} must contain exactly 48 values."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            f"{name} contains invalid values."
        )

    if np.any(values < 0):

        raise ValueError(
            f"{name} cannot contain negative values."
        )

    return values


# ==================================================
# 2. CALCULATE INTERVAL COSTS
# ==================================================

def calculate_interval_costs(consumption, prices):
    """
    Calculate electricity charges for each
    half-hour interval.
    """

    consumption = validate_values(
        consumption, "Consumption"
    )

    prices = validate_values(
        prices, "Tariff prices"
    )

    return consumption * prices


# ==================================================
# 3. SUMMARISE ELECTRICITY COSTS
# ==================================================

def summarise_costs(costs, consumption):

    total_cost = float(costs.sum())

    total_consumption = float(
        consumption.sum()
    )

    highest_cost_interval = int(
        np.argmax(costs)
    )

    lowest_cost_interval = int(
        np.argmin(costs)
    )

    return {

        "total_cost_gbp": total_cost,

        "total_cost_pence": total_cost * 100,

        "average_interval_cost_gbp": float(
            costs.mean()
        ),

        "maximum_interval_cost_gbp": float(
            costs.max()
        ),

        "minimum_interval_cost_gbp": float(
            costs.min()
        ),

        "highest_cost_interval": highest_cost_interval,

        "lowest_cost_interval": lowest_cost_interval,

        "total_consumption_kwh": total_consumption,

        "effective_price_gbp_per_kwh": (
            total_cost / total_consumption
            if total_consumption > 0
            else None
        )

    }


# ==================================================
# 4. CALCULATE COSTS BY TARIFF LEVEL
# ==================================================

def calculate_tariff_breakdown(
    consumption,
    costs,
    tariff_intervals
):

    breakdown = {}

    for index, interval in enumerate(tariff_intervals):

        level = interval["tariff_level"]

        if level not in breakdown:

            breakdown[level] = {

                "number_of_intervals": 0,

                "consumption_kwh": 0.0,

                "cost_gbp": 0.0

            }

        breakdown[level]["number_of_intervals"] += 1

        breakdown[level]["consumption_kwh"] += float(
            consumption[index]
        )

        breakdown[level]["cost_gbp"] += float(
            costs[index]
        )

    return breakdown


# ==================================================
# 5. CREATE STANDARDISED COST RESPONSE
# ==================================================

def create_cost_response(consumption, tariff):

    consumption = validate_values(
        consumption, "Consumption"
    )

    prices = validate_values(
        tariff["prices"], "Tariff prices"
    )

    costs = calculate_interval_costs(
        consumption,
        prices
    )

    intervals = []

    for index, tariff_interval in enumerate(
        tariff["intervals"]
    ):

        intervals.append({

            "interval": index,

            "time": tariff_interval["time"],

            "tariff_level": tariff_interval[
                "tariff_level"
            ],

            "consumption_kwh": float(
                consumption[index]
            ),

            "price_gbp_per_kwh": float(
                prices[index]
            ),

            "cost_gbp": float(costs[index]),

            "cost_pence": float(costs[index] * 100)

        })

    return {

        "summary": summarise_costs(
            costs, consumption
        ),

        "tariff_breakdown": calculate_tariff_breakdown(
            consumption,
            costs,
            tariff["intervals"]
        ),

        "intervals": intervals

    }


# ==================================================
# 6. COMMON HOUSEHOLD COST INTERFACE
# ==================================================

def estimate_household_cost(
    household_id,
    forecast_date,
    model="cnn",
    split="test"
):
    """
    Generate predicted daily electricity costs
    for the selected household and forecasting model.
    """

    forecast = forecast_household(
        household_id,
        forecast_date,
        model=model,
        split=split
    )

    tariff = get_tariff_schedule(
        household_id,
        forecast_date,
        split=split
    )

    cost_estimates = {}

    for model_name, result in forecast["forecasts"].items():

        forecast_times = [
            interval["time"]
            for interval in result["intervals"]
        ]

        tariff_times = [
            interval["time"]
            for interval in tariff["intervals"]
        ]

        if forecast_times != tariff_times:

            raise RuntimeError(
                "Forecast and tariff timestamps do not match."
            )

        costs = create_cost_response(

            result["predictions"],

            tariff

        )

        costs["model_name"] = result["model_name"]

        cost_estimates[model_name] = costs

    return {

        "status": "success",

        "household_id": household_id,

        "forecast_date": forecast_date,

        "dataset_split": split,

        "selected_model": model,

        "tariff_type": tariff["tariff_type"],

        "currency": "GBP",

        "time_zone": "GMT",

        "includes_standing_charge": False,

        "tariff_summary": tariff["summary"],

        "cost_estimates": cost_estimates

    }


# ==================================================
# 7. ACTUAL COST FOR HISTORICAL EVALUATION
# ==================================================

def get_actual_cost(
    household_id,
    forecast_date,
    split="test"
):
    """
    Calculate actual historical electricity costs.

    This function is for retrospective evaluation,
    not forecasting or recommendation generation.
    """

    actual = get_actual_consumption(
        household_id,
        forecast_date,
        split
    )

    tariff = get_tariff_schedule(
        household_id,
        forecast_date,
        split
    )

    return create_cost_response(

        actual["actual_consumption"],

        tariff

    )


# ==================================================
# 8. LOCAL TESTING
# ==================================================

def test_household(household_id, forecast_date):

    result = estimate_household_cost(

        household_id,

        forecast_date,

        model="both",

        split="test"

    )

    actual = get_actual_cost(
        household_id,
        forecast_date
    )

    actual_total = actual["summary"]["total_cost_gbp"]

    print("\nHOUSEHOLD COST ESTIMATION")
    print("=" * 70)

    print("Household:", household_id)
    print("Forecast date:", forecast_date)
    print("Tariff type:", result["tariff_type"])

    print(
        "Price variation:",
        result["tariff_summary"]["has_price_variation"]
    )

    print(f"Actual daily cost: £{actual_total:.4f}")

    for model_name, estimate in result["cost_estimates"].items():

        summary = estimate["summary"]

        predicted_total = summary["total_cost_gbp"]

        print("\nMODEL:", estimate["model_name"])
        print("-" * 70)

        print(
            "Predicted consumption:",
            round(summary["total_consumption_kwh"], 4),
            "kWh"
        )

        print(
            f"Predicted daily cost: £{predicted_total:.4f}"
        )

        print(
            f"Absolute cost error: "
            f"£{abs(predicted_total - actual_total):.4f}"
        )

        highest = summary["highest_cost_interval"]

        print(
            "Highest cost interval:",
            estimate["intervals"][highest]["time"]
        )

        print("\nTariff breakdown:")

        for level, details in estimate["tariff_breakdown"].items():

            print(

                level,

                "| Intervals:", details["number_of_intervals"],

                "| Energy:", round(details["consumption_kwh"], 4),

                "| Cost: £", round(details["cost_gbp"], 4)

            )


if __name__ == "__main__":

    print("SMARTENERGYAI COST SERVICE")
    print("=" * 70)

    # Test Time-of-Use household
    test_household(
        "MAC000048",
        "2013-11-08"
    )

    # Test Standard tariff household
    test_household(
        "MAC000260",
        "2013-11-08"
    )

    # Find a Time-of-Use date with varying prices
    dates = get_available_dates(
        "MAC000048",
        split="test"
    )

    varying_date = None

    for forecast_date in dates["available_dates"]:

        tariff = get_tariff_schedule(
            "MAC000048",
            forecast_date
        )

        if tariff["summary"]["has_price_variation"]:

            varying_date = forecast_date
            break

    if varying_date is not None:

        print("\nVARIABLE TARIFF TEST")

        test_household(
            "MAC000048",
            varying_date
        )

    else:

        print(
            "\nNo variable tariff date found "
            "for this household in the test split."
        )

    print("\nCost service completed successfully.")