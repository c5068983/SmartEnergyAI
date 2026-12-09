import math

import numpy as np

from services.tariff_service import get_tariff_schedule


WINDOW_SIZE = 48


# ==================================================
# 1. CONVERT INTERVAL INDEX TO TIME
# ==================================================

def interval_to_time(interval):

    if interval == 48:
        return "24:00"

    hour = interval // 2
    minute = (interval % 2) * 30

    return f"{hour:02d}:{minute:02d}"


# ==================================================
# 2. VALIDATE APPLIANCE REQUIREMENTS
# ==================================================

def validate_appliance(
    appliance_name,
    energy_kwh,
    duration_intervals,
    original_start,
    earliest_start,
    latest_finish
):

    if not isinstance(appliance_name, str):

        raise ValueError(
            "Appliance name must be a string."
        )

    if not appliance_name.strip():

        raise ValueError(
            "Appliance name cannot be empty."
        )

    energy_kwh = float(energy_kwh)

    if not math.isfinite(energy_kwh) or energy_kwh <= 0:

        raise ValueError(
            "Appliance energy must be positive and finite."
        )

    integer_values = [
        duration_intervals,
        original_start,
        earliest_start,
        latest_finish
    ]

    if any(
        type(value) is not int
        for value in integer_values
    ):

        raise ValueError(
            "Scheduling intervals must be integers."
        )

    if not 1 <= duration_intervals <= WINDOW_SIZE:

        raise ValueError(
            "Invalid appliance duration."
        )

    if not 0 <= earliest_start < latest_finish <= WINDOW_SIZE:

        raise ValueError(
            "Invalid permitted operating hours."
        )

    if original_start < earliest_start:

        raise ValueError(
            "Original start is outside permitted hours."
        )

    if original_start + duration_intervals > latest_finish:

        raise ValueError(
            "Original appliance cycle exceeds permitted hours."
        )

    return energy_kwh


# ==================================================
# 3. CALCULATE APPLIANCE OPERATING COST
# ==================================================

def calculate_appliance_cost(
    prices,
    start_interval,
    duration_intervals,
    energy_kwh
):
    """
    Assume appliance energy is distributed uniformly
    throughout its operating cycle.
    """

    energy_per_interval = (
        energy_kwh / duration_intervals
    )

    end_interval = (
        start_interval + duration_intervals
    )

    selected_prices = prices[
        start_interval:end_interval
    ]

    return float(
        np.sum(
            selected_prices * energy_per_interval
        )
    )


# ==================================================
# 4. FORMAT AN APPLIANCE SCHEDULE
# ==================================================

def create_schedule(
    start_interval,
    duration_intervals,
    cost
):

    end_interval = (
        start_interval + duration_intervals
    )

    return {

        "start_interval": start_interval,

        "end_interval": end_interval,

        "start_time": interval_to_time(
            start_interval
        ),

        "end_time": interval_to_time(
            end_interval
        ),

        "duration_minutes": (
            duration_intervals * 30
        ),

        "cost_gbp": float(cost)

    }


# ==================================================
# 5. FIND THE CHEAPEST FEASIBLE SCHEDULE
# ==================================================

def optimise_appliance_schedule(
    household_id,
    forecast_date,
    appliance_name,
    energy_kwh,
    duration_intervals,
    original_start,
    earliest_start=0,
    latest_finish=48,
    split="test"
):
    """
    Find the cheapest uninterrupted appliance cycle
    within the user's permitted operating hours.

    All interval indices are based on midnight GMT.
    """

    energy_kwh = validate_appliance(
        appliance_name,
        energy_kwh,
        duration_intervals,
        original_start,
        earliest_start,
        latest_finish
    )

    tariff = get_tariff_schedule(
        household_id,
        forecast_date,
        split=split
    )

    prices = np.asarray(
        tariff["prices"],
        dtype=np.float64
    )

    if prices.shape != (WINDOW_SIZE,):

        raise ValueError(
            "Exactly 48 tariff prices are required."
        )

    if (
        not np.isfinite(prices).all()
        or np.any(prices < 0)
    ):

        raise ValueError(
            "Invalid tariff prices."
        )

    # Original operating cost
    original_cost = calculate_appliance_cost(
        prices,
        original_start,
        duration_intervals,
        energy_kwh
    )

    candidates = []

    # Evaluate all feasible consecutive intervals
    last_possible_start = (
        latest_finish - duration_intervals
    )

    for start in range(
        earliest_start,
        last_possible_start + 1
    ):

        cost = calculate_appliance_cost(
            prices,
            start,
            duration_intervals,
            energy_kwh
        )

        candidates.append({

            "start_interval": start,

            "cost_gbp": cost

        })

    # Select minimum cost.
    # Prefer the smallest schedule change on ties.
    best = min(

        candidates,

        key=lambda candidate: (

            candidate["cost_gbp"],

            abs(
                candidate["start_interval"]
                - original_start
            ),

            candidate["start_interval"]

        )

    )

    savings = original_cost - best["cost_gbp"]

    has_savings = savings > 1e-9

    # Keep the original schedule if no meaningful
    # saving is available.
    if not has_savings:

        best = {

            "start_interval": original_start,

            "cost_gbp": original_cost

        }

        savings = 0.0

    savings_percent = (

        savings / original_cost * 100

        if original_cost > 0

        else 0.0

    )

    return {

        "status": "success",

        "household_id": household_id,

        "forecast_date": forecast_date,

        "dataset_split": split,

        "tariff_type": tariff["tariff_type"],

        "appliance_name": appliance_name,

        "energy_kwh": energy_kwh,

        "duration_minutes": duration_intervals * 30,

        "time_zone": "GMT",

        "permitted_operating_hours": {

            "earliest_start": interval_to_time(
                earliest_start
            ),

            "latest_finish": interval_to_time(
                latest_finish
            )

        },

        "original_schedule": create_schedule(
            original_start,
            duration_intervals,
            original_cost
        ),

        "optimised_schedule": create_schedule(
            best["start_interval"],
            duration_intervals,
            best["cost_gbp"]
        ),

        "evaluated_schedules": len(candidates),

        "potential_saving_gbp": float(savings),

        "potential_saving_pence": float(
            savings * 100
        ),

        "potential_saving_percent": float(
            savings_percent
        ),

        "feasible_alternative_schedule": bool(
            has_savings
        ),

        "assumption": (
            "Uniform appliance energy consumption "
            "throughout an uninterrupted cycle."
        )

    }


# ==================================================
# 6. PRINT SCHEDULING RESULTS
# ==================================================

def print_schedule(result):

    print("\nAPPLIANCE SCHEDULING RESULT")
    print("=" * 70)

    print("Household:", result["household_id"])
    print("Date:", result["forecast_date"])
    print("Tariff:", result["tariff_type"])
    print("Appliance:", result["appliance_name"])
    print("Energy:", result["energy_kwh"], "kWh")
    print("Duration:", result["duration_minutes"], "minutes")

    original = result["original_schedule"]
    optimised = result["optimised_schedule"]

    print("\nORIGINAL SCHEDULE")
    print("-" * 70)

    print(
        "Operating time:",
        original["start_time"],
        "-",
        original["end_time"]
    )

    print(
        f"Original cost: £{original['cost_gbp']:.4f}"
    )

    print("\nOPTIMISED SCHEDULE")
    print("-" * 70)

    print(
        "Operating time:",
        optimised["start_time"],
        "-",
        optimised["end_time"]
    )

    print(
        f"Optimised cost: £{optimised['cost_gbp']:.4f}"
    )

    print(
        "\nEvaluated schedules:",
        result["evaluated_schedules"]
    )

    print(
        f"Potential saving: "
        f"£{result['potential_saving_gbp']:.4f}"
    )

    print(
        f"Saving percentage: "
        f"{result['potential_saving_percent']:.2f}%"
    )

    print(
        "Feasible cheaper alternative:",
        result["feasible_alternative_schedule"]
    )


# ==================================================
# 7. LOCAL TESTING
# ==================================================

if __name__ == "__main__":

    print("SMARTENERGYAI APPLIANCE SCHEDULING")
    print("=" * 70)

    # ==============================================
    # SCENARIO 1: VARIABLE TIME-OF-USE TARIFF
    # ==============================================

    tariff = get_tariff_schedule(
        "MAC000048",
        "2013-11-14"
    )

    prices = np.asarray(tariff["prices"])

    # For demonstration, select an expensive
    # original one-hour operating period.
    original_start = int(
        np.argmax(prices[:-1] + prices[1:])
    )

    result = optimise_appliance_schedule(

        household_id="MAC000048",

        forecast_date="2013-11-14",

        appliance_name="Washing Machine",

        energy_kwh=1.0,

        duration_intervals=2,

        original_start=original_start,

        earliest_start=0,

        latest_finish=48

    )

    print("\nSCENARIO 1: VARIABLE ToU TARIFF")

    print_schedule(result)

    # ==============================================
    # SCENARIO 2: STANDARD TARIFF
    # ==============================================

    result = optimise_appliance_schedule(

        household_id="MAC000260",

        forecast_date="2013-11-08",

        appliance_name="Washing Machine",

        energy_kwh=1.0,

        duration_intervals=2,

        original_start=20,

        earliest_start=0,

        latest_finish=48

    )

    print("\nSCENARIO 2: STANDARD TARIFF")

    print_schedule(result)

    assert result["potential_saving_gbp"] == 0

    assert not result["feasible_alternative_schedule"]

    # ==============================================
    # SCENARIO 3: RESTRICTED OPERATING HOURS
    # ==============================================

    result = optimise_appliance_schedule(

        household_id="MAC000048",

        forecast_date="2013-11-14",

        appliance_name="Washing Machine",

        energy_kwh=1.0,

        duration_intervals=2,

        original_start=original_start,

        earliest_start=original_start,

        latest_finish=original_start + 2

    )

    print("\nSCENARIO 3: RESTRICTED OPERATING HOURS")

    print_schedule(result)

    assert result["potential_saving_gbp"] == 0

    assert not result["feasible_alternative_schedule"]

    print("\nAppliance scheduling completed successfully.")