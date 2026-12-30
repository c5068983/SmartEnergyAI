"""Historical electricity tariffs and household cost estimation."""

from pathlib import Path
from functools import lru_cache
from datetime import date
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data/splits"
WINDOW_SIZE = 48
SUPPORTED_SPLITS = ("train", "validation", "test")


# 1. LOAD TARIFF DATA
@lru_cache(maxsize=3)
def load_tariff_data(split="test"):
    """
    Load and cache historical tariff information.
    Only tariff-related columns are loaded.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported dataset split: {split}")
    file_path = SPLIT_DIR / f"{split}.parquet"
    # Support an alternative validation filename
    if split == "validation" and not file_path.exists():
        file_path = SPLIT_DIR / "val.parquet"
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    data = pd.read_parquet(
        file_path, columns=["household_id", "timestamp", "tariff_type", "tariff_level", "price_gbp_per_kwh"]
    )
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    return data


# 2. VALIDATE FORECAST DATE
def validate_forecast_date(forecast_date):
    try:
        parsed_date = date.fromisoformat(forecast_date)
        if parsed_date.isoformat() != forecast_date:
            raise ValueError("Invalid date format.")
    except (TypeError, ValueError) as error:
        raise ValueError("Forecast date must use YYYY-MM-DD format.") from error
    return pd.Timestamp(parsed_date)


# 3. RETRIEVE DAILY TARIFF SCHEDULE
def get_daily_tariff_data(household_id, forecast_date, split="test"):
    """
    Retrieve the 48 electricity prices applicable
    to a household on the selected forecast date.
    """
    data = load_tariff_data(split)
    start = validate_forecast_date(forecast_date)
    end = start + pd.Timedelta(days=1)
    mask = (data["household_id"] == household_id) & (data["timestamp"] >= start) & (data["timestamp"] < end)
    daily = data.loc[mask].copy()
    daily = daily.sort_values("timestamp").reset_index(drop=True)
    if len(daily) != WINDOW_SIZE:
        raise ValueError(f"Expected 48 tariff intervals, but found {len(daily)} for {household_id} on {forecast_date}.")
    # Verify exact half-hour timestamp alignment
    expected_timestamps = pd.date_range(start=start, periods=WINDOW_SIZE, freq="30min")
    # Verify exact half-hour timestamp alignment.
    actual_timestamps = daily["timestamp"].to_numpy(dtype="datetime64[us]")
    expected_values = expected_timestamps.to_numpy(dtype="datetime64[us]")
    if not np.array_equal(actual_timestamps, expected_values):
        raise ValueError(
            "Invalid tariff timestamp alignment. Duplicate, missing or misaligned half-hour intervals detected."
        )
    prices = daily["price_gbp_per_kwh"].to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all():
        raise ValueError("Invalid electricity tariff prices.")
    if np.any(prices < 0):
        raise ValueError("Negative prices are not supported by this historical tariff service.")
    if daily["tariff_type"].isna().any():
        raise ValueError("Missing tariff type.")
    if daily["tariff_type"].nunique() != 1:
        raise ValueError("Inconsistent household tariff type.")
    if daily["tariff_level"].isna().any():
        raise ValueError("Missing tariff level.")
    return daily


# 4. SUMMARISE TARIFF PRICES
def summarise_tariff(prices):
    minimum_price = float(prices.min())
    maximum_price = float(prices.max())
    cheapest_intervals = np.flatnonzero(np.isclose(prices, minimum_price))
    expensive_intervals = np.flatnonzero(np.isclose(prices, maximum_price))
    has_price_variation = not np.isclose(minimum_price, maximum_price)
    return {
        "minimum_price_gbp_per_kwh": minimum_price,
        "maximum_price_gbp_per_kwh": maximum_price,
        "average_price_gbp_per_kwh": float(prices.mean()),
        "price_difference_gbp_per_kwh": (maximum_price - minimum_price),
        "has_price_variation": bool(has_price_variation),
        "cheapest_intervals": (cheapest_intervals.tolist()),
        "most_expensive_intervals": (expensive_intervals.tolist() if has_price_variation else []),
    }


# 5. COMMON TARIFF SERVICE INTERFACE
def get_tariff_schedule(household_id, forecast_date, split="test"):
    """
    Return a JSON-compatible daily electricity
    tariff schedule containing 48 intervals.
    """
    daily = get_daily_tariff_data(household_id, forecast_date, split)
    prices = daily["price_gbp_per_kwh"].to_numpy(dtype=np.float64)
    intervals = []
    for index, row in daily.iterrows():
        price = float(row["price_gbp_per_kwh"])
        intervals.append(
            {
                "interval": int(index),
                "time": row["timestamp"].strftime("%H:%M"),
                "tariff_level": str(row["tariff_level"]),
                "price_gbp_per_kwh": price,
                "price_pence_per_kwh": price * 100,
            }
        )
    return {
        "status": "success",
        "household_id": household_id,
        "forecast_date": forecast_date,
        "dataset_split": split,
        "tariff_type": str(daily["tariff_type"].iloc[0]),
        "currency": "GBP",
        "time_zone": "GMT",
        "interval_minutes": 30,
        "number_of_intervals": len(intervals),
        "prices": prices.tolist(),
        "intervals": intervals,
        "summary": summarise_tariff(prices),
    }


# 6. LOCAL TESTING
# Household electricity cost estimation.
from services.household_service import forecast_household, get_actual_consumption, get_available_dates


# 1. VALIDATE INPUT VALUES
def validate_values(values, name):
    """
    Validate 48 consumption readings or tariff prices.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (WINDOW_SIZE,):
        raise ValueError(f"{name} must contain exactly 48 values.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains invalid values.")
    if np.any(values < 0):
        raise ValueError(f"{name} cannot contain negative values.")
    return values


# 2. CALCULATE INTERVAL COSTS
def calculate_interval_costs(consumption, prices):
    """
    Calculate electricity charges for each
    half-hour interval.
    """
    consumption = validate_values(consumption, "Consumption")
    prices = validate_values(prices, "Tariff prices")
    return consumption * prices


# 3. SUMMARISE ELECTRICITY COSTS
def summarise_costs(costs, consumption):
    total_cost = float(costs.sum())
    total_consumption = float(consumption.sum())
    highest_cost_interval = int(np.argmax(costs))
    lowest_cost_interval = int(np.argmin(costs))
    return {
        "total_cost_gbp": total_cost,
        "total_cost_pence": total_cost * 100,
        "average_interval_cost_gbp": float(costs.mean()),
        "maximum_interval_cost_gbp": float(costs.max()),
        "minimum_interval_cost_gbp": float(costs.min()),
        "highest_cost_interval": highest_cost_interval,
        "lowest_cost_interval": lowest_cost_interval,
        "total_consumption_kwh": total_consumption,
        "effective_price_gbp_per_kwh": (total_cost / total_consumption if total_consumption > 0 else None),
    }


# 4. CALCULATE COSTS BY TARIFF LEVEL
def calculate_tariff_breakdown(consumption, costs, tariff_intervals):
    breakdown = {}
    for index, interval in enumerate(tariff_intervals):
        level = interval["tariff_level"]
        if level not in breakdown:
            breakdown[level] = {"number_of_intervals": 0, "consumption_kwh": 0.0, "cost_gbp": 0.0}
        breakdown[level]["number_of_intervals"] += 1
        breakdown[level]["consumption_kwh"] += float(consumption[index])
        breakdown[level]["cost_gbp"] += float(costs[index])
    return breakdown


# 5. CREATE STANDARDISED COST RESPONSE
def create_cost_response(consumption, tariff):
    consumption = validate_values(consumption, "Consumption")
    prices = validate_values(tariff["prices"], "Tariff prices")
    costs = calculate_interval_costs(consumption, prices)
    intervals = []
    for index, tariff_interval in enumerate(tariff["intervals"]):
        intervals.append(
            {
                "interval": index,
                "time": tariff_interval["time"],
                "tariff_level": tariff_interval["tariff_level"],
                "consumption_kwh": float(consumption[index]),
                "price_gbp_per_kwh": float(prices[index]),
                "cost_gbp": float(costs[index]),
                "cost_pence": float(costs[index] * 100),
            }
        )
    return {
        "summary": summarise_costs(costs, consumption),
        "tariff_breakdown": calculate_tariff_breakdown(consumption, costs, tariff["intervals"]),
        "intervals": intervals,
    }


# 6. COMMON HOUSEHOLD COST INTERFACE
def estimate_household_cost(household_id, forecast_date, model="cnn", split="test"):
    """
    Generate predicted daily electricity costs
    for the selected household and forecasting model.
    """
    forecast = forecast_household(household_id, forecast_date, model=model, split=split)
    tariff = get_tariff_schedule(household_id, forecast_date, split=split)
    cost_estimates = {}
    for model_name, result in forecast["forecasts"].items():
        forecast_times = [interval["time"] for interval in result["intervals"]]
        tariff_times = [interval["time"] for interval in tariff["intervals"]]
        if forecast_times != tariff_times:
            raise RuntimeError("Forecast and tariff timestamps do not match.")
        costs = create_cost_response(result["predictions"], tariff)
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
        "cost_estimates": cost_estimates,
    }


# 7. ACTUAL COST FOR HISTORICAL EVALUATION
def get_actual_cost(household_id, forecast_date, split="test"):
    """
    Calculate actual historical electricity costs.

    This function is for retrospective evaluation,
    not forecasting or recommendation generation.
    """
    actual = get_actual_consumption(household_id, forecast_date, split)
    tariff = get_tariff_schedule(household_id, forecast_date, split)
    return create_cost_response(actual["actual_consumption"], tariff)


# 8. LOCAL TESTING
def test_household(household_id, forecast_date):
    result = estimate_household_cost(household_id, forecast_date, model="both", split="test")
    actual = get_actual_cost(household_id, forecast_date)
    actual_total = actual["summary"]["total_cost_gbp"]
    print("\nHOUSEHOLD COST ESTIMATION")
    print("=" * 70)
    print("Household:", household_id)
    print("Forecast date:", forecast_date)
    print("Tariff type:", result["tariff_type"])
    print("Price variation:", result["tariff_summary"]["has_price_variation"])
    print(f"Actual daily cost: £{actual_total:.4f}")
    for model_name, estimate in result["cost_estimates"].items():
        summary = estimate["summary"]
        predicted_total = summary["total_cost_gbp"]
        print("\nMODEL:", estimate["model_name"])
        print("-" * 70)
        print("Predicted consumption:", round(summary["total_consumption_kwh"], 4), "kWh")
        print(f"Predicted daily cost: £{predicted_total:.4f}")
        print(f"Absolute cost error: £{abs(predicted_total - actual_total):.4f}")
        highest = summary["highest_cost_interval"]
        print("Highest cost interval:", estimate["intervals"][highest]["time"])
        print("\nTariff breakdown:")
        for level, details in estimate["tariff_breakdown"].items():
            print(
                level,
                "| Intervals:",
                details["number_of_intervals"],
                "| Energy:",
                round(details["consumption_kwh"], 4),
                "| Cost: £",
                round(details["cost_gbp"], 4),
            )


def validate_tariff_service():
    from services.household_service import get_households, get_available_dates

    print("SMARTENERGYAI TARIFF SERVICE")
    print("=" * 70)
    split = "test"
    households = get_households(split)
    tested_tariffs = set()
    # Automatically test one household
    # from each available tariff category
    for household in households["households"]:
        household_id = household["household_id"]
        dates = get_available_dates(household_id, split)
        forecast_date = dates["available_dates"][0]
        result = get_tariff_schedule(household_id, forecast_date, split)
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
        print("Tariff intervals:", result["number_of_intervals"])
        print("Minimum price:", round(summary["minimum_price_gbp_per_kwh"] * 100, 4), "p/kWh")
        print("Maximum price:", round(summary["maximum_price_gbp_per_kwh"] * 100, 4), "p/kWh")
        print("Price variation:", summary["has_price_variation"])
        print("Cheapest intervals:", len(summary["cheapest_intervals"]))
        print("\nFirst five tariff intervals:")
        for interval in result["intervals"][:5]:
            print(interval["time"], interval["tariff_level"], round(interval["price_pence_per_kwh"], 4), "p/kWh")
        if {"Std", "ToU"}.issubset(tested_tariffs):
            break
    print("\nTariff categories tested:", tested_tariffs)
    print("\nTariff service completed successfully.")


def validate_cost_service():
    print("SMARTENERGYAI COST SERVICE")
    print("=" * 70)
    # Test Time-of-Use household
    test_household("MAC000048", "2013-11-08")
    # Test Standard tariff household
    test_household("MAC000260", "2013-11-08")
    # Find a Time-of-Use date with varying prices
    dates = get_available_dates("MAC000048", split="test")
    varying_date = None
    for forecast_date in dates["available_dates"]:
        tariff = get_tariff_schedule("MAC000048", forecast_date)
        if tariff["summary"]["has_price_variation"]:
            varying_date = forecast_date
            break
    if varying_date is not None:
        print("\nVARIABLE TARIFF TEST")
        test_household("MAC000048", varying_date)
    else:
        print("\nNo variable tariff date found for this household in the test split.")
    print("\nCost service completed successfully.")


if __name__ == "__main__":
    validate_tariff_service()
    validate_cost_service()
