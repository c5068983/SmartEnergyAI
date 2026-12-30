"""Household data retrieval and electricity forecasting services."""

from pathlib import Path
import numpy as np
from models.cnn import predict_cnn
from models.regression import predict_regression
from datetime import date
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parents[1]
WINDOW_SIZE = 48
DEFAULT_MODEL = "cnn"
SUPPORTED_MODELS = ("cnn", "random_forest", "baseline", "both")
# Model information
MODEL_METADATA = {
    "cnn": {"name": "1D Convolutional Neural Network", "type": "Neural Network"},
    "random_forest": {"name": "Random Forest Regressor", "type": "Regression"},
    "baseline": {"name": "Daily Persistence Baseline", "type": "Statistical Baseline"},
}


# INPUT VALIDATION
def validate_history(history):
    """
    Validate the previous 48 half-hour consumption
    readings before generating a forecast.
    """
    try:
        values = np.asarray(history, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Consumption readings must be numeric.") from error
    if values.shape != (WINDOW_SIZE,):
        raise ValueError("Exactly 48 half-hour consumption readings are required.")
    if not np.isfinite(values).all():
        raise ValueError("Consumption readings must not contain NaN or infinite values.")
    if np.any(values < 0):
        raise ValueError("Consumption readings cannot be negative.")
    return values


# MODEL SELECTION
def run_model(history, model):
    """
    Execute the selected forecasting model.
    """
    if model == "cnn":
        predictions = predict_cnn.predict_consumption(history)
    elif model == "random_forest":
        predictions = predict_regression.predict_consumption(history)
    elif model == "baseline":
        predictions = history.copy()
    else:
        raise ValueError(f"Unsupported forecasting model: {model}")
    predictions = np.asarray(predictions, dtype=np.float64)
    # Validate the model output
    if predictions.shape != (WINDOW_SIZE,):
        raise RuntimeError(f"{model} returned an invalid forecast shape.")
    if not np.isfinite(predictions).all():
        raise RuntimeError(f"{model} returned invalid prediction values.")
    if np.any(predictions < 0):
        raise RuntimeError(f"{model} returned negative predictions.")
    return predictions


# FORECAST SUMMARY
def summarise_forecast(predictions):
    """
    Calculate descriptive statistics for the
    predicted 24-hour electricity consumption.
    """
    peak_interval = int(np.argmax(predictions))
    minimum_interval = int(np.argmin(predictions))
    return {
        "total_consumption_kwh": float(predictions.sum()),
        "average_consumption_kwh": float(predictions.mean()),
        "maximum_consumption_kwh": float(predictions.max()),
        "minimum_consumption_kwh": float(predictions.min()),
        "peak_interval": peak_interval,
        "minimum_interval": minimum_interval,
    }


# FORMAT FORECAST INTERVALS
def format_intervals(predictions):
    """
    Format predictions as 48 half-hour intervals.

    Assumes the forecast begins at midnight GMT,
    consistent with the current training dataset.
    """
    intervals = []
    for index, value in enumerate(predictions):
        hour = index // 2
        minute = (index % 2) * 30
        intervals.append(
            {"interval": index, "time": f"{hour:02d}:{minute:02d}", "predicted_consumption_kwh": float(value)}
        )
    return intervals


# CREATE MODEL RESPONSE
def create_model_response(model, predictions):
    """
    Return a standardised model response.
    """
    return {
        "model": model,
        "model_name": MODEL_METADATA[model]["name"],
        "model_type": MODEL_METADATA[model]["type"],
        "predictions": predictions.tolist(),
        "intervals": format_intervals(predictions),
        "summary": summarise_forecast(predictions),
    }


# COMMON FORECASTING INTERFACE
def forecast_consumption(history, model=DEFAULT_MODEL):
    """
    Generate a 24-hour household electricity forecast.

    Parameters
    ----------
    history:
        Previous 48 half-hour consumption readings.

    model:
        cnn, random_forest, baseline or both.

    Returns
    -------
    dict:
        Standardised JSON-compatible forecasting response.
    """
    if not isinstance(model, str):
        raise ValueError("Model selection must be a string.")
    model = model.strip().lower()
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model}. Available options: {SUPPORTED_MODELS}")
    history = validate_history(history)
    selected_models = ["cnn", "random_forest"] if model == "both" else [model]
    forecasts = {}
    for selected_model in selected_models:
        predictions = run_model(history, selected_model)
        forecasts[selected_model] = create_model_response(selected_model, predictions)
    return {
        "status": "success",
        "selected_model": model,
        "forecast_horizon_hours": 24,
        "interval_minutes": 30,
        "number_of_predictions_per_model": WINDOW_SIZE,
        "unit": "kWh",
        "time_zone": "GMT",
        "previous_day_consumption_kwh": float(history.sum(dtype=np.float64)),
        "forecasts": forecasts,
    }


# LIST AVAILABLE MODELS
def get_available_models():
    """
    Return forecasting model information for
    future Flask API and dashboard integration.
    """
    return {"default_model": DEFAULT_MODEL, "supported_modes": list(SUPPORTED_MODELS), "models": MODEL_METADATA}


# LOCAL TESTING
def validate_forecasting_service():
    """Run the original service validation scenario."""
    data_path = BASE_DIR / "data" / "splits" / "forecast_windows" / "validation_windows.npz"
    with np.load(data_path) as data:
        history = data["X"][0]
        actual = data["y"][0]
        household_id = data["household_id"][0]
        forecast_start = data["forecast_start"][0]
    result = forecast_consumption(history, model="both")
    print("SMARTENERGYAI FORECASTING SERVICE")
    print("=" * 70)
    print("Household:", household_id)
    print("Forecast start:", forecast_start)
    print("Previous day consumption:", round(result["previous_day_consumption_kwh"], 4), "kWh")
    print("Actual next day consumption:", round(float(actual.sum()), 4), "kWh")
    for model_name, forecast in result["forecasts"].items():
        summary = forecast["summary"]
        print("\nMODEL:", forecast["model_name"])
        print("-" * 70)
        print("Predictions:", len(forecast["predictions"]))
        print("Total predicted consumption:", round(summary["total_consumption_kwh"], 4), "kWh")
        print("Average half-hour consumption:", round(summary["average_consumption_kwh"], 4), "kWh")
        print("Maximum half-hour consumption:", round(summary["maximum_consumption_kwh"], 4), "kWh")
        print("Peak consumption time:", forecast["intervals"][summary["peak_interval"]]["time"])
        print("Minimum consumption time:", forecast["intervals"][summary["minimum_interval"]]["time"])
        print("\nFirst five predicted intervals:")
        for interval in forecast["intervals"][:5]:
            print(interval["time"], round(interval["predicted_consumption_kwh"], 4), "kWh")
    print("\nForecasting service completed successfully.")


DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
SUPPORTED_SPLITS = ("train", "validation", "test")


# LOAD FORECASTING DATA
@lru_cache(maxsize=3)
def load_dataset(split="test"):
    """
    Load and cache the selected forecasting dataset.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported dataset split: {split}")
    file_path = DATA_DIR / f"{split}_windows.npz"
    with np.load(file_path) as data:
        dataset = {
            "X": data["X"],
            "y": data["y"],
            "household_ids": data["household_id"],
            "forecast_starts": data["forecast_start"],
        }
    return dataset


# GET AVAILABLE HOUSEHOLDS
def get_households(split="test"):
    """
    Return households with valid forecasting samples
    in the selected dataset.
    """
    dataset = load_dataset(split)
    households, counts = np.unique(dataset["household_ids"], return_counts=True)
    return {
        "split": split,
        "total_households": len(households),
        "households": [
            {"household_id": str(household), "available_days": int(count)}
            for household, count in zip(households, counts)
        ],
    }


# GET AVAILABLE FORECASTING DATES
def get_available_dates(household_id, split="test"):
    """
    Return all dates for which a household has
    valid forecasting windows.
    """
    dataset = load_dataset(split)
    mask = dataset["household_ids"] == household_id
    if not mask.any():
        raise ValueError(f"Household {household_id} is not available in the {split} dataset.")
    dates = dataset["forecast_starts"][mask]
    dates = np.unique(dates.astype("datetime64[D]"))
    return {
        "household_id": household_id,
        "split": split,
        "total_available_days": len(dates),
        "available_dates": [str(value) for value in dates],
    }


# FIND A FORECASTING SAMPLE
def find_sample(household_id, forecast_date, split="test"):
    """
    Find the exact sample corresponding to a
    household and forecasting date.
    """
    dataset = load_dataset(split)
    try:
        parsed_date = date.fromisoformat(forecast_date)
        target_date = np.datetime64(parsed_date.isoformat(), "D")
    except (TypeError, ValueError) as error:
        raise ValueError("Forecast date must use YYYY-MM-DD format.") from error
    household_mask = dataset["household_ids"] == household_id
    date_mask = dataset["forecast_starts"].astype("datetime64[D]") == target_date
    matches = np.flatnonzero(household_mask & date_mask)
    if len(matches) == 0:
        raise ValueError(f"No valid forecasting window for {household_id} on {forecast_date}.")
    if len(matches) > 1:
        raise RuntimeError("Duplicate forecasting windows detected.")
    return int(matches[0])


# GET HOUSEHOLD HISTORY
def get_household_history(household_id, forecast_date, split="test"):
    """
    Retrieve the previous 48 half-hour readings
    required for forecasting.
    """
    dataset = load_dataset(split)
    index = find_sample(household_id, forecast_date, split)
    history = dataset["X"][index]
    forecast_start = dataset["forecast_starts"][index]
    return {
        "household_id": household_id,
        "forecast_date": forecast_date,
        "forecast_start": str(forecast_start),
        "split": split,
        "number_of_readings": len(history),
        "history": history.tolist(),
        "previous_day_consumption_kwh": float(history.sum(dtype=np.float64)),
    }


# GET ACTUAL CONSUMPTION
def get_actual_consumption(household_id, forecast_date, split="test"):
    """
    Retrieve actual future consumption for
    retrospective evaluation only.

    Actual values must not be supplied to
    forecasting models or recommendation rules.
    """
    dataset = load_dataset(split)
    index = find_sample(household_id, forecast_date, split)
    actual = dataset["y"][index]
    return {
        "household_id": household_id,
        "forecast_date": forecast_date,
        "actual_consumption": actual.tolist(),
        "actual_total_kwh": float(actual.sum(dtype=np.float64)),
    }


# GENERATE HOUSEHOLD FORECAST
def forecast_household(household_id, forecast_date, model="cnn", split="test"):
    """
    Connect household data retrieval with the
    common forecasting interface.
    """
    household = get_household_history(household_id, forecast_date, split)
    result = forecast_consumption(household["history"], model=model)
    result["household_id"] = household_id
    result["forecast_date"] = forecast_date
    result["forecast_start"] = household["forecast_start"]
    result["dataset_split"] = split
    return result


# LOCAL TESTING
def validate_household_service():
    """Run the original service validation scenario."""
    print("SMARTENERGYAI HOUSEHOLD SERVICE")
    print("=" * 70)
    split = "test"
    households = get_households(split)
    print("Available households:", households["total_households"])
    print("\nFirst five households:")
    for household in households["households"][:5]:
        print(household["household_id"], "-", household["available_days"], "available days")
    selected_household = households["households"][0]["household_id"]
    dates = get_available_dates(selected_household, split)
    selected_date = dates["available_dates"][0]
    print("\nSELECTED HOUSEHOLD")
    print("=" * 70)
    print("Household:", selected_household)
    print("Available forecasting days:", dates["total_available_days"])
    print("First available date:", dates["available_dates"][0])
    print("Last available date:", dates["available_dates"][-1])
    print("Selected date:", selected_date)
    result = forecast_household(selected_household, selected_date, model="both", split=split)
    actual = get_actual_consumption(selected_household, selected_date, split)
    print("\nHOUSEHOLD FORECAST")
    print("=" * 70)
    print("Previous day consumption:", round(result["previous_day_consumption_kwh"], 4), "kWh")
    print("Actual daily consumption:", round(actual["actual_total_kwh"], 4), "kWh")
    for forecast in result["forecasts"].values():
        print(forecast["model_name"], ":", round(forecast["summary"]["total_consumption_kwh"], 4), "kWh")
    print("\nHousehold service completed successfully.")


if __name__ == "__main__":
    validate_forecasting_service()
    validate_household_service()
