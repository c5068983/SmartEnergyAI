from pathlib import Path

import numpy as np

from models.cnn import predict_cnn
from models.regression import predict_regression


BASE_DIR = Path(__file__).resolve().parents[1]

WINDOW_SIZE = 48

DEFAULT_MODEL = "cnn"

SUPPORTED_MODELS = (
    "cnn",
    "random_forest",
    "baseline",
    "both"
)


# Model information
MODEL_METADATA = {

    "cnn": {
        "name": "1D Convolutional Neural Network",
        "type": "Neural Network"
    },

    "random_forest": {
        "name": "Random Forest Regressor",
        "type": "Regression"
    },

    "baseline": {
        "name": "Daily Persistence Baseline",
        "type": "Statistical Baseline"
    }

}


# ==================================================
# 1. INPUT VALIDATION
# ==================================================

def validate_history(history):
    """
    Validate the previous 48 half-hour consumption
    readings before generating a forecast.
    """

    try:

        values = np.asarray(
            history,
            dtype=np.float32
        )

    except (TypeError, ValueError, OverflowError) as error:

        raise ValueError(
            "Consumption readings must be numeric."
        ) from error

    if values.shape != (WINDOW_SIZE,):

        raise ValueError(
            "Exactly 48 half-hour consumption "
            "readings are required."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Consumption readings must not contain "
            "NaN or infinite values."
        )

    if np.any(values < 0):

        raise ValueError(
            "Consumption readings cannot be negative."
        )

    return values


# ==================================================
# 2. MODEL SELECTION
# ==================================================

def run_model(history, model):
    """
    Execute the selected forecasting model.
    """

    if model == "cnn":

        predictions = predict_cnn.predict_consumption(
            history
        )

    elif model == "random_forest":

        predictions = (
            predict_regression.predict_consumption(
                history
            )
        )

    elif model == "baseline":

        predictions = history.copy()

    else:

        raise ValueError(
            f"Unsupported forecasting model: {model}"
        )

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    # Validate the model output
    if predictions.shape != (WINDOW_SIZE,):

        raise RuntimeError(
            f"{model} returned an invalid forecast shape."
        )

    if not np.isfinite(predictions).all():

        raise RuntimeError(
            f"{model} returned invalid prediction values."
        )

    if np.any(predictions < 0):

        raise RuntimeError(
            f"{model} returned negative predictions."
        )

    return predictions


# ==================================================
# 3. FORECAST SUMMARY
# ==================================================

def summarise_forecast(predictions):
    """
    Calculate descriptive statistics for the
    predicted 24-hour electricity consumption.
    """

    peak_interval = int(
        np.argmax(predictions)
    )

    minimum_interval = int(
        np.argmin(predictions)
    )

    return {

        "total_consumption_kwh": float(
            predictions.sum()
        ),

        "average_consumption_kwh": float(
            predictions.mean()
        ),

        "maximum_consumption_kwh": float(
            predictions.max()
        ),

        "minimum_consumption_kwh": float(
            predictions.min()
        ),

        "peak_interval": peak_interval,

        "minimum_interval": minimum_interval

    }


# ==================================================
# 4. FORMAT FORECAST INTERVALS
# ==================================================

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

        intervals.append({

            "interval": index,

            "time": f"{hour:02d}:{minute:02d}",

            "predicted_consumption_kwh": float(value)

        })

    return intervals


# ==================================================
# 5. CREATE MODEL RESPONSE
# ==================================================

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

        "summary": summarise_forecast(predictions)

    }


# ==================================================
# 6. COMMON FORECASTING INTERFACE
# ==================================================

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

        raise ValueError(
            "Model selection must be a string."
        )

    model = model.strip().lower()

    if model not in SUPPORTED_MODELS:

        raise ValueError(
            f"Unsupported model: {model}. "
            f"Available options: {SUPPORTED_MODELS}"
        )

    history = validate_history(history)

    selected_models = (

        ["cnn", "random_forest"]

        if model == "both"

        else [model]

    )

    forecasts = {}

    for selected_model in selected_models:

        predictions = run_model(
            history,
            selected_model
        )

        forecasts[selected_model] = create_model_response(
            selected_model,
            predictions
        )

    return {

        "status": "success",

        "selected_model": model,

        "forecast_horizon_hours": 24,

        "interval_minutes": 30,

        "number_of_predictions_per_model": WINDOW_SIZE,

        "unit": "kWh",

        "time_zone": "GMT",

        "previous_day_consumption_kwh": float(
            history.sum(dtype=np.float64)
        ),

        "forecasts": forecasts

    }


# ==================================================
# 7. LIST AVAILABLE MODELS
# ==================================================

def get_available_models():
    """
    Return forecasting model information for
    future Flask API and dashboard integration.
    """

    return {

        "default_model": DEFAULT_MODEL,

        "supported_modes": list(SUPPORTED_MODELS),

        "models": MODEL_METADATA

    }


# ==================================================
# 8. LOCAL TESTING
# ==================================================

if __name__ == "__main__":

    data_path = (
        BASE_DIR
        / "data"
        / "splits"
        / "forecast_windows"
        / "validation_windows.npz"
    )

    with np.load(data_path) as data:

        history = data["X"][0]

        actual = data["y"][0]

        household_id = data["household_id"][0]

        forecast_start = data["forecast_start"][0]

    result = forecast_consumption(
        history,
        model="both"
    )

    print("SMARTENERGYAI FORECASTING SERVICE")
    print("=" * 70)

    print("Household:", household_id)
    print("Forecast start:", forecast_start)

    print(
        "Previous day consumption:",
        round(result["previous_day_consumption_kwh"], 4),
        "kWh"
    )

    print(
        "Actual next day consumption:",
        round(float(actual.sum()), 4),
        "kWh"
    )

    for model_name, forecast in result["forecasts"].items():

        summary = forecast["summary"]

        print("\nMODEL:", forecast["model_name"])
        print("-" * 70)

        print(
            "Predictions:",
            len(forecast["predictions"])
        )

        print(
            "Total predicted consumption:",
            round(summary["total_consumption_kwh"], 4),
            "kWh"
        )

        print(
            "Average half-hour consumption:",
            round(summary["average_consumption_kwh"], 4),
            "kWh"
        )

        print(
            "Maximum half-hour consumption:",
            round(summary["maximum_consumption_kwh"], 4),
            "kWh"
        )

        print(
            "Peak consumption time:",
            forecast["intervals"][
                summary["peak_interval"]
            ]["time"]
        )

        print(
            "Minimum consumption time:",
            forecast["intervals"][
                summary["minimum_interval"]
            ]["time"]
        )

        print("\nFirst five predicted intervals:")

        for interval in forecast["intervals"][:5]:

            print(
                interval["time"],
                round(
                    interval["predicted_consumption_kwh"],
                    4
                ),
                "kWh"
            )

    print("\nForecasting service completed successfully.")