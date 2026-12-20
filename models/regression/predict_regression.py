from pathlib import Path
from functools import lru_cache

import numpy as np
import joblib

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "saved"
    / "best_random_forest.joblib"
)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained Random Forest model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    model.set_params(verbose=0)

    return model


def predict_consumption(history):
    """
    Predict the next 48 half-hour consumption values.

    Input:
        48 historical electricity consumption values.

    Output:
        48 predicted consumption values in kWh.
    """

    history = np.asarray(history, dtype=np.float32)

    if history.shape != (48,):
        raise ValueError(
            "Exactly 48 historical readings are required."
        )

    if not np.isfinite(history).all():
        raise ValueError(
            "Consumption readings must be finite."
        )

    if np.any(history < 0):
        raise ValueError(
            "Consumption readings cannot be negative."
        )

    model = load_model()

    predictions = model.predict(
        history.reshape(1, 48)
    )[0]

    return predictions.tolist()


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parents[2]

    TEST_FILE = (
        BASE_DIR
        / "data/splits/forecast_windows/test_windows.npz"
    )

    with np.load(TEST_FILE) as data:
        history = data["X"][0]
        actual = data["y"][0]

    predictions = predict_consumption(history)

    print("RANDOM FOREST PREDICTION TEST")
    print("=" * 50)

    print("Input readings:", len(history))
    print("Predicted readings:", len(predictions))

    print("\nPredicted consumption:")
    print(np.round(predictions, 4))

    print("\nTotal predicted daily consumption:")
    print(f"{sum(predictions):.4f} kWh")

    print("\nActual daily consumption:")
    print(f"{sum(actual):.4f} kWh")

    print("\nPrediction interface working successfully.")