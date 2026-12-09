from pathlib import Path
from functools import lru_cache

import numpy as np
import torch

from models.cnn.model import EnergyCNN


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "saved"
    / "best_tuned_cnn.pt"
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = EnergyCNN()

    configuration = checkpoint.get(
        "configuration", {}
    )

    model.network[7].p = configuration.get(
        "dropout", 0.2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    return (
        model,
        checkpoint["mean"],
        checkpoint["std"]
    )


def predict_consumption(history):

    # Convert input into NumPy array
    history = np.asarray(
        history, dtype=np.float32
    )

    # Validate input dimensions
    if history.shape != (48,):

        raise ValueError(
            "Exactly 48 historical readings are required."
        )

    # Validate numerical values
    if not np.isfinite(history).all():

        raise ValueError(
            "Consumption readings must be finite."
        )

    if np.any(history < 0):

        raise ValueError(
            "Consumption readings cannot be negative."
        )

    # Load the trained model
    model, mean, std = load_model()

    # Apply training normalisation
    history = (history - mean) / std

    # Convert to CNN input dimensions
    X = torch.from_numpy(history)

    X = X.reshape(1, 1, 48).float()

    X = X.to(DEVICE)

    # Generate predictions
    with torch.no_grad():

        predictions = model(X)

    predictions = predictions.cpu().numpy()[0]

    # Reverse normalisation
    predictions = predictions * std + mean

    # Prevent negative consumption values
    predictions = np.maximum(predictions, 0)

    return predictions.tolist()


# Test prediction interface
if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parents[2]

    DATA_FILE = (
        BASE_DIR
        / "data/splits/forecast_windows"
        / "validation_windows.npz"
    )

    with np.load(DATA_FILE) as data:

        history = data["X"][0]
        actual = data["y"][0]

    predictions = predict_consumption(history)

    assert len(predictions) == 48

    print("CNN PREDICTION TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    print("Input readings:", len(history))
    print("Predicted readings:", len(predictions))

    print("\nPredicted consumption:")

    print(np.round(predictions, 4))

    print("\nTotal predicted daily consumption:")

    print(f"{sum(predictions):.4f} kWh")

    print("\nActual daily consumption:")

    print(f"{sum(actual):.4f} kWh")

    print("\nCNN prediction interface working successfully.")