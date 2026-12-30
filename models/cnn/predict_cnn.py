"""CNN architecture and electricity consumption inference."""

from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import torch.nn as nn


class EnergyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            # First convolutional layer
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            # Second convolutional layer
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            # Flatten feature maps
            nn.Flatten(),
            # Fully connected hidden layer
            nn.Linear(64 * 48, 128),
            nn.ReLU(),
            # Reduce overfitting
            nn.Dropout(p=0.2),
            # Final prediction layer
            nn.Linear(128, 48),
        )

    def forward(self, x):
        return self.network(x)


# Test CNN architecture
MODEL_PATH = Path(__file__).resolve().parent / "saved" / "best_tuned_cnn.pt"
DEVICE = torch.device("cpu")


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = EnergyCNN()
    configuration = checkpoint.get("configuration", {})
    model.network[7].p = configuration.get("dropout", 0.2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
    return (model, checkpoint["mean"], checkpoint["std"])


def predict_consumption(history):
    # Convert input into NumPy array
    history = np.asarray(history, dtype=np.float32)
    # Validate input dimensions
    if history.shape != (48,):
        raise ValueError("Exactly 48 historical readings are required.")
    # Validate numerical values
    if not np.isfinite(history).all():
        raise ValueError("Consumption readings must be finite.")
    if np.any(history < 0):
        raise ValueError("Consumption readings cannot be negative.")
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
def validate_prediction():
    """Verify the architecture and trained prediction interface."""
    model = EnergyCNN()
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(64, 1, 48)).shape == (64, 48)
    data_path = Path(__file__).resolve().parents[2] / "data/splits/forecast_windows/validation_windows.npz"
    with np.load(data_path) as data:
        history = data["X"][0]
        actual = data["y"][0]
    predictions = predict_consumption(history)
    assert len(predictions) == 48
    assert np.isfinite(predictions).all()
    assert min(predictions) >= 0
    print("CNN architecture validation passed.")
    print(f"Predicted consumption: {sum(predictions):.4f} kWh")
    print(f"Actual consumption: {sum(actual):.4f} kWh")
    print("CNN prediction validation passed.")


if __name__ == "__main__":
    validate_prediction()
