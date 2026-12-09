from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from model import EnergyCNN


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
MODEL_DIR = BASE_DIR / "models/cnn/saved"
REPORT_DIR = BASE_DIR / "reports/cnn"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Load selected CNN checkpoint
checkpoint = torch.load(
    MODEL_DIR / "best_tuned_cnn.pt",
    map_location="cpu",
    weights_only=True
)

mean = checkpoint["mean"]
std = checkpoint["std"]

# Reconstruct trained architecture
model = EnergyCNN()

configuration = checkpoint.get("configuration", {})

model.network[7].p = configuration.get(
    "dropout", 0.2
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

# Load unseen testing dataset
with np.load(DATA_DIR / "test_windows.npz") as data:

    X_test = data["X"].astype(np.float32)
    y_test = data["y"].astype(np.float32)

    household_ids = data["household_id"]
    forecast_starts = data["forecast_start"]

# Apply training normalisation
X_normalised = (X_test - mean) / std

X_tensor = torch.from_numpy(
    X_normalised
).unsqueeze(1).float()

# Generate predictions in batches
all_predictions = []

with torch.no_grad():

    for batch in X_tensor.split(64):

        batch = batch.to(device)

        predictions = model(batch)

        all_predictions.append(
            predictions.cpu().numpy()
        )

predictions = np.concatenate(
    all_predictions, axis=0
)

# Reverse normalisation
predictions = predictions * std + mean

# Prevent negative consumption predictions
predictions = np.maximum(predictions, 0)

assert predictions.shape == y_test.shape

# Previous-day baseline
baseline = X_test.copy()


def evaluate(name, actual, predicted):

    return {
        "model": name,

        "mae": mean_absolute_error(
            actual.ravel(),
            predicted.ravel()
        ),

        "rmse": np.sqrt(
            mean_squared_error(
                actual.ravel(),
                predicted.ravel()
            )
        ),

        "r2": r2_score(
            actual.ravel(),
            predicted.ravel()
        )
    }


results = pd.DataFrame([
    evaluate("Baseline", y_test, baseline),
    evaluate("CNN", y_test, predictions)
])

print("CNN FINAL TEST EVALUATION")
print("=" * 60)

print("Device:", device)
print("Best epoch:", checkpoint["epoch"])
print("Testing samples:", len(X_test))
print("Prediction shape:", predictions.shape)
print("Total predictions:", predictions.size)

print("\nFINAL TEST RESULTS")
print(results.to_string(index=False))

baseline_mae = results.iloc[0]["mae"]
cnn_mae = results.iloc[1]["mae"]

improvement = (
    (baseline_mae - cnn_mae)
    / baseline_mae * 100
)

print(f"\nMAE improvement: {improvement:.2f}%")

# Save evaluation metrics
results.to_csv(
    REPORT_DIR / "test_metrics.csv",
    index=False
)

# Save test predictions for model comparison
np.savez_compressed(
    DATA_DIR / "cnn_test_predictions.npz",
    predictions=predictions,
    household_id=household_ids,
    forecast_start=forecast_starts
)

hours = np.arange(48) / 2


# FIGURE 1: Average daily forecast
plt.figure(figsize=(12, 5))

plt.plot(
    hours,
    y_test.mean(axis=0),
    label="Actual consumption"
)

plt.plot(
    hours,
    predictions.mean(axis=0),
    label="CNN"
)

plt.plot(
    hours,
    baseline.mean(axis=0),
    label="Baseline",
    linestyle="--"
)

plt.xlabel("Hour of day (GMT)")
plt.ylabel("Consumption (kWh per half hour)")
plt.title("CNN Average Daily Electricity Forecast")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "average_forecast.png",
    dpi=300
)

plt.close()


# FIGURE 2: Individual household forecast
sample = 0

plt.figure(figsize=(12, 5))

plt.plot(
    hours,
    y_test[sample],
    label="Actual",
    marker="o",
    markersize=3
)

plt.plot(
    hours,
    predictions[sample],
    label="CNN"
)

plt.plot(
    hours,
    baseline[sample],
    label="Baseline",
    linestyle="--"
)

plt.title(
    f"CNN 24-Hour Forecast - {household_ids[sample]}"
)

plt.xlabel("Hour of day (GMT)")
plt.ylabel("Consumption (kWh per half hour)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "individual_forecast.png",
    dpi=300
)

plt.close()


# FIGURE 3: Actual vs predicted consumption
plt.figure(figsize=(7, 7))

plt.scatter(
    y_test.ravel(),
    predictions.ravel(),
    alpha=0.1,
    s=5
)

maximum = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual consumption (kWh)")
plt.ylabel("Predicted consumption (kWh)")
plt.title("CNN: Actual vs Predicted")

plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()


# FIGURE 4: Residual distribution
residuals = y_test - predictions

plt.figure(figsize=(10, 5))

plt.hist(
    residuals.ravel(),
    bins=100
)

plt.axvline(
    0,
    linestyle="--",
    color="black"
)

plt.xlabel("Prediction error (kWh)")
plt.ylabel("Frequency")
plt.title("CNN Residual Distribution")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "residual_distribution.png",
    dpi=300
)

plt.close()


# FIGURE 5: Original CNN learning curve
history = pd.read_csv(
    REPORT_DIR / "training_history.csv"
)

plt.figure(figsize=(10, 5))

plt.plot(
    history["epoch"],
    history["train_loss"],
    label="Training loss"
)

plt.plot(
    history["epoch"],
    history["val_loss"],
    label="Validation loss"
)

plt.axvline(
    history.loc[history["mae"].idxmin(), "epoch"],
    linestyle="--",
    label="Best MAE epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Normalised MSE loss")
plt.title("Original CNN Learning Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "learning_curve.png",
    dpi=300
)

plt.close()


# FIGURE 6: Hyperparameter tuning comparison
tuning = pd.read_csv(
    REPORT_DIR / "tuning_results.csv"
)

plt.figure(figsize=(8, 5))

plt.bar(
    tuning["model"],
    tuning["mae"]
)

plt.axhline(
    0.080434,
    linestyle="--",
    label="Random Forest validation MAE"
)

plt.ylabel("Validation MAE (kWh)")
plt.title("CNN Hyperparameter Tuning Comparison")

plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "tuning_comparison.png",
    dpi=300
)

plt.close()

print("\nReports saved to:", REPORT_DIR)

print("\nFinal CNN evaluation completed.")