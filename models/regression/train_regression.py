from pathlib import Path
import time
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"

MODEL_DIR = BASE_DIR / "models/regression/saved"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load training data
with np.load(DATA_DIR / "train_windows.npz") as data:
    X_train = data["X"]
    y_train = data["y"]

# Load validation data
with np.load(DATA_DIR / "validation_windows.npz") as data:
    X_val = data["X"]
    y_val = data["y"]

print("RANDOM FOREST REGRESSION")
print("=" * 60)

print("Training input shape:", X_train.shape)
print("Training target shape:", y_train.shape)
print("Validation input shape:", X_val.shape)

# Initialise Random Forest
model = RandomForestRegressor(
    n_estimators=50,
    max_depth=10,
    min_samples_leaf=8,
    max_leaf_nodes=512,
    max_features=0.7,
    random_state=42,
    n_jobs=2,
    verbose=1,
)

# Train the model
print("\nTraining Random Forest...", flush=True)

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Training completed.")

print(
    "Training time:",
    round(training_time, 2),
    "seconds"
)

# Generate validation predictions
predictions = model.predict(X_val)

assert predictions.shape == y_val.shape

# Calculate evaluation metrics
mae = mean_absolute_error(
    y_val.ravel(),
    predictions.ravel()
)

rmse = np.sqrt(
    mean_squared_error(
        y_val.ravel(),
        predictions.ravel()
    )
)

r2 = r2_score(
    y_val.ravel(),
    predictions.ravel()
)

print("\nVALIDATION RESULTS")
print("=" * 60)

print("Prediction shape:", predictions.shape)

print(f"MAE:  {mae:.6f} kWh")
print(f"RMSE: {rmse:.6f} kWh")
print(f"R2:   {r2:.6f}")

# Compare against previous-day baseline
baseline_mae = mean_absolute_error(
    y_val.ravel(),
    X_val.ravel()
)

improvement = (
    (baseline_mae - mae)
    / baseline_mae * 100
)

print("\nBASELINE COMPARISON")
print("=" * 60)

print(f"Baseline MAE: {baseline_mae:.6f}")
print(f"Random Forest MAE: {mae:.6f}")
print(f"MAE improvement: {improvement:.2f}%")

# Save initial trained model
output_file = MODEL_DIR / "random_forest_regressor.joblib"

joblib.dump(model, output_file, compress=3)

print("\nModel saved to:", output_file)

print("\nRandom Forest training completed.")