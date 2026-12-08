from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import time

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
MODEL_DIR = BASE_DIR / "models/regression/saved"

# Load training and validation datasets
with np.load(DATA_DIR / "train_windows.npz") as data:
    X_train = data["X"]
    y_train = data["y"]

with np.load(DATA_DIR / "validation_windows.npz") as data:
    X_val = data["X"]
    y_val = data["y"]

# Load previously trained model
initial_model = joblib.load(
    MODEL_DIR / "random_forest_regressor.joblib"
)

models = {
    "Model 1": initial_model,

    "Model 2": RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=3,
        max_features=0.7,
        random_state=42,
        n_jobs=-1
    ),

    "Model 3": RandomForestRegressor(
        n_estimators=200,
        max_depth=25,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=42,
        n_jobs=-1
    )
}

results = []

best_mae = float("inf")
best_name = None

print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 60)

for name, model in models.items():

    print(f"\nEvaluating {name}...", flush=True)

    start_time = time.time()

    # Model 1 is already trained
    if name != "Model 1":
        model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(
        y_val.ravel(), predictions.ravel()
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val.ravel(), predictions.ravel()
        )
    )

    r2 = r2_score(
        y_val.ravel(), predictions.ravel()
    )

    elapsed = time.time() - start_time

    results.append({
        "model": name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })

    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.6f}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    # Save the best validated model
    if mae < best_mae:

        best_mae = mae
        best_name = name

        joblib.dump(
            model,
            MODEL_DIR / "best_random_forest.joblib",
            compress=3
        )

# Compare all configurations
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("mae")

print("\nFINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nBest model:", best_name)
print(f"Best validation MAE: {best_mae:.6f}")

# Save tuning results
results_df.to_csv(
    MODEL_DIR / "tuning_results.csv",
    index=False
)

print("\nHyperparameter tuning completed.")