from pathlib import Path
import gc
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
MODEL_DIR = BASE_DIR / "models/regression/saved"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATASETS
# ==================================================

with np.load(DATA_DIR / "train_windows.npz") as data:
    X_train = data["X"]
    y_train = data["y"]

with np.load(DATA_DIR / "validation_windows.npz") as data:
    X_val = data["X"]
    y_val = data["y"]


# ==================================================
# 3. MODEL CONFIGURATIONS
# ==================================================

models = {
    "Model 1": None,

    "Model 2": {
        "n_estimators": 75,
        "max_depth": 14,
        "min_samples_leaf": 5,
        "max_leaf_nodes": 1024,
        "max_features": 0.7,
        "random_state": 42,
        "n_jobs": 2,
        "verbose": 1,
    },

    "Model 3": {
        "n_estimators": 100,
        "max_depth": 18,
        "min_samples_leaf": 3,
        "max_leaf_nodes": 2048,
        "max_features": 0.7,
        "random_state": 42,
        "n_jobs": 2,
        "verbose": 1,
    },
}


# ==================================================
# 4. INITIALISE TUNING
# ==================================================

results = []

best_mae = float("inf")
best_name = None

total_start_time = time.time()

print("SMARTENERGYAI RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 70)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Input features:", X_train.shape[1])
print("Prediction intervals:", y_train.shape[1])
print("Configurations:", len(models))
print("Selection criterion: Validation MAE")


# ==================================================
# 5. TRAIN AND EVALUATE CONFIGURATIONS
# ==================================================

for name, parameters in models.items():

    print(f"\nEVALUATING {name.upper()}")
    print("=" * 70)

    start_time = time.time()

    if name == "Model 1":

        print("Loading previously trained model...", flush=True)

        model = joblib.load(
            MODEL_DIR / "random_forest_regressor.joblib"
        )

        model.set_params(n_jobs=2, verbose=1)

    else:

        print("\nMODEL PARAMETERS")
        print("-" * 70)

        for parameter, value in parameters.items():
            print(f"{parameter}: {value}")

        model = RandomForestRegressor(**parameters)

        print("\nTraining model...", flush=True)

        model.fit(X_train, y_train)

    print("\nGenerating validation predictions...", flush=True)

    predictions = model.predict(X_val)

    # Validate prediction dimensions
    assert predictions.shape == y_val.shape

    assert np.isfinite(predictions).all()

    # Calculate evaluation metrics
    mae = mean_absolute_error(
        y_val.ravel(),
        predictions.ravel(),
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val.ravel(),
            predictions.ravel(),
        )
    )

    r2 = r2_score(
        y_val.ravel(),
        predictions.ravel(),
    )

    elapsed = time.time() - start_time

    candidate_file = MODEL_DIR / ".rf_candidate.joblib"
    joblib.dump(model, candidate_file, compress=3)
    candidate_size_mb = candidate_file.stat().st_size / 1024**2
    total_nodes = sum(tree.tree_.node_count for tree in model.estimators_)

    results.append({
        "model": name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "size_mb": candidate_size_mb,
        "total_nodes": total_nodes,
        "elapsed_seconds": elapsed,
    })

    print("\nVALIDATION RESULTS")
    print("-" * 70)

    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.6f}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    # ==================================================
    # 6. SAVE BEST MODEL
    # ==================================================

    if mae < best_mae:

        best_mae = mae
        best_name = name

        output_file = (
            MODEL_DIR / "best_random_forest.joblib"
        )

        candidate_file.replace(output_file)

        model_size_mb = (
            output_file.stat().st_size / 1024**2
        )

        print("\nNew best model identified.")
        print("Model saved to:", output_file)
        print(f"Model size: {model_size_mb:.2f} MB")

    # ==================================================
    # 7. RELEASE MODEL MEMORY
    # ==================================================

    candidate_file.unlink(missing_ok=True)

    print(f"Candidate size: {candidate_size_mb:.2f} MB")
    print(f"Total tree nodes: {total_nodes:,}")

    del predictions
    del model

    gc.collect()

    print("Model memory released.")


# ==================================================
# 8. COMPARE ALL CONFIGURATIONS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "mae"
).reset_index(drop=True)

print("\nFINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# ==================================================
# 9. BEST CONFIGURATION
# ==================================================

print("\nBEST CONFIGURATION")
print("=" * 70)

print("Best model:", best_name)
print(f"Best validation MAE: {best_mae:.6f}")

best_result = results_df.iloc[0]

print(f"Best validation RMSE: {best_result['rmse']:.6f}")
print(f"Best validation R2: {best_result['r2']:.6f}")


# ==================================================
# 10. SAVE TUNING REPORT
# ==================================================

results_file = MODEL_DIR / "tuning_results.csv"

results_df.to_csv(
    results_file,
    index=False,
)

total_elapsed = time.time() - total_start_time

print("\nTUNING SUMMARY")
print("=" * 70)

print(f"Total tuning time: {total_elapsed:.2f} seconds")
print("Tuning results saved to:", results_file)

print("\nHyperparameter tuning completed successfully.")